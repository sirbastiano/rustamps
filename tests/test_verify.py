from pathlib import Path

import numpy as np

from pystamps.config import ToleranceConfig
from pystamps.io.mat import write_mat
from pystamps.verify import FileComparison, VerificationReport, _compare_mat, classify_failures, summarize_failures


def test_classify_failures_groups_downstream_residuals() -> None:
    report = VerificationReport(
        comparisons=[
            FileComparison("PATCH_1/select1.mat", False, "Value mismatch for key 'C_ps2', max_abs=2.79e-05"),
            FileComparison("phuw2.mat", False, "Value mismatch for key 'msd', max_abs=14.9361"),
            FileComparison("uw_space_time.mat", False, "Wrap mismatch for key 'dph_noise', wrapped_max_abs=6.26338"),
            FileComparison("uw_interp.mat", True, "Matched 1 numeric keys"),
        ]
    )

    failures = classify_failures(report)

    assert [failure.failure_class for failure in failures] == [
        "stage3_patch_boundary",
        "unwrap_smoothing",
        "unwrapped_noise_statistics",
    ]
    assert [failure.failing_key for failure in failures] == ["C_ps2", "msd", "dph_noise"]


def test_summarize_failures_includes_trace_guidance() -> None:
    report = VerificationReport(
        comparisons=[
            FileComparison("ifgstd2.mat", False, "Value mismatch for key 'ifg_std', max_abs=0.125"),
            FileComparison("mean_v.mat", False, "Value mismatch for key 'm', max_abs=8.3154"),
        ]
    )

    summary = summarize_failures(report)

    assert summary["failed"] == 2
    assert [group["failure_class"] for group in summary["groups"]] == [
        "unwrap_smoothing",
        "unwrapped_noise_statistics",
    ]
    assert summary["first_boundary_failure"]["path"] == "ifgstd2.mat"
    assert summary["trace"]["stage3_4_residual_present"] is False
    assert summary["trace"]["stage3_4_coupling_evidence_present"] is False


def test_summarize_failures_prioritizes_earliest_stage_boundary() -> None:
    report = VerificationReport(
        comparisons=[
            FileComparison(
                "uw_space_time.mat",
                False,
                "Shape mismatch for key 'dph_noise': (3, 4) != (5, 4)",
                failure_kind="shape_mismatch",
                failing_key="dph_noise",
                shape_run=(3, 4),
                shape_oracle=(5, 4),
            ),
            FileComparison(
                "PATCH_1/pm1.mat",
                False,
                "Value mismatch for key 'C_ps', max_abs=1.25",
                failure_kind="value_mismatch",
                failing_key="C_ps",
                shape_run=(2,),
                shape_oracle=(2,),
                max_abs=1.25,
            ),
        ]
    )

    summary = summarize_failures(report)

    assert summary["first_boundary_failure"] == {
        "path": "PATCH_1/pm1.mat",
        "message": "Value mismatch for key 'C_ps', max_abs=1.25",
        "stage_scope": "stage2",
        "failure_class": "stage2_patch_boundary",
        "label": "Stage 2 patch boundary",
        "failing_key": "C_ps",
        "failure_kind": "value_mismatch",
        "shape_run": [2],
        "shape_oracle": [2],
        "max_abs": 1.25,
        "guidance": (
            "pm1.mat diverges before later patch stages; fix stage-2 parity before changing stage-3/4 or "
            "downstream code."
        ),
    }
    assert summary["trace"]["stage2_residual_present"] is True


def _compare_payloads(tmp_path: Path, run_payload: dict[str, np.ndarray], golden_payload: dict[str, np.ndarray]) -> bool:
    run_path = tmp_path / "run.mat"
    golden_path = tmp_path / "golden.mat"
    write_mat(run_path, run_payload)
    write_mat(golden_path, golden_payload)
    ok, _, _ = _compare_mat(run_path, golden_path, ToleranceConfig())
    return ok


def test_verify_compares_complex_phase_magnitude(tmp_path: Path) -> None:
    assert not _compare_payloads(
        tmp_path,
        {"ph": np.asarray([[0.0 + 2.0j]])},
        {"ph": np.asarray([[0.0 + 1.0j]])},
    )


def test_verify_does_not_wrap_unwrapped_phase_products(tmp_path: Path) -> None:
    for key in ("ph_uw", "dph_space_uw"):
        assert not _compare_payloads(
            tmp_path,
            {key: np.asarray([[2.0 * np.pi]])},
            {key: np.asarray([[0.0]])},
        )


def test_verify_retains_wrap_equivalence_for_angular_noise(tmp_path: Path) -> None:
    assert _compare_payloads(
        tmp_path,
        {"dph_noise": np.asarray([[2.0 * np.pi + 0.25]])},
        {"dph_noise": np.asarray([[0.25]])},
    )


def test_sparse_dimensions_are_exact_even_with_numeric_tolerance(tmp_path: Path) -> None:
    from scipy import sparse

    run = tmp_path / "run.mat"
    golden = tmp_path / "golden.mat"
    write_mat(run, {"A": sparse.csc_matrix((2, 3))})
    write_mat(golden, {"A": sparse.csc_matrix((100, 3))})
    ok, _, details = _compare_mat(run, golden, ToleranceConfig(atol=1000.0))
    assert not ok
    assert details["failure_kind"] == "shape_mismatch"


def test_same_size_corrupt_files_fail(tmp_path: Path) -> None:
    from pystamps.verify import verify_run_against_golden

    run, golden = tmp_path / "run", tmp_path / "golden"
    run.mkdir()
    golden.mkdir()
    (run / "index.bin").write_bytes(b"abc")
    (golden / "index.bin").write_bytes(b"abd")
    report = verify_run_against_golden(run, golden, ToleranceConfig(), ("*.bin",))
    assert [item.failure_kind for item in report.failures] == ["content_mismatch"]


def test_hdf5_sparse_fallback_keeps_trailing_empty_rows(tmp_path: Path) -> None:
    import h5py

    from pystamps.io.mat import _decode_h5_dataset

    with h5py.File(tmp_path / "sparse.h5", "w") as handle:
        matrix = handle.create_group("A")
        matrix.attrs["MATLAB_sparse"] = 100
        matrix["jc"] = [0, 0, 0, 0]
        decoded = _decode_h5_dataset(matrix, handle)
        assert decoded.shape == (100, 3)
        assert decoded.nnz == 0
