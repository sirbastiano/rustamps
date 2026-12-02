from pathlib import Path

import numpy as np

from notebooks import rustamps_nb as nb


def test_notebook_comparison_rejects_unexpected_nan(monkeypatch):
    def read(path):
        value = np.nan if path.name == "run.mat" else 1.0
        return {"K_ps": np.array([[value, 1.0]])}

    monkeypatch.setattr(nb, "read_mat", read)
    frame = nb.compare_mat(Path("run.mat"), Path("pm1.mat"))
    assert not nb.evaluate(frame)["pass"].any()


def test_notebook_phase_comparison_rejects_zero_magnitude(monkeypatch, tmp_path):
    run = tmp_path / "run"

    def read(path):
        value = 0j if run in path.parents else 1j
        return {"ph_rc": np.array([[value]]), "ph_reref": np.array([[1j]])}

    monkeypatch.setattr(nb, "read_mat", read)
    result = nb.compare_files(run, ["rc2.mat"]).set_index("variable")
    assert not result.loc["ph_rc (phase)", "pass"]


def test_notebook_complex_nan_components_and_infinities(monkeypatch):
    run = {"a": np.array([complex(np.nan, 1)]), "b": np.array([np.inf])}
    golden = {"a": np.array([complex(1, np.nan)]), "b": np.array([np.inf])}
    monkeypatch.setattr(nb, "read_mat", lambda path: run if path.name == "run.mat" else golden)
    result = nb.compare_mat(Path("run.mat"), Path("golden.mat")).set_index("variable")
    assert result.loc["a", "status"] == "DIFF"
    assert result.loc["b", "status"] == "EXACT"
