use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{run_pipeline, PipelineContext, PipelineError, StageExecutor};
use crate::RunConfig;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rustamps-runner-{nonce}"));
        fs::create_dir_all(root.join("PATCH_1")).unwrap();
        Self(root)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ThreadCountExecutor(AtomicUsize);

impl StageExecutor for ThreadCountExecutor {
    fn run_patch(
        &self,
        _stage: u8,
        _patch: &Path,
        _config: &RunConfig,
    ) -> Result<String, PipelineError> {
        self.0.store(rayon::current_num_threads(), Ordering::SeqCst);
        Ok("observed worker pool".to_owned())
    }

    fn run_merged(
        &self,
        _stage: u8,
        _root: &Path,
        _config: &RunConfig,
    ) -> Result<String, PipelineError> {
        unreachable!()
    }
}

#[test]
fn configured_cpu_workers_builds_the_pipeline_rayon_pool() {
    let temp = Temp::new();
    let mut config = RunConfig::default();
    config.runtime.cpu_workers = 3;
    let executor = ThreadCountExecutor(AtomicUsize::new(0));
    let report = run_pipeline(
        &PipelineContext {
            dataset_root: temp.0.clone(),
            config,
            start_step: 1,
            end_step: 1,
            dry_run: false,
        },
        &executor,
    )
    .unwrap();
    assert!(report.ok());
    assert_eq!(executor.0.load(Ordering::SeqCst), 3);
}

fn context(root: &Path, start_step: u8, end_step: u8) -> PipelineContext {
    PipelineContext {
        dataset_root: root.to_owned(),
        config: RunConfig::default(),
        start_step,
        end_step,
        dry_run: false,
    }
}

#[test]
fn patch_stages_require_a_patch() {
    let temp = Temp::new();
    fs::remove_dir(temp.0.join("PATCH_1")).unwrap();
    let executor = ThreadCountExecutor(AtomicUsize::new(0));
    let error = run_pipeline(&context(&temp.0, 1, 4), &executor).unwrap_err();
    assert!(error.to_string().contains("no patches"));
}

#[test]
fn failed_patch_rerun_is_retried_despite_old_marker() {
    let temp = Temp::new();
    let patch = temp.0.join("PATCH_1");
    let second = temp.0.join("PATCH_2");
    fs::create_dir(&second).unwrap();
    for path in [&patch, &second] {
        fs::write(path.join("ps1.mat"), []).unwrap();
        fs::write(path.join("pm1.mat"), []).unwrap();
    }
    let failure = run_pipeline(&context(&temp.0, 2, 2), &crate::NativeExecutor).unwrap();
    assert!(!failure.ok());
    assert!(patch.join("pm1.mat").is_file());
    assert_eq!(crate::collect_status(&temp.0).unwrap().patches[0].stage, 1);

    let executor = ThreadCountExecutor(AtomicUsize::new(0));
    let retry = run_pipeline(&context(&temp.0, 0, 2), &executor).unwrap();
    assert_eq!(retry.results[0].status, "skipped_existing");
    assert_eq!(retry.results[1].status, "skipped_existing");
    assert_eq!(retry.results[2].status, "completed");
    assert_eq!(retry.results[3].status, "completed");
    assert_eq!(crate::collect_status(&temp.0).unwrap().patches[0].stage, 2);
}

struct MergedExecutor;

impl StageExecutor for MergedExecutor {
    fn run_patch(&self, _: u8, _: &Path, _: &RunConfig) -> Result<String, PipelineError> {
        unreachable!()
    }

    fn run_merged(&self, stage: u8, root: &Path, _: &RunConfig) -> Result<String, PipelineError> {
        let marker = super::MERGED_ARTIFACTS[usize::from(stage - 5)];
        fs::write(root.join(marker), b"new")?;
        Ok(String::new())
    }
}

#[test]
fn stage6_rerun_preserves_feedback_and_requires_new_stage7() {
    let temp = Temp::new();
    for marker in super::PATCH_ARTIFACTS {
        fs::write(temp.0.join("PATCH_1").join(marker), []).unwrap();
    }
    for marker in super::MERGED_ARTIFACTS {
        fs::write(temp.0.join(marker), b"old").unwrap();
    }
    let report = run_pipeline(&context(&temp.0, 6, 6), &MergedExecutor).unwrap();
    assert!(report.ok());
    assert_eq!(fs::read(temp.0.join("scla2.mat")).unwrap(), b"old");
    assert_eq!(crate::collect_status(&temp.0).unwrap().merged_stage, 6);
    let premature = run_pipeline(&context(&temp.0, 8, 8), &MergedExecutor).unwrap();
    assert!(!premature.ok());
    let resumed = run_pipeline(&context(&temp.0, 0, 8), &MergedExecutor).unwrap();
    assert!(resumed.ok());
    let completed = resumed
        .results
        .iter()
        .filter(|row| row.status == "completed")
        .map(|row| row.stage)
        .collect::<Vec<_>>();
    assert_eq!(completed, [7, 8]);
    assert_eq!(fs::read(temp.0.join("scla2.mat")).unwrap(), b"new");
}
