//! Reading and editing processing parameters: `parms.mat`, `localparms.mat`
//! and the user-facing `params.ini`.
//!
//! The stages look up `parms.mat` in their directory or its parent and let
//! `localparms.mat` in their directory override it, like StaMPS `getparm`.
//! Edits go to that `parms.mat`, like StaMPS `setparm`.

pub mod ini;
pub mod registry;
pub mod value;

use std::fs;
use std::path::{Path, PathBuf};

use rustamps_io::{read_mat, write_mat, MatFile, MatValue};
use serde::Serialize;

pub use registry::{find, Kind, Rule, Spec, PARAMETERS};

const PARMS: &str = "parms.mat";
const LOCAL: &str = "localparms.mat";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Default,
    Parms,
    Localparms,
}

#[derive(Debug, Serialize)]
pub struct Entry {
    pub name: String,
    pub value: String,
    pub default: Option<String>,
    pub source: Source,
    pub section: Option<&'static str>,
    pub stages: Vec<u8>,
    /// False for keys in `parms.mat` that no native stage reads.
    pub known: bool,
    pub help: Option<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct Change {
    pub name: String,
    pub old: Option<String>,
    pub new: String,
    /// Earliest stage that reads the parameter; rerun from here.
    pub first_stage: Option<u8>,
    /// `localparms.mat` sets the same key and still wins over the new value.
    pub shadowed_by_localparms: bool,
}

/// The parameter files seen from one processing directory.
pub struct Store {
    dir: PathBuf,
    parms_path: PathBuf,
    parms: MatFile,
    local: MatFile,
}

impl Store {
    pub fn open(dir: &Path) -> Result<Self, String> {
        if !dir.is_dir() {
            return Err(format!("{} is not a directory", dir.display()));
        }
        let parms_path = [Some(dir), dir.parent()]
            .into_iter()
            .flatten()
            .map(|candidate| candidate.join(PARMS))
            .find(|path| path.is_file())
            .unwrap_or_else(|| dir.join(PARMS));
        let parms = load(&parms_path)?;
        let local = load(&dir.join(LOCAL))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            parms_path,
            parms,
            local,
        })
    }

    pub fn parms_path(&self) -> &Path {
        &self.parms_path
    }

    /// `params.ini` lives next to the `parms.mat` it feeds.
    pub fn ini_path(&self) -> PathBuf {
        self.parms_path.with_file_name(ini::FILE_NAME)
    }

    pub fn localparms_path(&self) -> PathBuf {
        self.dir.join(LOCAL)
    }

    /// Effective value of one parameter, as the stages would see it.
    pub fn get(&self, name: &str) -> Result<Entry, String> {
        let spec = registry::find(name);
        let key = spec.map_or(name, |spec| spec.name);
        if spec.is_none() && !self.parms.contains_key(key) && !self.local.contains_key(key) {
            return Err(unknown(name));
        }
        Ok(self.entry(key, spec))
    }

    /// Every known parameter, then (with `all`) the other keys in the files.
    pub fn list(&self, all: bool) -> Vec<Entry> {
        let mut entries = PARAMETERS
            .iter()
            .map(|spec| self.entry(spec.name, Some(spec)))
            .collect::<Vec<_>>();
        if all {
            let mut extra = self
                .parms
                .keys()
                .chain(self.local.keys())
                .filter(|key| registry::find(key).is_none())
                .cloned()
                .collect::<Vec<_>>();
            extra.sort();
            extra.dedup();
            entries.extend(extra.iter().map(|key| self.entry(key, None)));
        }
        entries
    }

    fn entry(&self, key: &str, spec: Option<&'static Spec>) -> Entry {
        let (value, source) = if let Some(value) = self.local.get(key) {
            (value::render(value), Source::Localparms)
        } else if let Some(value) = self.parms.get(key) {
            (value::render(value), Source::Parms)
        } else {
            (
                spec.map_or_else(String::new, |spec| spec.default.to_owned()),
                Source::Default,
            )
        };
        Entry {
            name: key.to_owned(),
            value,
            default: spec.map(|spec| spec.default.to_owned()),
            source,
            section: spec.map(|spec| spec.section),
            stages: spec.map_or_else(Vec::new, |spec| spec.stages.to_vec()),
            known: spec.is_some(),
            help: spec.map(|spec| spec.help),
        }
    }

    /// Sets one value in memory; `save` writes it. Unknown names and values
    /// the native stages reject need `force`.
    pub fn assign(&mut self, name: &str, raw: &str, force: bool) -> Result<Option<Change>, String> {
        let spec = registry::find(name);
        let (key, value) = match spec {
            Some(spec) => {
                let value = value::parse(spec.kind, raw)
                    .map_err(|error| format!("{}: {error}", spec.name))?;
                if !force {
                    check_rule(spec, &value)?;
                }
                (spec.name.to_owned(), value)
            }
            None if force => (name.to_owned(), value::parse_unknown(raw)),
            None => {
                return Err(format!(
                    "{}; pass --force to write it anyway",
                    unknown(name)
                ))
            }
        };
        let new = value::render(&value);
        let old = self.parms.get(&key).map(value::render);
        if old.as_deref() == Some(new.as_str()) && same_type(self.parms.get(&key), &value) {
            return Ok(None);
        }
        // Writing the default of a missing key changes nothing the stages see.
        if old.is_none() && spec.is_some_and(|spec| spec.default == new) {
            return Ok(None);
        }
        self.parms.insert(key.clone(), value);
        Ok(Some(Change {
            shadowed_by_localparms: self.local.contains_key(&key),
            first_stage: spec.map(Spec::first_stage),
            name: key,
            old,
            new,
        }))
    }

    pub fn save(&self) -> Result<(), String> {
        let parent = self.parms_path.parent().unwrap_or(Path::new("."));
        let temp = parent.join(format!(".{PARMS}.tmp-{}", std::process::id()));
        write_mat(&temp, &self.parms).map_err(|error| error.to_string())?;
        fs::rename(&temp, &self.parms_path).map_err(|error| {
            let _ = fs::remove_file(&temp);
            format!("cannot replace {}: {error}", self.parms_path.display())
        })
    }

    /// A `params.ini` with the current `parms.mat` values; defaults fill
    /// the parameters it does not set.
    pub fn render_ini(&self) -> String {
        ini::render(|spec| match self.parms.get(spec.name) {
            Some(value) => value::render(value),
            None => spec.default.to_owned(),
        })
    }
}

/// A `params.ini` holding the documented defaults.
pub fn default_ini() -> String {
    ini::render(|spec| spec.default.to_owned())
}

/// Sets parameters in `parms.mat` and, when it exists, in `params.ini` too,
/// so the next `rustamps run` does not put the old value back.
pub fn set(
    dir: &Path,
    assignments: &[(String, String)],
    force: bool,
) -> Result<Vec<Change>, String> {
    let mut store = Store::open(dir)?;
    let mut changes = Vec::new();
    for (name, raw) in assignments {
        if let Some(change) = store.assign(name, raw, force)? {
            changes.push(change);
        }
    }
    if !changes.is_empty() {
        store.save()?;
    }
    let ini_path = store.ini_path();
    if ini_path.is_file() {
        let original = fs::read_to_string(&ini_path).map_err(|error| error.to_string())?;
        let existing =
            ini::parse(&original).map_err(|error| format!("{}: {error}", ini_path.display()))?;
        let mut text = original.clone();
        for (name, _) in assignments {
            let key = registry::find(name).map_or(name.as_str(), |spec| spec.name);
            let rendered = store.parms.get(key).map(value::render).unwrap_or_default();
            let current = existing.iter().find(|entry| entry.name == key);
            if current.is_none_or(|entry| entry.value != rendered) {
                text = ini::update(&text, key, &rendered);
            }
        }
        if text != original {
            fs::write(&ini_path, text).map_err(|error| error.to_string())?;
        }
    }
    Ok(changes)
}

/// Writes every value of a `params.ini` into `parms.mat`. Returns what
/// changed; `parms.mat` is left untouched when nothing did or on `dry_run`.
pub fn apply_ini(dir: &Path, file: Option<&Path>, dry_run: bool) -> Result<Vec<Change>, String> {
    let mut store = Store::open(dir)?;
    let path = file.map_or_else(|| store.ini_path(), Path::to_path_buf);
    let text = fs::read_to_string(&path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let entries = ini::parse(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut changes = Vec::new();
    for entry in entries {
        let force = registry::find(&entry.name).is_none();
        let change = store
            .assign(&entry.name, &entry.value, force)
            .map_err(|error| format!("{} line {}: {error}", path.display(), entry.line))?;
        changes.extend(change);
    }
    if !changes.is_empty() && !dry_run {
        store.save()?;
    }
    Ok(changes)
}

/// Applies `params.ini` next to the dataset's `parms.mat` if there is one.
pub fn apply_ini_if_present(dir: &Path, dry_run: bool) -> Result<Option<Vec<Change>>, String> {
    let store = Store::open(dir)?;
    if !store.ini_path().is_file() {
        return Ok(None);
    }
    apply_ini(dir, None, dry_run).map(Some)
}

fn load(path: &Path) -> Result<MatFile, String> {
    if path.is_file() {
        read_mat(path).map_err(|error| format!("{}: {error}", path.display()))
    } else {
        Ok(MatFile::new())
    }
}

fn unknown(name: &str) -> String {
    format!("`{name}` is not a parameter rustamps reads (see `rustamps params list`)")
}

fn same_type(old: Option<&MatValue>, new: &MatValue) -> bool {
    matches!(
        (old, new),
        (Some(MatValue::Char(_)), MatValue::Char(_)) | (Some(MatValue::F64(_)), MatValue::F64(_))
    )
}

fn check_rule(spec: &Spec, value: &MatValue) -> Result<(), String> {
    let rendered = value::render(value);
    let accepted = match spec.rule {
        Rule::Any => true,
        Rule::OneOf(options) => options
            .iter()
            .any(|option| option.eq_ignore_ascii_case(&rendered)),
        Rule::Zero => rendered == "0",
    };
    if accepted {
        Ok(())
    } else {
        Err(format!(
            "{}={rendered} is not supported by the native stages ({}); pass --force to write it anyway",
            spec.name, spec.help
        ))
    }
}

#[cfg(test)]
mod tests {
    use rustamps_io::write_mat;

    use super::*;

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "rustamps-params-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn seed(root: &Path) {
        let mut parms = MatFile::new();
        parms.insert("heading".to_owned(), value::number(190.0));
        parms.insert("lambda".to_owned(), value::number(0.0555));
        parms.insert("scla_deramp".to_owned(), value::text("n"));
        parms.insert("plot_scatterer_size".to_owned(), value::number(120.0));
        write_mat(root.join(PARMS), &parms).unwrap();
    }

    #[test]
    fn set_writes_parms_and_reports_rerun_stage() {
        let temp = Temp::new("set");
        seed(&temp.0);
        let changes = set(
            &temp.0,
            &[("SCLA_DERAMP".to_owned(), "'y'".to_owned())],
            false,
        )
        .unwrap();
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].name, "scla_deramp");
        assert_eq!(changes[0].old.as_deref(), Some("n"));
        assert_eq!(changes[0].first_stage, Some(6));
        let parms = read_mat(temp.0.join(PARMS)).unwrap();
        assert_eq!(value::render(&parms["scla_deramp"]), "y");
        assert_eq!(value::render(&parms["heading"]), "190");
        assert_eq!(value::render(&parms["plot_scatterer_size"]), "120");
    }

    #[test]
    fn set_refuses_unsupported_values_and_unknown_names_without_force() {
        let temp = Temp::new("refuse");
        seed(&temp.0);
        let one = |name: &str, value: &str| vec![(name.to_owned(), value.to_owned())];
        assert!(set(&temp.0, &one("small_baseline_flag", "y"), false).is_err());
        assert!(set(&temp.0, &one("no_such_parm", "1"), false).is_err());
        assert!(set(&temp.0, &one("clap_win", "big"), true).is_err());
        assert_eq!(
            set(&temp.0, &one("no_such_parm", "1"), true).unwrap().len(),
            1
        );
    }

    #[test]
    fn patch_directories_edit_the_parent_parms_and_see_localparms() {
        let temp = Temp::new("patch");
        seed(&temp.0);
        let patch = temp.0.join("PATCH_1");
        fs::create_dir_all(&patch).unwrap();
        let mut local = MatFile::new();
        local.insert("clap_win".to_owned(), value::number(16.0));
        write_mat(patch.join(LOCAL), &local).unwrap();
        let store = Store::open(&patch).unwrap();
        assert_eq!(store.parms_path(), temp.0.join(PARMS));
        let entry = store.get("clap_win").unwrap();
        assert_eq!(
            (entry.value.as_str(), entry.source),
            ("16", Source::Localparms)
        );
        let changes = set(&patch, &[("clap_win".to_owned(), "64".to_owned())], false).unwrap();
        assert!(changes[0].shadowed_by_localparms);
    }

    #[test]
    fn ini_round_trip_applies_only_changes() {
        let temp = Temp::new("ini");
        seed(&temp.0);
        let store = Store::open(&temp.0).unwrap();
        let text = store.render_ini();
        assert!(text.contains("\nscla_deramp = n\n"));
        assert!(text.contains("\n# heading = 190\n"));
        fs::write(store.ini_path(), &text).unwrap();
        assert!(apply_ini_if_present(&temp.0, false)
            .unwrap()
            .unwrap()
            .iter()
            .all(|change| { change.old.is_none() }));
        let edited = ini::update(&text, "scla_deramp", "y");
        fs::write(store.ini_path(), edited).unwrap();
        let dry = apply_ini(&temp.0, None, true).unwrap();
        assert_eq!(dry.len(), 1);
        assert_eq!(
            value::render(&read_mat(temp.0.join(PARMS)).unwrap()["scla_deramp"]),
            "n"
        );
        let applied = apply_ini(&temp.0, None, false).unwrap();
        assert_eq!(applied[0].new, "y");
        assert!(apply_ini(&temp.0, None, false).unwrap().is_empty());
        // `set` keeps the ini in step so the next run does not revert it.
        set(
            &temp.0,
            &[("scla_deramp".to_owned(), "n".to_owned())],
            false,
        )
        .unwrap();
        assert!(fs::read_to_string(store.ini_path())
            .unwrap()
            .contains("\nscla_deramp = n\n"));
        assert!(apply_ini(&temp.0, None, false).unwrap().is_empty());
    }

    #[test]
    fn ini_errors_name_the_line() {
        let temp = Temp::new("ini-error");
        seed(&temp.0);
        fs::write(temp.0.join(ini::FILE_NAME), "# x\nscla_method = L1\n").unwrap();
        let error = apply_ini(&temp.0, None, false).unwrap_err();
        assert!(error.contains("line 2"), "{error}");
    }

    #[test]
    fn shipped_default_ini_is_current() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/params.ini");
        // Windows checkouts may convert line endings to CRLF.
        let shipped = fs::read_to_string(&path)
            .unwrap_or_default()
            .replace("\r\n", "\n");
        assert!(
            shipped == default_ini(),
            "configs/params.ini is out of date; regenerate it with \
             `cargo run -- params init --defaults --output configs/params.ini --force`"
        );
    }
}
