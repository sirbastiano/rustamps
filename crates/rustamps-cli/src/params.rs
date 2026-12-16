use std::fs;
use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use rustamps_pipeline::parameters::{self, Change, Entry, Source, Store};

#[derive(Debug, Args)]
pub struct ParamsArgs {
    #[command(subcommand)]
    command: ParamsCommand,
}

#[derive(Debug, Subcommand)]
enum ParamsCommand {
    /// Show every parameter with its effective value and where it comes from.
    List {
        /// Dataset (or patch) directory.
        #[arg(long, default_value = ".")]
        dataset: PathBuf,
        /// Also show keys in parms.mat that rustamps does not read.
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Print the effective value of one parameter, like StaMPS getparm.
    Get {
        name: String,
        #[arg(long, default_value = ".")]
        dataset: PathBuf,
    },
    /// Write values into parms.mat, like StaMPS setparm.
    ///
    /// Takes `NAME VALUE` or any number of `NAME=VALUE`, for example
    /// `rustamps params set scla_deramp y` or `... set clap_win=16 clap_beta=0.5`.
    Set {
        #[arg(required = true, num_args = 1..)]
        assignments: Vec<String>,
        #[arg(long, default_value = ".")]
        dataset: PathBuf,
        /// Accept names rustamps does not read and values its stages reject.
        #[arg(long)]
        force: bool,
    },
    /// Write a params.ini to edit, holding the current parms.mat values.
    Init {
        #[arg(long, default_value = ".")]
        dataset: PathBuf,
        /// Use the documented defaults instead of the dataset's values.
        #[arg(long)]
        defaults: bool,
        /// Where to write; `-` prints it. Default: params.ini next to parms.mat.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Replace an existing file.
        #[arg(long)]
        force: bool,
    },
    /// Write the values of a params.ini into parms.mat.
    Apply {
        #[arg(long, default_value = ".")]
        dataset: PathBuf,
        /// Default: params.ini next to parms.mat.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Show what would change without writing.
        #[arg(long)]
        dry_run: bool,
    },
}

pub fn params(args: ParamsArgs) -> Result<(), String> {
    match args.command {
        ParamsCommand::List { dataset, all, json } => {
            let store = Store::open(&dataset)?;
            let entries = store.list(all);
            if json {
                println!("{}", serde_json::to_string_pretty(&entries).unwrap());
            } else {
                print_table(&store, &entries);
            }
            Ok(())
        }
        ParamsCommand::Get { name, dataset } => {
            println!("{}", Store::open(&dataset)?.get(&name)?.value);
            Ok(())
        }
        ParamsCommand::Set {
            assignments,
            dataset,
            force,
        } => {
            let pairs = split_assignments(&assignments)?;
            let changes = parameters::set(&dataset, &pairs, force)?;
            let store = Store::open(&dataset)?;
            report(&changes, &store, false);
            Ok(())
        }
        ParamsCommand::Init {
            dataset,
            defaults,
            output,
            force,
        } => {
            let text = if defaults {
                parameters::default_ini()
            } else {
                Store::open(&dataset)?.render_ini()
            };
            let beside_parms = output.is_none();
            let target = match output {
                Some(path) => path,
                None => Store::open(&dataset)?.ini_path(),
            };
            if target == Path::new("-") {
                print!("{text}");
                return Ok(());
            }
            if target.exists() && !force {
                return Err(format!(
                    "{} already exists; pass --force to replace it",
                    target.display()
                ));
            }
            fs::write(&target, text).map_err(|error| error.to_string())?;
            if beside_parms {
                eprintln!(
                    "wrote {}; edit it, then `rustamps run` applies it to parms.mat",
                    target.display()
                );
            } else {
                eprintln!("wrote {}", target.display());
            }
            Ok(())
        }
        ParamsCommand::Apply {
            dataset,
            file,
            dry_run,
        } => {
            let changes = parameters::apply_ini(&dataset, file.as_deref(), dry_run)?;
            let store = Store::open(&dataset)?;
            report(&changes, &store, dry_run);
            Ok(())
        }
    }
}

/// Applies `params.ini` before a run and reports what it changed.
pub fn apply_before_run(dataset: &Path, dry_run: bool) -> Result<(), String> {
    let Some(changes) = parameters::apply_ini_if_present(dataset, dry_run)? else {
        return Ok(());
    };
    if !changes.is_empty() {
        let store = Store::open(dataset)?;
        eprintln!("params.ini:");
        report(&changes, &store, dry_run);
    }
    Ok(())
}

fn split_assignments(items: &[String]) -> Result<Vec<(String, String)>, String> {
    if let [name, value] = items {
        if !name.contains('=') && !value.contains('=') {
            return Ok(vec![(name.clone(), value.clone())]);
        }
    }
    items
        .iter()
        .map(|item| {
            item.split_once('=')
                .map(|(name, value)| (name.trim().to_owned(), value.trim().to_owned()))
                .filter(|(name, _)| !name.is_empty())
                .ok_or_else(|| format!("expected NAME=VALUE, got `{item}`"))
        })
        .collect()
}

fn report(changes: &[Change], store: &Store, dry_run: bool) {
    if changes.is_empty() {
        eprintln!("no changes to {}", store.parms_path().display());
        return;
    }
    let verb = if dry_run { "would set" } else { "set" };
    for change in changes {
        let old = match (&change.old, parameters::find(&change.name)) {
            (Some(old), _) => old.clone(),
            (None, Some(spec)) => format!("unset, default {}", spec.default),
            (None, None) => "unset".to_owned(),
        };
        eprintln!("  {verb} {} = {} (was {old})", change.name, change.new);
        if change.shadowed_by_localparms {
            eprintln!(
                "    note: {} still overrides it",
                store.localparms_path().display()
            );
        }
    }
    if !dry_run {
        eprintln!("updated {}", store.parms_path().display());
    }
    if let Some(stage) = changes.iter().filter_map(|change| change.first_stage).min() {
        eprintln!("rerun from stage {stage} for the change to take effect (--start-step {stage})");
    }
}

fn print_table(store: &Store, entries: &[Entry]) {
    println!("parms.mat: {}", store.parms_path().display());
    if store.localparms_path().is_file() {
        println!("localparms.mat: {}", store.localparms_path().display());
    }
    let width = entries
        .iter()
        .map(|entry| entry.name.len())
        .max()
        .unwrap_or(0);
    let value_width = entries
        .iter()
        .map(|entry| entry.value.len())
        .max()
        .unwrap_or(0)
        .min(24);
    let mut section = None;
    for entry in entries {
        let current = entry.section.unwrap_or("not read by rustamps");
        if section != Some(current) {
            println!("\n[{current}]");
            section = Some(current);
        }
        let source = match entry.source {
            Source::Default => "default",
            Source::Parms => "parms",
            Source::Localparms => "localparms",
        };
        let changed = match (&entry.default, entry.source) {
            (Some(default), Source::Parms | Source::Localparms) if *default != entry.value => {
                format!("  (default {default})")
            }
            _ => String::new(),
        };
        println!(
            "  {:width$}  {:value_width$}  {source}{changed}",
            entry.name, entry.value
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignments_accept_pair_or_name_value_items() {
        let pair = split_assignments(&["scla_deramp".into(), "y".into()]).unwrap();
        assert_eq!(pair, [("scla_deramp".to_owned(), "y".to_owned())]);
        let items = split_assignments(&["clap_win=16".into(), "ref_lon = [1 2]".into()]).unwrap();
        assert_eq!(items[1], ("ref_lon".to_owned(), "[1 2]".to_owned()));
        assert!(split_assignments(&["clap_win".into()]).is_err());
    }
}
