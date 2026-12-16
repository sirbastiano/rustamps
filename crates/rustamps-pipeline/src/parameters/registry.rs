//! Every `parms.mat` parameter the native stages read, with the default the
//! stage code applies when the key is missing. A test checks the stage
//! sources against this table, so a new or changed `Params` lookup must be
//! recorded here too.

/// How a parameter is stored in `parms.mat` and written in `params.ini`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `'y'` or `'n'`, stored as a MATLAB char.
    Flag,
    /// Free text, stored as a MATLAB char.
    Text,
    /// One double.
    Number,
    /// A row of doubles, written `[a b]`.
    Vector,
    /// One-based interferogram indices, written `[1 4]`; `[]` is empty.
    Indices,
    /// Indices as above, or the text `all`.
    IndicesOrAll,
}

/// Values the native stages accept. Anything else makes a stage fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Any,
    /// Case-insensitive list of accepted values.
    OneOf(&'static [&'static str]),
    /// Only zero is implemented.
    Zero,
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub name: &'static str,
    pub section: &'static str,
    pub kind: Kind,
    /// Default in `params.ini` syntax.
    pub default: &'static str,
    /// Stages that read the parameter.
    pub stages: &'static [u8],
    pub rule: Rule,
    /// Written by `rustamps prep`; `params.ini` lists it commented out.
    pub derived: bool,
    pub help: &'static str,
}

impl Spec {
    pub fn first_stage(&self) -> u8 {
        self.stages.iter().copied().min().unwrap_or(1)
    }
}

pub const SECTIONS: &[(&str, &str)] = &[
    ("general", "Apply to several stages"),
    (
        "sensor",
        "Acquisition geometry, written by `rustamps prep snap`",
    ),
    ("stage2", "Stage 2: phase noise estimation"),
    ("stage3", "Stage 3: PS selection"),
    ("stage4", "Stage 4: PS weeding"),
    ("stage5", "Stage 5: phase correction and patch merge"),
    ("stage6", "Stage 6: phase unwrapping"),
    (
        "stage7",
        "Stage 7: spatially-correlated look-angle error (SCLA)",
    ),
    ("stage8", "Stage 8: spatially-correlated noise (SCN)"),
];

const fn spec(
    name: &'static str,
    section: &'static str,
    kind: Kind,
    default: &'static str,
    stages: &'static [u8],
    rule: Rule,
    help: &'static str,
) -> Spec {
    Spec {
        name,
        section,
        kind,
        default,
        stages,
        rule,
        derived: false,
        help,
    }
}

const YES: Rule = Rule::OneOf(&["y"]);
const NO: Rule = Rule::OneOf(&["n"]);

pub const PARAMETERS: &[Spec] = &[
    // general
    spec(
        "small_baseline_flag",
        "general",
        Kind::Flag,
        "n",
        &[2, 3, 4, 5, 6, 7, 8],
        NO,
        "Small-baseline processing. Native rustamps runs the single-master workflow only.",
    ),
    spec(
        "drop_ifg_index",
        "general",
        Kind::Indices,
        "[]",
        &[3, 4, 6, 7, 8],
        Rule::Any,
        "One-based interferogram indices to leave out of selection, weeding, unwrapping and SCLA.",
    ),
    spec(
        "max_topo_err",
        "general",
        Kind::Number,
        "20",
        &[2, 3, 6],
        Rule::Any,
        "Largest uncompensated DEM error (m); sets the look-angle search range.",
    ),
    // sensor
    Spec {
        derived: true,
        ..spec(
            "heading",
            "sensor",
            Kind::Number,
            "nan",
            &[1, 5],
            Rule::Any,
            "Satellite heading (degrees).",
        )
    },
    Spec {
        derived: true,
        ..spec(
            "lambda",
            "sensor",
            Kind::Number,
            "nan",
            &[1, 2, 3, 6],
            Rule::Any,
            "Radar wavelength (m).",
        )
    },
    // stage 2
    spec(
        "filter_grid_size",
        "stage2",
        Kind::Number,
        "50",
        &[2, 3],
        Rule::Any,
        "Resampling grid (m) for the adaptive phase filter.",
    ),
    spec(
        "filter_weighting",
        "stage2",
        Kind::Text,
        "P-square",
        &[2],
        Rule::OneOf(&["P-square", "psquare", "SNR", "signal-noise", "signal_noise"]),
        "Weighting of PS phase on the filter grid: P-square or SNR.",
    ),
    spec(
        "clap_win",
        "stage2",
        Kind::Number,
        "32",
        &[2, 3],
        Rule::Any,
        "CLAP filter window size (grid cells).",
    ),
    spec(
        "clap_alpha",
        "stage2",
        Kind::Number,
        "1",
        &[2, 3],
        Rule::Any,
        "CLAP adaptive (Goldstein) exponent.",
    ),
    spec(
        "clap_beta",
        "stage2",
        Kind::Number,
        "0.3",
        &[2, 3],
        Rule::Any,
        "CLAP weight of the adaptive part against the low-pass part.",
    ),
    spec(
        "clap_low_pass_wavelength",
        "stage2",
        Kind::Number,
        "800",
        &[2, 3],
        Rule::Any,
        "CLAP low-pass cutoff wavelength (m).",
    ),
    spec(
        "gamma_change_convergence",
        "stage2",
        Kind::Number,
        "0.005",
        &[2],
        Rule::Any,
        "Stop iterating when the change in mean coherence falls below this.",
    ),
    spec(
        "gamma_max_iterations",
        "stage2",
        Kind::Number,
        "3",
        &[2],
        Rule::Any,
        "Maximum coherence-estimation iterations.",
    ),
    spec(
        "quick_est_gamma_flag",
        "stage2",
        Kind::Flag,
        "y",
        &[2, 3],
        YES,
        "Quick coherence estimation. The legacy full estimator ('n') is not available.",
    ),
    // stage 3
    spec(
        "select_method",
        "stage3",
        Kind::Text,
        "DENSITY",
        &[3],
        Rule::OneOf(&["DENSITY", "PERCENT"]),
        "How the random-phase threshold is set: DENSITY or PERCENT.",
    ),
    spec(
        "density_rand",
        "stage3",
        Kind::Number,
        "20",
        &[3],
        Rule::Any,
        "With DENSITY: accepted random-phase pixels per km^2.",
    ),
    spec(
        "percent_rand",
        "stage3",
        Kind::Number,
        "20",
        &[3],
        Rule::Any,
        "With PERCENT: accepted percentage of random-phase pixels.",
    ),
    spec(
        "gamma_stdev_reject",
        "stage3",
        Kind::Number,
        "0",
        &[3],
        Rule::Zero,
        "Bootstrap rejection on coherence standard deviation. Only 0 is supported.",
    ),
    spec(
        "select_reest_gamma_flag",
        "stage3",
        Kind::Flag,
        "y",
        &[3],
        Rule::Any,
        "Re-estimate coherence of the selected PS without their own phase.",
    ),
    spec(
        "slc_osf",
        "stage3",
        Kind::Number,
        "1",
        &[3],
        Rule::Any,
        "SLC oversampling factor used in coherence re-estimation.",
    ),
    // stage 4
    spec(
        "weed_standard_dev",
        "stage4",
        Kind::Number,
        "1",
        &[4],
        Rule::Any,
        "Drop PS whose phase-noise standard deviation (rad) exceeds this.",
    ),
    spec(
        "weed_max_noise",
        "stage4",
        Kind::Number,
        "inf",
        &[4],
        Rule::Any,
        "Drop PS with a single-interferogram noise (rad) above this.",
    ),
    spec(
        "weed_zero_elevation",
        "stage4",
        Kind::Flag,
        "n",
        &[4],
        Rule::Any,
        "Drop PS with zero elevation (sea).",
    ),
    spec(
        "weed_neighbours",
        "stage4",
        Kind::Flag,
        "n",
        &[4],
        Rule::Any,
        "Keep only the best PS among adjacent pixels.",
    ),
    spec(
        "weed_time_win",
        "stage4",
        Kind::Number,
        "730",
        &[4],
        Rule::Any,
        "Time window (days) of the smoothing filter used for noise estimation.",
    ),
    // stage 5
    spec(
        "merge_resample_size",
        "stage5",
        Kind::Number,
        "0",
        &[5],
        Rule::Zero,
        "Resampling grid (m) when merging patches. Only 0 (no resampling) is supported.",
    ),
    // stage 6
    spec(
        "unwrap_method",
        "stage6",
        Kind::Text,
        "3D",
        &[6],
        Rule::OneOf(&["3D", "3D_NEW", "3D_FULL"]),
        "Unwrapping algorithm; all accepted values run the 3D_FULL path.",
    ),
    spec(
        "unwrap_grid_size",
        "stage6",
        Kind::Number,
        "200",
        &[6],
        Rule::Any,
        "Resampling grid (m) for unwrapping.",
    ),
    spec(
        "unwrap_gold_n_win",
        "stage6",
        Kind::Number,
        "32",
        &[6],
        Rule::Any,
        "Goldstein prefilter window (grid cells); must be even.",
    ),
    spec(
        "unwrap_gold_alpha",
        "stage6",
        Kind::Number,
        "0.8",
        &[6],
        Rule::Any,
        "Goldstein prefilter exponent.",
    ),
    spec(
        "unwrap_time_win",
        "stage6",
        Kind::Number,
        "730",
        &[6],
        Rule::Any,
        "Time window (days) for temporal smoothing during unwrapping.",
    ),
    spec(
        "unwrap_prefilter_flag",
        "stage6",
        Kind::Flag,
        "y",
        &[6],
        Rule::Any,
        "Goldstein-filter the phase before unwrapping.",
    ),
    spec(
        "unwrap_la_error_flag",
        "stage6",
        Kind::Flag,
        "y",
        &[6],
        YES,
        "Estimate look-angle error while unwrapping. Required by the 3D_FULL path.",
    ),
    spec(
        "unwrap_spatial_cost_func_flag",
        "stage6",
        Kind::Flag,
        "n",
        &[6],
        NO,
        "Custom spatial cost function. Not supported.",
    ),
    spec(
        "unwrap_patch_phase",
        "stage6",
        Kind::Flag,
        "n",
        &[6],
        NO,
        "Use the patch phase from Stage 3. Not supported.",
    ),
    spec(
        "unwrap_hold_good_values",
        "stage6",
        Kind::Flag,
        "n",
        &[6],
        NO,
        "Keep previously well-unwrapped values. Not supported.",
    ),
    spec(
        "subtr_tropo",
        "stage6",
        Kind::Flag,
        "n",
        &[6, 7],
        NO,
        "Subtract a tropospheric correction. Not supported.",
    ),
    spec(
        "scla_deramp",
        "stage6",
        Kind::Flag,
        "n",
        &[6, 7],
        Rule::Any,
        "Estimate and remove a phase ramp with SCLA; Stage 6 then needs scla_smooth2.mat from Stage 7.",
    ),
    // stage 7
    spec(
        "scla_method",
        "stage7",
        Kind::Text,
        "L2",
        &[7],
        Rule::OneOf(&["L2"]),
        "SCLA inversion norm. Only L2 is supported.",
    ),
    spec(
        "scla_drop_index",
        "stage7",
        Kind::Indices,
        "[]",
        &[7],
        Rule::Any,
        "One-based interferogram indices left out of SCLA estimation only.",
    ),
    spec(
        "ref_lon",
        "stage7",
        Kind::Vector,
        "[-inf inf]",
        &[7],
        Rule::Any,
        "Reference area longitude bounds [min max].",
    ),
    spec(
        "ref_lat",
        "stage7",
        Kind::Vector,
        "[-inf inf]",
        &[7],
        Rule::Any,
        "Reference area latitude bounds [min max].",
    ),
    spec(
        "ref_centre_lonlat",
        "stage7",
        Kind::Vector,
        "[0 0]",
        &[7],
        Rule::Any,
        "Reference circle centre [lon lat], used when ref_radius is finite.",
    ),
    spec(
        "ref_radius",
        "stage7",
        Kind::Number,
        "inf",
        &[7],
        Rule::Any,
        "Reference circle radius (m); inf uses the whole area, -inf no reference.",
    ),
    // stage 8
    spec(
        "scn_wavelength",
        "stage8",
        Kind::Number,
        "100",
        &[8],
        Rule::Any,
        "Spatial filter wavelength (m) for SCN.",
    ),
    spec(
        "scn_time_win",
        "stage8",
        Kind::Number,
        "365",
        &[8],
        Rule::Any,
        "Temporal filter window (days) for SCN.",
    ),
    spec(
        "scn_deramp_ifg",
        "stage8",
        Kind::IndicesOrAll,
        "[]",
        &[8],
        Rule::Any,
        "Interferograms to deramp before SCN: [] none, all, or one-based indices.",
    ),
    spec(
        "scn_kriging_flag",
        "stage8",
        Kind::Flag,
        "n",
        &[8],
        NO,
        "Kriging interpolation of SCN. Not supported.",
    ),
];

pub fn find(name: &str) -> Option<&'static Spec> {
    PARAMETERS
        .iter()
        .find(|spec| spec.name.eq_ignore_ascii_case(name))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::parameters::value::{parse, render};

    #[test]
    fn names_are_unique_and_sections_known() {
        let mut names = BTreeSet::new();
        for spec in PARAMETERS {
            assert!(names.insert(spec.name), "duplicate {}", spec.name);
            assert!(
                SECTIONS.iter().any(|(section, _)| *section == spec.section),
                "{} has unknown section {}",
                spec.name,
                spec.section
            );
            let value = parse(spec.kind, spec.default)
                .unwrap_or_else(|error| panic!("{} default: {error}", spec.name));
            assert_eq!(
                render(&value),
                spec.default,
                "{} default is not canonical",
                spec.name
            );
        }
    }

    /// Every `Params` lookup in the native stages must be in the registry with
    /// the same literal default.
    #[test]
    fn registry_matches_stage_sources() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/native");
        let mut files = Vec::new();
        collect(&root, &mut files);
        let mut seen = BTreeSet::new();
        for file in files {
            let source = fs::read_to_string(&file).unwrap();
            if file.ends_with("params.rs") {
                continue;
            }
            for (method, name, default) in lookups(&source) {
                let spec = find(&name).unwrap_or_else(|| {
                    panic!(
                        "{}: `{name}` is read but missing from the registry",
                        file.display()
                    )
                });
                seen.insert(spec.name);
                let Some(default) = default else { continue };
                let expected = match method.as_str() {
                    "scalar" => literal_number(&default),
                    "flag" => match default.as_str() {
                        "true" => Some("y".to_owned()),
                        "false" => Some("n".to_owned()),
                        _ => None,
                    },
                    "text" => default
                        .strip_prefix('"')
                        .and_then(|value| value.strip_suffix('"'))
                        .map(|value| {
                            if value.is_empty() {
                                "[]".to_owned()
                            } else {
                                value.to_owned()
                            }
                        }),
                    "vector" => literal_vector(&default),
                    _ => None,
                };
                if let Some(expected) = expected {
                    assert_eq!(
                        expected,
                        spec.default,
                        "{}: default of `{name}` differs from the registry",
                        file.display()
                    );
                }
            }
        }
        for spec in PARAMETERS {
            assert!(
                seen.contains(spec.name),
                "`{}` is in the registry but never read",
                spec.name
            );
        }
    }

    fn collect(dir: &Path, files: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if path.is_dir() {
                collect(&path, files);
            } else if name.ends_with(".rs") && !name.contains("test") {
                files.push(path);
            }
        }
    }

    /// Finds `.scalar("name", default)`-style calls, the `(name, default)`
    /// tables in flag validation, and the `ref_x`/`bounds` helpers.
    fn lookups(source: &str) -> Vec<(String, String, Option<String>)> {
        let mut found = Vec::new();
        for method in ["scalar", "flag", "text", "vector", "indices"] {
            let needle = format!(".{method}(\"");
            let mut rest = source;
            while let Some(start) = rest.find(&needle) {
                rest = &rest[start + needle.len()..];
                let end = rest.find('"').unwrap();
                let name = rest[..end].to_owned();
                let args = &rest[end + 1..];
                let default = args
                    .strip_prefix(", ")
                    .map(|tail| tail[..closing(tail)].trim().to_owned());
                found.push((method.to_owned(), name, default));
            }
        }
        for line in source.lines() {
            let line = line.trim();
            if let Some(inner) = line.strip_prefix("(\"") {
                if let Some((name, tail)) = inner.split_once("\", ") {
                    let value = tail.trim_end_matches("),").trim_end_matches(')');
                    if value == "true" || value == "false" {
                        found.push(("flag".to_owned(), name.to_owned(), Some(value.to_owned())));
                    }
                }
            }
        }
        if source.contains("fn bounds(params: &Params") {
            for name in ["ref_lon", "ref_lat"] {
                found.push((
                    "vector".to_owned(),
                    name.to_owned(),
                    Some("&[f64::NEG_INFINITY, f64::INFINITY]".to_owned()),
                ));
            }
        }
        found
    }

    fn closing(text: &str) -> usize {
        let mut depth = 0_i32;
        for (index, ch) in text.char_indices() {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' if depth == 0 => return index,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
        }
        text.len()
    }

    fn literal_number(text: &str) -> Option<String> {
        let value = match text {
            "f64::NAN" => f64::NAN,
            "f64::INFINITY" => f64::INFINITY,
            "f64::NEG_INFINITY" => f64::NEG_INFINITY,
            other => other.replace('_', "").parse().ok()?,
        };
        Some(render(&crate::parameters::value::number(value)))
    }

    fn literal_vector(text: &str) -> Option<String> {
        let inner = text.strip_prefix("&[")?.strip_suffix(']')?;
        let values = inner
            .split(',')
            .map(|item| literal_number(item.trim()))
            .collect::<Option<Vec<_>>>()?;
        Some(format!("[{}]", values.join(" ")))
    }
}
