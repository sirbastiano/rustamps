//! The `params.ini` format: `name = value` lines, `#` or `;` comments, and
//! `[section]` headers that only group the file for reading.

use super::registry::{Spec, PARAMETERS, SECTIONS};

pub const FILE_NAME: &str = "params.ini";

#[derive(Debug)]
pub struct Entry {
    pub line: usize,
    pub name: String,
    pub value: String,
}

pub fn parse(text: &str) -> Result<Vec<Entry>, String> {
    let mut entries: Vec<Entry> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let content = strip_comment(raw).trim();
        if content.is_empty() || (content.starts_with('[') && content.ends_with(']')) {
            continue;
        }
        let Some((name, value)) = content.split_once('=') else {
            return Err(format!(
                "line {line}: expected `name = value`, got `{content}`"
            ));
        };
        let name = name.trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        {
            return Err(format!("line {line}: `{name}` is not a parameter name"));
        }
        if let Some(previous) = entries.iter().find(|entry| entry.name == name) {
            return Err(format!(
                "line {line}: `{name}` is already set on line {}",
                previous.line
            ));
        }
        entries.push(Entry {
            line,
            name: name.to_owned(),
            value: value.trim().to_owned(),
        });
    }
    Ok(entries)
}

/// Removes a trailing comment, leaving `#` and `;` inside quotes alone.
fn strip_comment(line: &str) -> &str {
    let mut quote = None;
    for (index, ch) in line.char_indices() {
        match (quote, ch) {
            (None, '\'' | '"') => quote = Some(ch),
            (Some(open), _) if open == ch => quote = None,
            (None, '#' | ';') => return &line[..index],
            _ => {}
        }
    }
    line
}

/// Renders a complete `params.ini`, taking each parameter's value from
/// `value_of`.
pub fn render(value_of: impl Fn(&Spec) -> String) -> String {
    let mut out = String::from(
        "# rustamps processing parameters, with the names StaMPS uses in parms.mat.\n\
         #\n\
         # Change a value and run `rustamps run`: the file is written into parms.mat\n\
         # before the stages start. `rustamps params apply` does the same on its own.\n\
         # While this file exists it takes precedence over parms.mat.\n\
         #\n\
         # Flags take y or n. Lists are written [a b]; [] is empty. inf, -inf and nan\n\
         # are allowed. Indices are one-based, as in MATLAB. Sections only group the\n\
         # file; each name appears once.\n",
    );
    for (section, title) in SECTIONS {
        let specs = PARAMETERS
            .iter()
            .filter(|spec| spec.section == *section)
            .collect::<Vec<_>>();
        if specs.is_empty() {
            continue;
        }
        out.push_str(&format!("\n[{section}]\n# {title}.\n"));
        for spec in specs {
            out.push_str(&format!("\n# {}\n", spec.help));
            let stages = spec
                .stages
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let plural = if spec.stages.len() == 1 { "" } else { "s" };
            out.push_str(&format!(
                "# Default: {}. Stage{plural} {stages}.\n",
                spec.default
            ));
            let value = value_of(spec);
            if spec.derived {
                out.push_str("# Set by `rustamps prep snap`; uncomment only to override.\n");
                out.push_str(&format!("# {} = {value}\n", spec.name));
            } else {
                out.push_str(&format!("{} = {value}\n", spec.name));
            }
        }
    }
    out
}

/// Replaces the value of `name` in an existing file, keeping its comments.
/// A parameter the file does not set yet is appended at the end.
pub fn update(text: &str, name: &str, value: &str) -> String {
    let mut found = false;
    let mut lines = text
        .lines()
        .map(|line| {
            let content = strip_comment(line);
            match content.split_once('=') {
                Some((key, _)) if key.trim() == name && !found => {
                    found = true;
                    let indent = &line[..line.len() - line.trim_start().len()];
                    let comment = &line[content.len()..];
                    let spacing = if comment.is_empty() { "" } else { " " };
                    format!("{indent}{name} = {value}{spacing}{}", comment.trim_start())
                }
                _ => line.to_owned(),
            }
        })
        .collect::<Vec<_>>();
    if !found {
        lines.push(format!("{name} = {value}"));
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names_values_and_comments() {
        let entries = parse(
            "# header\n[stage6]\nscla_deramp = y   # remove ramp\n; other\nunwrap_method = '3D_FULL'\n",
        )
        .unwrap();
        let pairs = entries
            .iter()
            .map(|entry| (entry.line, entry.name.as_str(), entry.value.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            pairs,
            [(3, "scla_deramp", "y"), (5, "unwrap_method", "'3D_FULL'")]
        );
    }

    #[test]
    fn rejects_duplicates_and_garbage() {
        assert!(parse("a = 1\na = 2\n").unwrap_err().contains("line 2"));
        assert!(parse("just text\n").unwrap_err().contains("line 1"));
    }

    #[test]
    fn update_keeps_comments_and_appends_missing() {
        let text = "# c\nscla_deramp = n  # note\n# scla_method = L2\n";
        let updated = update(text, "scla_deramp", "y");
        assert_eq!(updated, "# c\nscla_deramp = y # note\n# scla_method = L2\n");
        let appended = update(text, "scla_method", "L2");
        assert!(appended.ends_with("# scla_method = L2\nscla_method = L2\n"));
    }
}
