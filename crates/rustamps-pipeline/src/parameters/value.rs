//! Conversion between `params.ini` text and the MATLAB values in `parms.mat`.

use rustamps_io::{MatArray, MatValue};

use super::registry::Kind;

pub fn number(value: f64) -> MatValue {
    MatValue::F64(MatArray {
        shape: vec![1, 1],
        values: vec![value],
    })
}

pub fn row(values: Vec<f64>) -> MatValue {
    let shape = if values.is_empty() {
        vec![0, 0]
    } else {
        vec![1, values.len()]
    };
    MatValue::F64(MatArray { shape, values })
}

pub fn text(value: &str) -> MatValue {
    let values = value.encode_utf16().collect::<Vec<_>>();
    let shape = if values.is_empty() {
        vec![0, 0]
    } else {
        vec![1, values.len()]
    };
    MatValue::Char(MatArray { shape, values })
}

/// Parses `raw` as a value of `kind`. Quotes around text are optional.
pub fn parse(kind: Kind, raw: &str) -> Result<MatValue, String> {
    let raw = unquote(raw.trim());
    match kind {
        Kind::Flag => match raw.to_ascii_lowercase().as_str() {
            "y" | "yes" | "true" | "1" => Ok(text("y")),
            "n" | "no" | "false" | "0" => Ok(text("n")),
            _ => Err(format!("expected y or n, got `{raw}`")),
        },
        Kind::Text => {
            if raw.is_empty() {
                Err("expected text, got nothing".to_owned())
            } else {
                Ok(text(raw))
            }
        }
        Kind::Number => {
            let values = numbers(raw)?;
            match values.as_slice() {
                [value] => Ok(number(*value)),
                _ => Err(format!("expected one number, got `{raw}`")),
            }
        }
        Kind::Vector => Ok(row(numbers(raw)?)),
        Kind::Indices => indices(raw),
        Kind::IndicesOrAll => {
            if raw.eq_ignore_ascii_case("all") {
                Ok(text("all"))
            } else {
                indices(raw)
            }
        }
    }
}

/// Infers a type for a parameter rustamps does not know.
pub fn parse_unknown(raw: &str) -> MatValue {
    let trimmed = raw.trim();
    let quoted = unquote(trimmed) != trimmed;
    match numbers(trimmed) {
        Ok(values) if !quoted && (values.len() == 1 || trimmed.starts_with('[')) => {
            if values.len() == 1 && !trimmed.starts_with('[') {
                number(values[0])
            } else {
                row(values)
            }
        }
        _ => text(unquote(trimmed)),
    }
}

/// Writes a value in `params.ini` syntax.
pub fn render(value: &MatValue) -> String {
    match value {
        MatValue::Char(array) => String::from_utf16_lossy(&array.values)
            .trim_matches(char::from(0))
            .trim()
            .to_owned(),
        MatValue::U8(array) => String::from_utf8_lossy(&array.values).trim().to_owned(),
        other => match floats(other) {
            Some(values) if values.len() == 1 && !is_row(other) => format_number(values[0]),
            Some(values) => format!(
                "[{}]",
                values
                    .iter()
                    .map(|value| format_number(*value))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            None => "<unsupported value>".to_owned(),
        },
    }
}

fn is_row(value: &MatValue) -> bool {
    value
        .shape()
        .is_some_and(|shape| shape.iter().product::<usize>() != 1)
}

fn floats(value: &MatValue) -> Option<Vec<f64>> {
    Some(match value {
        MatValue::F64(array) => array.values.clone(),
        MatValue::F32(array) => array.values.iter().map(|&v| f64::from(v)).collect(),
        MatValue::I64(array) => array.values.iter().map(|&v| v as f64).collect(),
        MatValue::I32(array) => array.values.iter().map(|&v| f64::from(v)).collect(),
        MatValue::I16(array) => array.values.iter().map(|&v| f64::from(v)).collect(),
        MatValue::I8(array) => array.values.iter().map(|&v| f64::from(v)).collect(),
        MatValue::U64(array) => array.values.iter().map(|&v| v as f64).collect(),
        MatValue::U32(array) => array.values.iter().map(|&v| f64::from(v)).collect(),
        MatValue::U16(array) => array.values.iter().map(|&v| f64::from(v)).collect(),
        MatValue::Bool(array) => array
            .values
            .iter()
            .map(|&v| if v { 1.0 } else { 0.0 })
            .collect(),
        _ => return None,
    })
}

pub fn format_number(value: f64) -> String {
    if value.is_nan() {
        "nan".to_owned()
    } else if value == f64::INFINITY {
        "inf".to_owned()
    } else if value == f64::NEG_INFINITY {
        "-inf".to_owned()
    } else {
        format!("{value}")
    }
}

fn unquote(raw: &str) -> &str {
    for quote in ['\'', '"'] {
        if let Some(inner) = raw
            .strip_prefix(quote)
            .and_then(|value| value.strip_suffix(quote))
        {
            return inner;
        }
    }
    raw
}

fn numbers(raw: &str) -> Result<Vec<f64>, String> {
    let inner = raw
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(raw);
    inner
        .split(|ch: char| ch.is_whitespace() || ch == ',' || ch == ';')
        .filter(|item| !item.is_empty())
        .map(|item| {
            let lower = item.to_ascii_lowercase();
            match lower.as_str() {
                "inf" | "+inf" => Ok(f64::INFINITY),
                "-inf" => Ok(f64::NEG_INFINITY),
                "nan" => Ok(f64::NAN),
                _ => lower
                    .parse::<f64>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| format!("`{item}` is not a number")),
            }
        })
        .collect()
}

fn indices(raw: &str) -> Result<MatValue, String> {
    let values = numbers(raw)?;
    if let Some(bad) = values
        .iter()
        .find(|value| !value.is_finite() || **value < 1.0 || value.fract() != 0.0)
    {
        return Err(format!(
            "indices must be positive whole numbers (one-based), got {}",
            format_number(*bad)
        ));
    }
    Ok(row(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_each_kind() {
        for (kind, input, output) in [
            (Kind::Flag, "'Y'", "y"),
            (Kind::Flag, "no", "n"),
            (Kind::Text, "\"3D_FULL\"", "3D_FULL"),
            (Kind::Number, "1e3", "1000"),
            (Kind::Number, "-Inf", "-inf"),
            (Kind::Vector, "[12.5, 13]", "[12.5 13]"),
            (Kind::Vector, "-inf inf", "[-inf inf]"),
            (Kind::Indices, "[]", "[]"),
            (Kind::Indices, "[2 5]", "[2 5]"),
            (Kind::Indices, "3", "3"),
            (Kind::IndicesOrAll, "ALL", "all"),
        ] {
            assert_eq!(render(&parse(kind, input).unwrap()), output, "{input}");
        }
    }

    #[test]
    fn rejects_malformed_values() {
        assert!(parse(Kind::Flag, "maybe").is_err());
        assert!(parse(Kind::Number, "[1 2]").is_err());
        assert!(parse(Kind::Number, "abc").is_err());
        assert!(parse(Kind::Indices, "[0 2]").is_err());
        assert!(parse(Kind::Indices, "1.5").is_err());
    }

    #[test]
    fn unknown_parameters_infer_a_type() {
        assert_eq!(render(&parse_unknown("4")), "4");
        assert_eq!(render(&parse_unknown("[1 2]")), "[1 2]");
        assert_eq!(render(&parse_unknown("'4'")), "4");
        assert!(matches!(parse_unknown("'4'"), MatValue::Char(_)));
        assert!(matches!(parse_unknown("hello"), MatValue::Char(_)));
    }
}
