/// A strict bounded parser for a limits profile.
///
/// Parses a text-based configuration format into a [`Limits`] struct,
/// enforcing strict syntax, uniqueness, and range constraints.
///
/// # Protocol
/// - Input length bounded to 4096 bytes before any parsing.
/// - Lines numbered from 1; trailing newline is harmless.
/// - Empty lines and `#`-prefixed lines are skipped.
/// - Each data line must be `key=value` with strict key/value rules.
/// - First offending line wins; missing keys are checked after all lines.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    if input.len() > 4096 {
        return Err(LimitsError::TooLarge);
    }

    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::with_capacity(3);
    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u32> = None;
    let mut timeout_ms: Option<u32> = None;

    for (idx, line) in input.split('\n').enumerate() {
        let line_num = idx + 1;

        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if line.contains('\r')
            || line.contains(' ')
            || line.contains('\t')
            || !line.contains('=')
        {
            return Err(LimitsError::Syntax { line: line_num });
        }

        let (key, value) = match line.split_once('=') {
            Some(pair) => pair,
            None => return Err(LimitsError::Syntax { line: line_num }),
        };

        if key.is_empty() || !key.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
            return Err(LimitsError::Syntax { line: line_num });
        }

        if !matches!(key, "max_body_bytes" | "max_items" | "timeout_ms") {
            return Err(LimitsError::UnknownKey { line: line_num });
        }

        if !seen.insert(key) {
            return Err(LimitsError::Duplicate { line: line_num });
        }

        if !is_canonical_decimal(value) {
            return Err(LimitsError::Syntax { line: line_num });
        }

        let num = match value.parse::<u64>() {
            Ok(n) => n,
            Err(_) => return Err(LimitsError::OutOfRange { line: line_num }),
        };

        match key {
            "max_body_bytes" => {
                if !(1..=1073741824).contains(&num) {
                    return Err(LimitsError::OutOfRange { line: line_num });
                }
                max_body_bytes = Some(num);
            }
            "max_items" => {
                if !(1..=100000).contains(&num) {
                    return Err(LimitsError::OutOfRange { line: line_num });
                }
                max_items = Some(num as u32);
            }
            "timeout_ms" => {
                if !(1..=600000).contains(&num) {
                    return Err(LimitsError::OutOfRange { line: line_num });
                }
                timeout_ms = Some(num as u32);
            }
            _ => unreachable!(),
        }
    }

    if let Some(v) = max_body_bytes {
        if let Some(v2) = max_items {
            if let Some(v3) = timeout_ms {
                return Ok(Limits {
                    max_body_bytes: v,
                    max_items: v2,
                    timeout_ms: v3,
                });
            }
            return Err(LimitsError::Missing("timeout_ms"));
        }
        return Err(LimitsError::Missing("max_items"));
    }
    Err(LimitsError::Missing("max_body_bytes"))
}

/// Check that `s` is a canonical decimal: non-empty, ASCII digits only,
/// no leading zero unless the value is exactly "0".
fn is_canonical_decimal(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if s.len() > 1 && s.starts_with('0') {
        return false;
    }
    s.chars().all(|c| c.is_ascii_digit())
}

/// Parsed limits configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Maximum request body size in bytes.
    pub max_body_bytes: u64,
    /// Maximum number of items.
    pub max_items: u32,
    /// Timeout in milliseconds.
    pub timeout_ms: u32,
}

/// Errors returned by [`parse_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// Input exceeds the 4096-byte length bound.
    TooLarge,
    /// Syntax violation (bad characters, missing `=`, bad key/value format).
    Syntax {
        /// 1-based line number where the error was detected.
        line: usize,
    },
    /// Key is not one of the recognized limit names.
    UnknownKey {
        /// 1-based line number of the unknown key.
        line: usize,
    },
    /// Key appeared more than once.
    Duplicate {
        /// 1-based line number of the duplicate occurrence.
        line: usize,
    },
    /// A required key is absent after parsing all lines.
    Missing(&'static str),
    /// Numeric value is outside the allowed range or overflows.
    OutOfRange {
        /// 1-based line number of the out-of-range value.
        line: usize,
    },
}
