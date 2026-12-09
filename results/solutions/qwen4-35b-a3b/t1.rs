//! Strict, bounded parser for the limits profile.
//!
//! The grammar is deliberately small: `key=value` lines, optional `#`
//! comments and blank lines, canonical decimal values, and per-key inclusive
//! ranges. Validation is total and never panics on untrusted input.

/// A fully parsed and validated limits profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Maximum request body size, in bytes.
    pub max_body_bytes: u64,
    /// Maximum number of items.
    pub max_items: u32,
    /// Request timeout, in milliseconds.
    pub timeout_ms: u32,
}

/// Errors produced by [`parse_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// The input exceeded the 4096-byte ceiling.
    TooLarge,
    /// A line violated the structural grammar or the value grammar.
    Syntax { line: usize },
    /// A line used a key outside the known set.
    UnknownKey { line: usize },
    /// A key was supplied more than once.
    Duplicate { line: usize },
    /// A required key was never supplied.
    Missing(&'static str),
    /// A value was well-formed but outside its inclusive range.
    OutOfRange { line: usize },
}

/// Parse `input` into a [`Limits`] profile.
///
/// The first offending line determines the error. Required keys missing after
/// all lines are reported via [`LimitsError::Missing`] in the order
/// `max_body_bytes`, `max_items`, `timeout_ms`.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    // Rule 1: hard size ceiling, before any other check.
    if input.len() > 4096 {
        return Err(LimitsError::TooLarge);
    }

    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u32> = None;
    let mut timeout_ms: Option<u32> = None;

    for (index, text) in input.split('\n').enumerate() {
        let line_no = index + 1;

        // Rule 2: blank lines and lines whose first character is '#' are ignored.
        if text.is_empty() || text.starts_with('#') {
            continue;
        }

        // Rule 3: structural syntax — no CR/space/tab, must contain '=',
        // non-empty key composed only of [a-z_].
        if text.contains('\r') || text.contains(' ') || text.contains('\t') {
            return Err(LimitsError::Syntax { line: line_no });
        }
        let (key, value) = match text.split_once('=') {
            Some(pair) => pair,
            None => return Err(LimitsError::Syntax { line: line_no }),
        };
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
            return Err(LimitsError::Syntax { line: line_no });
        }

        // Rules 4-6: key membership and duplicate detection (key checks)
        // before value syntax and range (value checks) on the same line.
        match key {
            "max_body_bytes" => {
                if max_body_bytes.is_some() {
                    return Err(LimitsError::Duplicate { line: line_no });
                }
                let number = parse_bounded(value, 1_073_741_824, line_no)?;
                max_body_bytes = Some(number);
            }
            "max_items" => {
                if max_items.is_some() {
                    return Err(LimitsError::Duplicate { line: line_no });
                }
                let number = parse_bounded(value, 100_000, line_no)?;
                // Within 1..=100_000, so narrowing to u32 is lossless.
                max_items = Some(number as u32);
            }
            "timeout_ms" => {
                if timeout_ms.is_some() {
                    return Err(LimitsError::Duplicate { line: line_no });
                }
                let number = parse_bounded(value, 600_000, line_no)?;
                // Within 1..=600_000, so narrowing to u32 is lossless.
                timeout_ms = Some(number as u32);
            }
            _ => return Err(LimitsError::UnknownKey { line: line_no }),
        }
    }

    // Rule 7: required keys, checked in the documented order. This tuple match
    // is exhaustive and panic-free.
    match (max_body_bytes, max_items, timeout_ms) {
        (Some(max_body_bytes), Some(max_items), Some(timeout_ms)) => Ok(Limits {
            max_body_bytes,
            max_items,
            timeout_ms,
        }),
        (None, _, _) => Err(LimitsError::Missing("max_body_bytes")),
        (_, None, _) => Err(LimitsError::Missing("max_items")),
        (_, _, None) => Err(LimitsError::Missing("timeout_ms")),
    }
}

/// Validate `value` as a canonical decimal within `1..=max`.
///
/// Canonical decimal means non-empty ASCII digits, no sign, and no leading
/// zero unless the value is exactly `"0"`. Overflow of `u64` is reported as
/// [`LimitsError::OutOfRange`], never as a panic.
fn parse_bounded(value: &str, max: u64, line: usize) -> Result<u64, LimitsError> {
    let all_digits = !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit());
    if !all_digits || (value.len() > 1 && value.starts_with('0')) {
        return Err(LimitsError::Syntax { line });
    }

    let number: u64 = value
        .parse()
        .map_err(|_| LimitsError::OutOfRange { line })?;
    if !(1..=max).contains(&number) {
        return Err(LimitsError::OutOfRange { line });
    }

    Ok(number)
}
