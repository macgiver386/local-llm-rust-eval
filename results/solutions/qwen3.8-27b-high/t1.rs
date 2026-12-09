//! Strict bounded parser for limits profiles.
//!
//! A profile is at most 4096 bytes of newline-separated `key=value`
//! lines. Blank lines and lines starting with `#` are ignored. The only
//! accepted keys are `max_body_bytes`, `max_items` and `timeout_ms`;
//! values are canonical decimal integers within fixed inclusive ranges.

/// A fully validated limits profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Maximum body size in bytes, inclusive range 1..=1_073_741_824.
    pub max_body_bytes: u64,
    /// Maximum item count, inclusive range 1..=100_000.
    pub max_items: u32,
    /// Maximum timeout in milliseconds, inclusive range 1..=600_000.
    pub timeout_ms: u32,
}

/// Failure modes of [`parse_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// The input exceeds 4096 bytes.
    TooLarge,
    /// A line is not exactly `key=value`, or its value is not canonical
    /// decimal.
    Syntax { line: usize },
    /// The line's key is not one of the accepted keys.
    UnknownKey { line: usize },
    /// The key already appeared; `line` is the line of the repeat.
    Duplicate { line: usize },
    /// A required key is absent. Checked in the order
    /// `max_body_bytes`, `max_items`, `timeout_ms`.
    Missing(&'static str),
    /// The value is outside its inclusive range, including digit values
    /// that overflow an integer type.
    OutOfRange { line: usize },
}

/// Maximum accepted profile size, in bytes.
const MAX_INPUT_BYTES: usize = 4096;

/// Parse `input` as a limits profile.
///
/// Each line is checked in the order: structure, key identity, value
/// form, numeric range. The first violating line wins; after all lines
/// are accepted, missing keys are reported in the order
/// `max_body_bytes`, `max_items`, `timeout_ms`.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(LimitsError::TooLarge);
    }

    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u32> = None;
    let mut timeout_ms: Option<u32> = None;

    for (index, raw) in input.split('\n').enumerate() {
        let line = index + 1;

        // Blank lines and '#' comments are ignored. The empty fragment
        // left by a final newline falls into the blank-line case, so a
        // trailing newline is allowed.
        if raw.is_empty() || raw.starts_with('#') {
            continue;
        }

        if raw.bytes().any(|b| b == b'\r' || b == b' ' || b == b'\t') {
            return Err(LimitsError::Syntax { line });
        }

        // The first '=' separates key from value; any later '=' remains
        // part of the value and fails the value checks.
        let (key, value) = match raw.split_once('=') {
            Some(pair) => pair,
            None => return Err(LimitsError::Syntax { line }),
        };

        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
            return Err(LimitsError::Syntax { line });
        }

        // Key checks run before value checks on the same line.
        match key {
            "max_body_bytes" => {
                if max_body_bytes.is_some() {
                    return Err(LimitsError::Duplicate { line });
                }
                max_body_bytes = Some(canonical_decimal(value, line, 1, 1_073_741_824)?);
            }
            "max_items" => {
                if max_items.is_some() {
                    return Err(LimitsError::Duplicate { line });
                }
                // canonical_decimal bounded the value to 100_000, which
                // fits in u32, so the cast cannot truncate.
                let v = canonical_decimal(value, line, 1, 100_000)?;
                max_items = Some(v as u32);
            }
            "timeout_ms" => {
                if timeout_ms.is_some() {
                    return Err(LimitsError::Duplicate { line });
                }
                // canonical_decimal bounded the value to 600_000, which
                // fits in u32, so the cast cannot truncate.
                let v = canonical_decimal(value, line, 1, 600_000)?;
                timeout_ms = Some(v as u32);
            }
            _ => return Err(LimitsError::UnknownKey { line }),
        }
    }

    Ok(Limits {
        max_body_bytes: max_body_bytes.ok_or(LimitsError::Missing("max_body_bytes"))?,
        max_items: max_items.ok_or(LimitsError::Missing("max_items"))?,
        timeout_ms: timeout_ms.ok_or(LimitsError::Missing("timeout_ms"))?,
    })
}

/// Validate that `value` is a canonical decimal integer in `[lo, hi]`.
///
/// Canonical form: non-empty ASCII digits, no sign, and no leading zero
/// unless the value is exactly `"0"`. Malformed values give
/// [`LimitsError::Syntax`]; digit values that overflow `u64` or leave
/// `[lo, hi]` give [`LimitsError::OutOfRange`].
fn canonical_decimal(value: &str, line: usize, lo: u64, hi: u64) -> Result<u64, LimitsError> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(LimitsError::Syntax { line });
    }
    if value.len() > 1 && value.starts_with('0') {
        return Err(LimitsError::Syntax { line });
    }
    let n = value.parse::<u64>().map_err(|_| LimitsError::OutOfRange { line })?;
    if n < lo || n > hi {
        return Err(LimitsError::OutOfRange { line });
    }
    Ok(n)
}
