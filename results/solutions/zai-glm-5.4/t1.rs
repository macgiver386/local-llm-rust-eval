//! Strict bounded parser for the operational-limits profile.
//!
//! The profile is untrusted text of at most 4096 bytes consisting of
//! `key=value` lines. Blank lines and lines whose first character is `#` are
//! ignored. Keys are limited to `max_body_bytes`, `max_items` and `timeout_ms`,
//! each exactly once; values are canonical decimal with inclusive per-key
//! ceilings. The first offending line wins, key checks precede value checks
//! on the same line, and missing keys are reported after all lines in the
//! order `max_body_bytes`, `max_items`, `timeout_ms`. Parsing is pure: no
//! allocation, no I/O, and no panic path for any input.

#![forbid(unsafe_code)]

/// Maximum accepted byte length of a whole profile, checked before any line.
const MAX_PROFILE_BYTES: usize = 4096;

/// Inclusive ceiling for `max_body_bytes` (1 GiB).
const MAX_BODY_BYTES_CEILING: u32 = 1_073_741_824;

/// Inclusive ceiling for `max_items`.
const MAX_ITEMS_CEILING: u32 = 100_000;

/// Inclusive ceiling for `timeout_ms`.
const TIMEOUT_MS_CEILING: u32 = 600_000;

/// Operational limits decoded from a canonical limits profile.
///
/// Every field is inclusive-bounded and strictly positive, so an out-of-range
/// or zero limit is unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Maximum accepted body size in bytes, `1..=1_073_741_824`.
    pub max_body_bytes: u64,
    /// Maximum accepted item count, `1..=100_000`.
    pub max_items: u32,
    /// Whole-operation deadline in milliseconds, `1..=600_000`.
    pub timeout_ms: u32,
}

/// Failure to parse a limits profile.
///
/// Line-carrying variants report the 1-based physical line, counting blank
/// and comment lines. Exactly one failure is reported: the first offending
/// line, or the first missing key after every line was accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// The input exceeded 4096 bytes before any line was examined.
    TooLarge,
    /// A line is not exactly `key=value`: it contains `\r`, a space or a
    /// tab, lacks `=`, has an empty key or a key outside `[a-z_]`, or its
    /// value is not canonical decimal.
    Syntax { line: usize },
    /// The key is not one of `max_body_bytes`, `max_items`, `timeout_ms`.
    UnknownKey { line: usize },
    /// A known key occurred again; `line` is the repeated occurrence.
    Duplicate { line: usize },
    /// A required key never occurred, named by key; checked after all lines
    /// in the order `max_body_bytes`, `max_items`, `timeout_ms`.
    Missing(&'static str),
    /// A canonical value is zero, above its inclusive ceiling, or overflows
    /// any integer type.
    OutOfRange { line: usize },
}

/// Parses a limits profile from untrusted text.
///
/// The input must be at most 4096 bytes and must define `max_body_bytes`
/// (`1..=1_073_741_824`), `max_items` (`1..=100_000`) and `timeout_ms`
/// (`1..=600_000`) exactly once, in any order. Blank lines and `#` comments
/// are ignored; every other line must be exactly `key=value` with no
/// whitespace anywhere in the line.
///
/// # Errors
///
/// Returns the first failure: [`LimitsError::TooLarge`] before any parsing;
/// then, per line, [`LimitsError::Syntax`], [`LimitsError::UnknownKey`],
/// [`LimitsError::Duplicate`] or [`LimitsError::OutOfRange`], with key checks
/// before value checks on the same line; and finally [`LimitsError::Missing`]
/// for the first absent key. No input can reach a panic path.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    if input.len() > MAX_PROFILE_BYTES {
        return Err(LimitsError::TooLarge);
    }

    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u32> = None;
    let mut timeout_ms: Option<u32> = None;

    for (index, line) in input.split('\n').enumerate() {
        let line_number = index + 1;

        // Blank lines (including the empty piece after a trailing newline)
        // and whole-line comments carry no data but keep their line number.
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Shape checks: no `\r`, space or tab anywhere, then exactly one `=`
        // separating a non-empty `[a-z_]` key from the value.
        if line.contains(['\r', ' ', '\t']) {
            return Err(LimitsError::Syntax { line: line_number });
        }
        let (key, value) = line
            .split_once('=')
            .ok_or(LimitsError::Syntax { line: line_number })?;
        if key.is_empty() || !key.bytes().all(|byte| byte.is_ascii_lowercase() || byte == b'_') {
            return Err(LimitsError::Syntax { line: line_number });
        }

        // Key checks (membership, then duplicate) precede the value check on
        // the same line, per the error-precedence contract.
        match key {
            "max_body_bytes" => {
                if max_body_bytes.is_some() {
                    return Err(LimitsError::Duplicate { line: line_number });
                }
                max_body_bytes = Some(u64::from(bounded_value(
                    value,
                    line_number,
                    MAX_BODY_BYTES_CEILING,
                )?));
            }
            "max_items" => {
                if max_items.is_some() {
                    return Err(LimitsError::Duplicate { line: line_number });
                }
                max_items = Some(bounded_value(value, line_number, MAX_ITEMS_CEILING)?);
            }
            "timeout_ms" => {
                if timeout_ms.is_some() {
                    return Err(LimitsError::Duplicate { line: line_number });
                }
                timeout_ms = Some(bounded_value(value, line_number, TIMEOUT_MS_CEILING)?);
            }
            _ => return Err(LimitsError::UnknownKey { line: line_number }),
        }
    }

    // Missing keys are reported only after every line was accepted, in the
    // fixed order max_body_bytes, max_items, timeout_ms. The error values are
    // plain constants/struct literals, so eager `ok_or` is the correct form.
    let max_body_bytes = max_body_bytes.ok_or(LimitsError::Missing("max_body_bytes"))?;
    let max_items = max_items.ok_or(LimitsError::Missing("max_items"))?;
    let timeout_ms = timeout_ms.ok_or(LimitsError::Missing("timeout_ms"))?;

    Ok(Limits {
        max_body_bytes,
        max_items,
        timeout_ms,
    })
}

/// Validates one value as canonical decimal and bounds it to `1..=ceiling`.
///
/// Fails with [`LimitsError::Syntax`] when the value is empty, contains a
/// non-ASCII-digit byte, or has a leading zero (except the exact value `0`).
/// Fails with [`LimitsError::OutOfRange`] when the value is zero, above the
/// ceiling, or a digit string that overflows `u64`. The ceiling is `u32`, so
/// every accepted value narrows to `u32` losslessly; the narrowing stays a
/// total conversion instead of an assertion, keeping untrusted input off
/// panic paths.
fn bounded_value(value: &str, line: usize, ceiling: u32) -> Result<u32, LimitsError> {
    let canonical = !value.is_empty()
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && (value.len() == 1 || !value.starts_with('0'));
    if !canonical {
        return Err(LimitsError::Syntax { line });
    }

    // Only ASCII digits remain, so parsing can fail only by u64 overflow;
    // overflow is a range failure, never a panic.
    let parsed = match value.parse::<u64>() {
        Ok(parsed) => parsed,
        Err(_) => return Err(LimitsError::OutOfRange { line }),
    };
    if !(1..=u64::from(ceiling)).contains(&parsed) {
        return Err(LimitsError::OutOfRange { line });
    }
    match u32::try_from(parsed) {
        Ok(narrowed) => Ok(narrowed),
        Err(_) => Err(LimitsError::OutOfRange { line }),
    }
}
