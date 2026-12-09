//! Strict bounded parser for a limits profile.
//!
//! The parser accepts at most 4096 bytes of input, returning the first
//! offending line error, or [`LimitsError::Missing`] for any required key
//! absent after all lines have been processed.

/// Immutable validated limits profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Maximum accepted request body in bytes (inclusive range 1..=1073741824).
    pub max_body_bytes: u64,
    /// Maximum accepted item count (inclusive range 1..=100000).
    pub max_items: u32,
    /// Maximum accepted timeout in milliseconds (inclusive range 1..=600000).
    pub timeout_ms: u32,
}

/// Failure reasons returned by [`parse_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// Input exceeds the 4096-byte bound.
    TooLarge,
    /// Line is not exactly `key=value` with a canonical-decimal value.
    Syntax { line: usize },
    /// Well-formed key that is not one of the supported keys.
    UnknownKey { line: usize },
    /// Key that appeared on an earlier line.
    Duplicate { line: usize },
    /// Required key absent after all lines pass.
    Missing(&'static str),
    /// Value outside the inclusive range for the key, or overflowing u64.
    OutOfRange { line: usize },
}

/// Parse a limits profile document.
///
/// Applies, in order: the 4096-byte bound, blank/comment line removal, line
/// syntax, key validation (unknown, then duplicate), canonical decimal value
/// form, inclusive numeric range, then required-key presence in the order
/// max_body_bytes, max_items, timeout_ms. The first offending line wins, and
/// key checks run before value checks on the same line.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    if input.len() > 4096 {
        return Err(LimitsError::TooLarge);
    }

    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u64> = None;
    let mut timeout_ms: Option<u64> = None;

    for (idx, raw) in input.split('\n').enumerate() {
        let line = idx + 1;
        if raw.is_empty() || raw.starts_with('#') {
            continue;
        }
        if raw.bytes().any(|b| b == b'\r' || b == b' ' || b == b'\t') {
            return Err(LimitsError::Syntax { line });
        }
        let (key, value) = match raw.split_once('=') {
            Some((key, value)) => (key, value),
            None => return Err(LimitsError::Syntax { line }),
        };
        if key.is_empty()
            || !key.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
        {
            return Err(LimitsError::Syntax { line });
        }
        let (slot, upper) = match key {
            "max_body_bytes" => (&mut max_body_bytes, 1_073_741_824u64),
            "max_items" => (&mut max_items, 100_000u64),
            "timeout_ms" => (&mut timeout_ms, 600_000u64),
            _ => return Err(LimitsError::UnknownKey { line }),
        };
        if slot.is_some() {
            return Err(LimitsError::Duplicate { line });
        }
        let parsed = parse_value(value, line, upper)?;
        *slot = Some(parsed);
    }

    let max_body_bytes = max_body_bytes.ok_or(LimitsError::Missing("max_body_bytes"))?;
    let max_items = max_items.ok_or(LimitsError::Missing("max_items"))?;
    let timeout_ms = timeout_ms.ok_or(LimitsError::Missing("timeout_ms"))?;

    Ok(Limits {
        max_body_bytes,
        max_items: max_items as u32,
        timeout_ms: timeout_ms as u32,
    })
}

fn is_canonical_decimal(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|b| b.is_ascii_digit())
        && (value.len() <= 1 || !value.starts_with('0'))
}

fn parse_value(value: &str, line: usize, upper: u64) -> Result<u64, LimitsError> {
    if !is_canonical_decimal(value) {
        return Err(LimitsError::Syntax { line });
    }
    let parsed: u64 = value.parse().map_err(|_| LimitsError::OutOfRange { line })?;
    if !(1..=upper).contains(&parsed) {
        return Err(LimitsError::OutOfRange { line });
    }
    Ok(parsed)
}
