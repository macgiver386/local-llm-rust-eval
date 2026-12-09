//! Strict bounded parser for a small limits profile.
//!
//! [`parse_limits`] accepts a `\n`-separated `key=value` profile describing
//! three operational limits and returns [`Limits`] or a precise
//! [`LimitsError`]. Parsing is total over `&str`: every input is length-bounded
//! and byte-checked, so untrusted input can never reach a panic path.

/// Operational limits parsed from a profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    pub max_body_bytes: u64,
    pub max_items: u32,
    pub timeout_ms: u32,
}

/// Failure modes reported by [`parse_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// Raw input exceeded the hard byte ceiling (rule 1).
    TooLarge,
    /// A line was not a well-formed `key=value` entry (rules 3 and 5).
    Syntax { line: usize },
    /// The key was not one of the three recognized keys (rule 4).
    UnknownKey { line: usize },
    /// The key appeared more than once; `line` is the repeat (rule 4).
    Duplicate { line: usize },
    /// A required key never appeared; name follows the fixed check order (rule 7).
    Missing(&'static str),
    /// The value was a valid decimal but outside the inclusive range, or
    /// overflowed every integer type (rule 6).
    OutOfRange { line: usize },
}

/// Hard ceiling on raw profile size in bytes, checked before any other work.
const MAX_INPUT_BYTES: usize = 4096;

/// Parse a limits profile from `input`.
///
/// The profile is a sequence of `\n`-separated lines numbered from one. Blank
/// lines and lines whose first character is `#` are ignored; every other line
/// must be a canonical `key=value` entry for one of the three known keys, and
/// all three keys must appear exactly once. The first offending line is
/// reported; on a single line, key validation precedes value validation.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    // Rule 1: reject oversized input before any other work.
    if input.len() > MAX_INPUT_BYTES {
        return Err(LimitsError::TooLarge);
    }

    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u64> = None;
    let mut timeout_ms: Option<u64> = None;

    // Rule 2: split on '\n', number lines from 1, ignore blank/comment lines.
    for (idx, line) in input.split('\n').enumerate() {
        let line_no = idx + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Rule 3: structural syntax of the whole line and the identity of its key.
        if line.contains('\r') || line.contains(' ') || line.contains('\t') {
            return Err(LimitsError::Syntax { line: line_no });
        }
        let eq = match line.find('=') {
            Some(i) => i,
            None => return Err(LimitsError::Syntax { line: line_no }),
        };
        let key = &line[..eq];
        let value = &line[eq + 1..];
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
            return Err(LimitsError::Syntax { line: line_no });
        }

        // Rules 4-6: key identity, then value syntax, then inclusive range.
        match key {
            "max_body_bytes" => {
                if max_body_bytes.is_some() {
                    return Err(LimitsError::Duplicate { line: line_no });
                }
                let n = parse_value(value, 1, 1_073_741_824, line_no)?;
                max_body_bytes = Some(n);
            }
            "max_items" => {
                if max_items.is_some() {
                    return Err(LimitsError::Duplicate { line: line_no });
                }
                let n = parse_value(value, 1, 100_000, line_no)?;
                max_items = Some(n);
            }
            "timeout_ms" => {
                if timeout_ms.is_some() {
                    return Err(LimitsError::Duplicate { line: line_no });
                }
                let n = parse_value(value, 1, 600_000, line_no)?;
                timeout_ms = Some(n);
            }
            _ => return Err(LimitsError::UnknownKey { line: line_no }),
        }
    }

    // Rule 7: report the first missing key in the fixed order.
    let max_body_bytes = match max_body_bytes {
        Some(n) => n,
        None => return Err(LimitsError::Missing("max_body_bytes")),
    };
    let max_items = match max_items {
        Some(n) => n,
        None => return Err(LimitsError::Missing("max_items")),
    };
    let timeout_ms = match timeout_ms {
        Some(n) => n,
        None => return Err(LimitsError::Missing("timeout_ms")),
    };

    Ok(Limits {
        max_body_bytes,
        max_items: max_items as u32,
        timeout_ms: timeout_ms as u32,
    })
}

/// Classify one value field and apply its inclusive range.
///
/// Returns the parsed number on success, [`LimitsError::Syntax`] when the text
/// is not a canonical decimal, or [`LimitsError::OutOfRange`] when it is a
/// canonical decimal but overflows `u64` or falls outside `min..=max`.
fn parse_value(value: &str, min: u64, max: u64, line: usize) -> Result<u64, LimitsError> {
    match parse_canonical_decimal(value) {
        DecParse::Invalid => Err(LimitsError::Syntax { line }),
        DecParse::Overflow => Err(LimitsError::OutOfRange { line }),
        DecParse::Value(n) => {
            if n < min || n > max {
                Err(LimitsError::OutOfRange { line })
            } else {
                Ok(n)
            }
        }
    }
}

/// Classification of a value field as a canonical decimal.
enum DecParse {
    /// Not a canonical decimal: empty, non-digit, signed, or leading zero.
    Invalid,
    /// A canonical decimal too large to fit in `u64`.
    Overflow,
    /// A canonical decimal that fits in `u64`.
    Value(u64),
}

/// Validate a canonical decimal and, when it fits, return its `u64` value.
///
/// Canonical means non-empty, only ASCII digits, no sign, and no leading zero
/// unless the value is exactly `"0"`. Overflow is reported separately from
/// malformed text so the caller can distinguish [`LimitsError::OutOfRange`]
/// from [`LimitsError::Syntax`].
fn parse_canonical_decimal(s: &str) -> DecParse {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return DecParse::Invalid;
    }
    if s.len() > 1 && s.as_bytes()[0] == b'0' {
        return DecParse::Invalid;
    }
    let mut value: u64 = 0;
    for b in s.bytes() {
        let digit = (b - b'0') as u64;
        value = match value.checked_mul(10).and_then(|v| v.checked_add(digit)) {
            Some(v) => v,
            None => return DecParse::Overflow,
        };
    }
    DecParse::Value(value)
}
