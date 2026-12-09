//! Strict, bounded parser for the `key=value` limits profile format.
//!
//! The profile is untrusted text: every line is validated before it can
//! influence a parsed [`Limits`]. The parser is total — no indexing,
//! unwrapping, arithmetic or overflow on input-derived values — so no input
//! can reach a panic path.

/// Validated resource limits for one scope.
///
/// Values are produced only by [`parse_limits`], which enforces each field's
/// inclusive range, so every stored value is usable without further checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Largest accepted request body, in bytes.
    pub max_body_bytes: u64,
    /// Largest accepted number of items.
    pub max_items: u32,
    /// Operation deadline, in milliseconds.
    pub timeout_ms: u32,
}

/// Reason [`parse_limits`] rejected its input.
///
/// A reported `line` is the 1-based number of the first offending line, so
/// callers can point at a precise profile location without echoing the input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    /// The whole input exceeded the accepted byte budget.
    TooLarge,
    /// A significant line was not exactly `key=value`, or its value was not
    /// canonical decimal.
    Syntax { line: usize },
    /// A significant line used a key the profile does not define.
    UnknownKey { line: usize },
    /// A defined key was repeated; the line is the repeat.
    Duplicate { line: usize },
    /// A required key was never defined; the payload is the missing key name.
    Missing(&'static str),
    /// A syntactically valid value fell outside its inclusive range, or did
    /// not fit any supported integer type.
    OutOfRange { line: usize },
}

/// Byte budget for an entire profile, checked before any parsing.
const MAX_INPUT_BYTES: usize = 4096;

const KEY_MAX_BODY_BYTES: &str = "max_body_bytes";
const KEY_MAX_ITEMS: &str = "max_items";
const KEY_TIMEOUT_MS: &str = "timeout_ms";

/// Inclusive accepted range per profile key.
const MAX_BODY_BYTES_MIN: u64 = 1;
const MAX_BODY_BYTES_MAX: u64 = 1_073_741_824;
const MAX_ITEMS_MIN: u32 = 1;
const MAX_ITEMS_MAX: u32 = 100_000;
const TIMEOUT_MS_MIN: u32 = 1;
const TIMEOUT_MS_MAX: u32 = 600_000;

/// Parses a limits profile into [`Limits`].
///
/// The input is first bounded to 4096 bytes, then read as `'\n'`-separated
/// lines numbered from 1. A trailing final newline is allowed. Empty lines
/// and lines whose first character is `'#'` are ignored. Every remaining line
/// must be exactly `key=value` with a key of only `[a-z_]` and a canonical
/// decimal value (ASCII digits, no sign, no leading zero unless the value is
/// exactly `"0"`), and its key must be one of `max_body_bytes`, `max_items`
/// or `timeout_ms`, each at most once. The first offending line wins, with
/// key checks applied before value checks on the same line. If all lines are
/// accepted, a key that never appeared yields [`LimitsError::Missing`],
/// checked in the order `max_body_bytes`, `max_items`, `timeout_ms`.
///
/// # Errors
///
/// Returns [`LimitsError::TooLarge`] for an over-budget input and
/// [`LimitsError::Syntax`], [`LimitsError::UnknownKey`],
/// [`LimitsError::Duplicate`], [`LimitsError::OutOfRange`] or
/// [`LimitsError::Missing`] as described above. Never panics.
pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(LimitsError::TooLarge);
    }

    let mut max_body_bytes: Option<u64> = None;
    let mut max_items: Option<u32> = None;
    let mut timeout_ms: Option<u32> = None;

    for (index, raw_line) in input.split('\n').enumerate() {
        let line_number = index + 1;

        // Empty lines and comments carry no profile data.
        if raw_line.is_empty() || raw_line.starts_with('#') {
            continue;
        }

        // No whitespace of any accepted form is allowed inside a significant line.
        if raw_line.contains('\r') || raw_line.contains(' ') || raw_line.contains('\t') {
            return Err(LimitsError::Syntax { line: line_number });
        }

        // Split at the first '=' so a value may never reshape the key.
        let (key, value) = match raw_line.split_once('=') {
            Some(parts) => parts,
            None => return Err(LimitsError::Syntax { line: line_number }),
        };

        if key.is_empty() || !key.bytes().all(is_key_byte) {
            return Err(LimitsError::Syntax { line: line_number });
        }

        if key == KEY_MAX_BODY_BYTES {
            if max_body_bytes.is_some() {
                return Err(LimitsError::Duplicate { line: line_number });
            }
            max_body_bytes = Some(parse_bounded_value(
                value,
                line_number,
                MAX_BODY_BYTES_MIN,
                MAX_BODY_BYTES_MAX,
            )?);
        } else if key == KEY_MAX_ITEMS {
            if max_items.is_some() {
                return Err(LimitsError::Duplicate { line: line_number });
            }
            max_items = Some(parse_bounded_value(
                value,
                line_number,
                MAX_ITEMS_MIN,
                MAX_ITEMS_MAX,
            )?);
        } else if key == KEY_TIMEOUT_MS {
            if timeout_ms.is_some() {
                return Err(LimitsError::Duplicate { line: line_number });
            }
            timeout_ms = Some(parse_bounded_value(
                value,
                line_number,
                TIMEOUT_MS_MIN,
                TIMEOUT_MS_MAX,
            )?);
        } else {
            return Err(LimitsError::UnknownKey { line: line_number });
        }
    }

    let max_body_bytes =
        max_body_bytes.ok_or(LimitsError::Missing(KEY_MAX_BODY_BYTES))?;
    let max_items = max_items.ok_or(LimitsError::Missing(KEY_MAX_ITEMS))?;
    let timeout_ms = timeout_ms.ok_or(LimitsError::Missing(KEY_TIMEOUT_MS))?;

    Ok(Limits {
        max_body_bytes,
        max_items,
        timeout_ms,
    })
}

/// Returns true for the only bytes a profile key may contain.
fn is_key_byte(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte == b'_'
}

/// Decodes `raw` as a canonical decimal and enforces `[minimum, maximum]`.
///
/// Syntactic defects are reported as [`LimitsError::Syntax`]; values that are
/// well formed but out of range, too wide for the target integer type, or
/// wider than `u64` are reported as [`LimitsError::OutOfRange`].
fn parse_bounded_value<T>(
    raw: &str,
    line: usize,
    minimum: T,
    maximum: T,
) -> Result<T, LimitsError>
where
    T: TryFrom<u64> + Ord,
{
    let magnitude = parse_canonical_decimal(raw, line)?;

    let typed = T::try_from(magnitude).map_err(|_| LimitsError::OutOfRange { line })?;
    if typed < minimum || typed > maximum {
        return Err(LimitsError::OutOfRange { line });
    }

    Ok(typed)
}

/// Accepts only non-empty ASCII digits with no sign and no redundant leading
/// zero, then widens them to `u64`; a magnitude too large for `u64` is
/// already beyond every supported range and reports [`LimitsError::OutOfRange`].
fn parse_canonical_decimal(raw: &str, line: usize) -> Result<u64, LimitsError> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(LimitsError::Syntax { line });
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(LimitsError::Syntax { line });
    }

    match raw.parse::<u64>() {
        Ok(magnitude) => Ok(magnitude),
        Err(_) => Err(LimitsError::OutOfRange { line }),
    }
}
