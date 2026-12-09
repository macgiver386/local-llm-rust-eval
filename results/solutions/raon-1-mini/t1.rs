use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    pub max_body_bytes: u64,
    pub max_items: u32,
    pub timeout_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitsError {
    TooLarge,
    Syntax { line: usize },
    UnknownKey { line: usize },
    Duplicate { line: usize },
    Missing(&'static str),
    OutOfRange { line: usize },
}

enum Field {
    MaxBodyBytes,
    MaxItems,
    TimeoutMs,
}

struct Parsed {
    max_body_bytes: Option<u64>,
    max_items: Option<u64>,
    timeout_ms: Option<u64>,
}

const INPUT_LIMIT_BYTES: usize = 4096;
const MAX_BODY_BYTES: u128 = 1_073_741_824;
const MAX_ITEMS: u128 = 100_000;
const MAX_TIMEOUT_MS: u128 = 600_000;

fn is_valid_key(key: &str) -> bool {
    !key.is_empty()
        && key
            .bytes()
            .all(|byte| byte == b'_' || (b'a'..=b'z').contains(&byte))
}

fn field_for_key(key: &str) -> Option<Field> {
    match key {
        "max_body_bytes" => Some(Field::MaxBodyBytes),
        "max_items" => Some(Field::MaxItems),
        "timeout_ms" => Some(Field::TimeoutMs),
        _ => None,
    }
}

fn validate_canonical_decimal(value: &str, line: usize) -> Result<u128, LimitsError> {
    let bytes = value.as_bytes();

    if bytes.is_empty() {
        return Err(LimitsError::Syntax { line });
    }

    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err(LimitsError::Syntax { line });
    }

    let mut acc: u128 = 0;

    for &byte in bytes {
        if byte < b'0' || byte > b'9' {
            return Err(LimitsError::Syntax { line });
        }

        acc = acc.saturating_mul(10).saturating_add(u128::from(byte - b'0'));
    }

    Ok(acc)
}

fn range_allowed(field: Field, number: u128) -> Result<(), LimitsError> {
    let allowed = match field {
        Field::MaxBodyBytes => 1..=MAX_BODY_BYTES,
        Field::MaxItems => 1..=MAX_ITEMS,
        Field::TimeoutMs => 1..=MAX_TIMEOUT_MS,
    };

    if allowed.contains(&number) {
        Ok(())
    } else {
        Err(LimitsError::OutOfRange { line: 0 })
    }
}

pub fn parse_limits(input: &str) -> Result<Limits, LimitsError> {
    if input.len() > INPUT_LIMIT_BYTES {
        return Err(LimitsError::TooLarge);
    }

    let mut parsed = Parsed {
        max_body_bytes: None,
        max_items: None,
        timeout_ms: None,
    };

    let mut seen_keys: HashSet<&str> = HashSet::new();

    for (index, line) in input.split('\n').enumerate() {
        let line_number = index + 1;

        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if line.contains('\r') || line.contains(' ') || line.contains('\t') {
            return Err(LimitsError::Syntax { line: line_number });
        }

        let Some(equals) = line.find('=') else {
            return Err(LimitsError::Syntax { line: line_number });
        };

        let key = &line[..equals];
        let value = &line[equals + 1..];

        if key.is_empty() || !is_valid_key(key) {
            return Err(LimitsError::Syntax { line: line_number });
        }

        let Some(field) = field_for_key(key) else {
            return Err(LimitsError::UnknownKey { line: line_number });
        };

        if !seen_keys.insert(key) {
            return Err(LimitsError::Duplicate { line: line_number });
        }

        let number = validate_canonical_decimal(value, line_number)?;

        let allowed = match field {
            Field::MaxBodyBytes => 1..=MAX_BODY_BYTES,
            Field::MaxItems => 1..=MAX_ITEMS,
            Field::TimeoutMs => 1..=MAX_TIMEOUT_MS,
        };

        if !allowed.contains(&number) {
            return Err(LimitsError::OutOfRange { line: line_number });
        }

        match field {
            Field::MaxBodyBytes => parsed.max_body_bytes = Some(number as u64),
            Field::MaxItems => parsed.max_items = Some(number as u64),
            Field::TimeoutMs => parsed.timeout_ms = Some(number as u64),
        }
    }

    let max_body_bytes = parsed
        .max_body_bytes
        .ok_or(LimitsError::Missing("max_body_bytes"))?;

    let max_items = parsed
        .max_items
        .ok_or(LimitsError::Missing("max_items"))?;

    let timeout_ms = parsed
        .timeout_ms
        .ok_or(LimitsError::Missing("timeout_ms"))?;

    Ok(Limits {
        max_body_bytes,
        max_items: max_items as u32,
        timeout_ms: timeout_ms as u32,
    })
}
