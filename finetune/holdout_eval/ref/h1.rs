use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceMeta {
    pub name: String,
    pub port: u16,
    pub tls: bool,
    pub labels: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetaError {
    TooLarge,
    TooManyEntries { line: usize },
    Syntax { line: usize },
    DuplicateKey { line: usize },
    InvalidValue { line: usize },
    MissingField(&'static str),
}

fn is_valid_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-'))
}

fn is_valid_value_base(val: &str) -> bool {
    let bytes = val.as_bytes();
    if bytes.is_empty() || bytes.len() > 256 {
        return false;
    }
    if bytes.first() == Some(&b' ') || bytes.last() == Some(&b' ') {
        return false;
    }
    bytes.iter().all(|&b| (0x20..=0x7E).contains(&b))
}

fn is_valid_name(val: &str) -> bool {
    let bytes = val.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    let (Some(&first), Some(&last)) = (bytes.first(), bytes.last()) else {
        return false;
    };
    let is_alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    is_alnum(first) && is_alnum(last) && bytes.iter().all(|&b| is_alnum(b) || b == b'-')
}

fn parse_port(val: &str) -> Option<u16> {
    let bytes = val.as_bytes();
    if bytes.is_empty() || bytes.first() == Some(&b'0') {
        return None;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let port: u16 = val.parse().ok()?;
    (port >= 1).then_some(port)
}

pub fn parse_service_meta(input: &str) -> Result<ServiceMeta, MetaError> {
    if input.len() > 8192 {
        return Err(MetaError::TooLarge);
    }

    let trimmed = input.strip_suffix('\n').unwrap_or(input);
    let mut seen_keys: BTreeSet<&str> = BTreeSet::new();
    let mut entry_count: usize = 0;

    let mut name: Option<String> = None;
    let mut port: Option<u16> = None;
    let mut tls: Option<bool> = None;
    let mut labels: BTreeMap<String, String> = BTreeMap::new();

    if !trimmed.is_empty() {
        for (idx, line_str) in trimmed.split('\n').enumerate() {
            let line = idx + 1;
            if line_str.is_empty() || line_str.starts_with(';') {
                continue;
            }
            if line_str.contains('\r') || line_str.contains('\t') {
                return Err(MetaError::Syntax { line });
            }
            let Some((key, value)) = line_str.split_once(": ") else {
                return Err(MetaError::Syntax { line });
            };
            if !is_valid_key(key) {
                return Err(MetaError::Syntax { line });
            }

            entry_count += 1;
            if entry_count > 32 {
                return Err(MetaError::TooManyEntries { line });
            }
            if !seen_keys.insert(key) {
                return Err(MetaError::DuplicateKey { line });
            }

            match key {
                "name" => {
                    if !is_valid_value_base(value) || !is_valid_name(value) {
                        return Err(MetaError::InvalidValue { line });
                    }
                    name = Some(value.to_string());
                }
                "port" => {
                    if !is_valid_value_base(value) {
                        return Err(MetaError::InvalidValue { line });
                    }
                    let Some(p) = parse_port(value) else {
                        return Err(MetaError::InvalidValue { line });
                    };
                    port = Some(p);
                }
                "tls" => {
                    if !is_valid_value_base(value) {
                        return Err(MetaError::InvalidValue { line });
                    }
                    match value {
                        "true" => tls = Some(true),
                        "false" => tls = Some(false),
                        _ => return Err(MetaError::InvalidValue { line }),
                    }
                }
                _ => {
                    let Some(suffix) = key.strip_prefix("label.") else {
                        return Err(MetaError::Syntax { line });
                    };
                    if suffix.is_empty() {
                        return Err(MetaError::Syntax { line });
                    }
                    if !is_valid_value_base(value) {
                        return Err(MetaError::InvalidValue { line });
                    }
                    labels.insert(suffix.to_string(), value.to_string());
                }
            }
        }
    }

    let name = name.ok_or(MetaError::MissingField("name"))?;
    let port = port.ok_or(MetaError::MissingField("port"))?;
    let tls = tls.ok_or(MetaError::MissingField("tls"))?;

    Ok(ServiceMeta {
        name,
        port,
        tls,
        labels,
    })
}
