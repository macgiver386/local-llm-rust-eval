use super::*;
use std::collections::BTreeMap;

#[test]
fn valid_minimal_and_labels() {
    let input = "; comment line\n\nname: api-v2\nport: 8080\ntls: true\nlabel.env: prod\nlabel.tier: edge:1\n";
    let meta = parse_service_meta(input).unwrap();
    let mut labels = BTreeMap::new();
    labels.insert("env".to_string(), "prod".to_string());
    labels.insert("tier".to_string(), "edge:1".to_string());
    assert_eq!(
        meta,
        ServiceMeta {
            name: "api-v2".to_string(),
            port: 8080,
            tls: true,
            labels,
        }
    );
}

#[test]
fn too_large_checked_first() {
    let big = "\r".repeat(8193);
    assert_eq!(parse_service_meta(&big), Err(MetaError::TooLarge));
}

#[test]
fn cr_and_tab_rejected() {
    assert_eq!(
        parse_service_meta("name: ok\r\nport: 80\ntls: false\n"),
        Err(MetaError::Syntax { line: 1 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport:\t80\ntls: false\n"),
        Err(MetaError::Syntax { line: 2 })
    );
}

#[test]
fn missing_separator_and_bad_keys() {
    assert_eq!(
        parse_service_meta("name:ok\nport: 80\ntls: false"),
        Err(MetaError::Syntax { line: 1 })
    );
    assert_eq!(
        parse_service_meta("1name: ok\nport: 80\ntls: false"),
        Err(MetaError::Syntax { line: 1 })
    );
    assert_eq!(
        parse_service_meta("Name: ok\nport: 80\ntls: false"),
        Err(MetaError::Syntax { line: 1 })
    );
    assert_eq!(
        parse_service_meta("unknown: val\nname: ok\nport: 80\ntls: false"),
        Err(MetaError::Syntax { line: 1 })
    );
    assert_eq!(
        parse_service_meta("label.: val\nname: ok\nport: 80\ntls: false"),
        Err(MetaError::Syntax { line: 1 })
    );
}

#[test]
fn too_many_entries_cap() {
    let mut lines = vec![
        "name: svc".to_string(),
        "port: 443".to_string(),
        "tls: true".to_string(),
    ];
    for i in 0..29 {
        lines.push(format!("label.k{i}: v{i}"));
    }
    assert!(parse_service_meta(&lines.join("\n")).is_ok());
    lines.push("label.extra: boom".to_string());
    assert_eq!(
        parse_service_meta(&lines.join("\n")),
        Err(MetaError::TooManyEntries { line: 33 })
    );
}

#[test]
fn duplicate_key_rejected() {
    assert_eq!(
        parse_service_meta("name: a\nport: 80\ntls: false\nport: 81"),
        Err(MetaError::DuplicateKey { line: 4 })
    );
    assert_eq!(
        parse_service_meta("name: a\nport: 80\ntls: false\nlabel.x: 1\nlabel.x: 2"),
        Err(MetaError::DuplicateKey { line: 5 })
    );
}

#[test]
fn invalid_values() {
    assert_eq!(
        parse_service_meta("name: -bad\nport: 80\ntls: true"),
        Err(MetaError::InvalidValue { line: 1 })
    );
    assert_eq!(
        parse_service_meta("name: bad-\nport: 80\ntls: true"),
        Err(MetaError::InvalidValue { line: 1 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport: 080\ntls: true"),
        Err(MetaError::InvalidValue { line: 2 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport: 0\ntls: true"),
        Err(MetaError::InvalidValue { line: 2 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport: 65536\ntls: true"),
        Err(MetaError::InvalidValue { line: 2 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport: 80\ntls: yes"),
        Err(MetaError::InvalidValue { line: 3 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport: 80\ntls: true\nlabel.a:  leading"),
        Err(MetaError::InvalidValue { line: 4 })
    );
    assert_eq!(
        parse_service_meta("name: ok\nport: 80\ntls: true\nlabel.a: trailing "),
        Err(MetaError::InvalidValue { line: 4 })
    );
}

#[test]
fn missing_field_order() {
    assert_eq!(parse_service_meta(""), Err(MetaError::MissingField("name")));
    assert_eq!(
        parse_service_meta("name: a\ntls: true"),
        Err(MetaError::MissingField("port"))
    );
    assert_eq!(
        parse_service_meta("name: a\nport: 80"),
        Err(MetaError::MissingField("tls"))
    );
}
