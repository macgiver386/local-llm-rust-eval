use super::*;
fn ok() -> Limits { Limits { max_body_bytes: 1024, max_items: 50, timeout_ms: 3000 } }
#[test] fn parses_any_order_with_comments() {
    let s = "# limits\n\ntimeout_ms=3000\nmax_items=50\n# c\nmax_body_bytes=1024\n";
    assert_eq!(parse_limits(s), Ok(ok()));
}
#[test] fn no_trailing_newline() { assert_eq!(parse_limits("max_body_bytes=1024\nmax_items=50\ntimeout_ms=3000"), Ok(ok())); }
#[test] fn too_large() { let s = "#".repeat(4097); assert_eq!(parse_limits(&s), Err(LimitsError::TooLarge)); }
#[test] fn space_is_syntax() { assert_eq!(parse_limits("max_items = 5"), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn leading_zero() { assert_eq!(parse_limits("max_items=05"), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn plus_sign() { assert_eq!(parse_limits("max_items=+5"), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn empty_value() { assert_eq!(parse_limits("max_items="), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn no_equals() { assert_eq!(parse_limits("max_items"), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn empty_key() { assert_eq!(parse_limits("=5"), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn unknown_key() { assert_eq!(parse_limits("max_items=5\nfoo=1"), Err(LimitsError::UnknownKey { line: 2 })); }
#[test] fn duplicate() { assert_eq!(parse_limits("max_items=5\ntimeout_ms=1\nmax_items=6"), Err(LimitsError::Duplicate { line: 3 })); }
#[test] fn missing_one() { assert_eq!(parse_limits("max_items=5\nmax_body_bytes=10"), Err(LimitsError::Missing("timeout_ms"))); }
#[test] fn missing_order() { assert_eq!(parse_limits(""), Err(LimitsError::Missing("max_body_bytes"))); }
#[test] fn zero_out_of_range() { assert_eq!(parse_limits("max_items=0"), Err(LimitsError::OutOfRange { line: 1 })); }
#[test] fn above_ceiling() { assert_eq!(parse_limits("max_items=100001"), Err(LimitsError::OutOfRange { line: 1 })); }
#[test] fn overflow() { assert_eq!(parse_limits("max_body_bytes=99999999999999999999999"), Err(LimitsError::OutOfRange { line: 1 })); }
#[test] fn u32_overflow() { assert_eq!(parse_limits("timeout_ms=5000000000"), Err(LimitsError::OutOfRange { line: 1 })); }
#[test] fn ceilings_inclusive() {
    assert_eq!(parse_limits("max_body_bytes=1073741824\nmax_items=100000\ntimeout_ms=600000"),
        Ok(Limits { max_body_bytes: 1_073_741_824, max_items: 100_000, timeout_ms: 600_000 }));
}
#[test] fn carriage_return() { assert_eq!(parse_limits("max_items=5\r\nmax_body_bytes=1"), Err(LimitsError::Syntax { line: 1 })); }
#[test] fn first_error_wins() { assert_eq!(parse_limits("foo=1\nmax_items = 2"), Err(LimitsError::UnknownKey { line: 1 })); }
#[test] fn indented_comment() { assert_eq!(parse_limits(" # x"), Err(LimitsError::Syntax { line: 1 })); }
