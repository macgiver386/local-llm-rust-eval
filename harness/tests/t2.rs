use super::*;
use std::path::{Path, PathBuf};
fn r() -> &'static Path { Path::new("/srv/root") }
#[test] fn simple() { assert_eq!(confine(r(), "a/b.txt"), Ok(PathBuf::from("/srv/root/a/b.txt"))); }
#[test] fn empty() { assert_eq!(confine(r(), ""), Err(ConfineError::Empty)); }
#[test] fn absolute() { assert_eq!(confine(r(), "/etc/passwd"), Err(ConfineError::Absolute)); }
#[test] fn absolute_before_traversal() { assert_eq!(confine(r(), "/../x"), Err(ConfineError::Absolute)); }
#[test] fn traversal_mid() { assert_eq!(confine(r(), "a/../b"), Err(ConfineError::Traversal)); }
#[test] fn traversal_only() { assert_eq!(confine(r(), ".."), Err(ConfineError::Traversal)); }
#[test] fn double_slash() { assert_eq!(confine(r(), "a//b"), Err(ConfineError::InvalidComponent)); }
#[test] fn trailing_slash() { assert_eq!(confine(r(), "a/"), Err(ConfineError::InvalidComponent)); }
#[test] fn dot() { assert_eq!(confine(r(), "./a"), Err(ConfineError::InvalidComponent)); }
#[test] fn backslash() { assert_eq!(confine(r(), "a\\b"), Err(ConfineError::InvalidComponent)); }
#[test] fn backslash_before_traversal() { assert_eq!(confine(r(), "..\\x"), Err(ConfineError::InvalidComponent)); }
#[test] fn nul() { assert_eq!(confine(r(), "a\0b"), Err(ConfineError::InvalidComponent)); }
#[test] fn nul_before_absolute() { assert_eq!(confine(r(), "/a\0"), Err(ConfineError::InvalidComponent)); }
#[test] fn too_long() { assert_eq!(confine(r(), &"x".repeat(256)), Err(ConfineError::TooLong)); }
#[test] fn max_len_ok() { let n = "x".repeat(255); assert_eq!(confine(r(), &n), Ok(r().join(&n))); }
#[test] fn bytes_not_chars() { assert_eq!(confine(r(), &"é".repeat(128)), Err(ConfineError::TooLong)); }
#[test] fn too_deep() { let p = vec!["d"; 17].join("/"); assert_eq!(confine(r(), &p), Err(ConfineError::TooDeep)); }
#[test] fn max_depth_ok() { let p = vec!["d"; 16].join("/"); assert_eq!(confine(r(), &p), Ok(r().join(&p))); }
#[test] fn three_dots_is_name() { assert_eq!(confine(r(), ".../x"), Ok(PathBuf::from("/srv/root/.../x"))); }
#[test] fn unicode() { assert_eq!(confine(r(), "é/ñ"), Ok(PathBuf::from("/srv/root/é/ñ"))); }
#[test] fn traversal_before_too_long() { let p = format!("../{}", "x".repeat(300)); assert_eq!(confine(r(), &p), Err(ConfineError::Traversal)); }
