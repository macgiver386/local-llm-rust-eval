//! Lexical confinement of an untrusted relative path onto a trusted root.
//!
//! [`confine`] inspects the caller-supplied path purely lexically: it never
//! touches the filesystem, so symlink races and resolution ambiguity cannot
//! occur. Every check fails closed with a distinct [`ConfineError`] variant.

use std::path::{Path, PathBuf};

/// Errors returned by [`confine`] when a path cannot be confined under `root`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    /// The input string was empty.
    Empty,
    /// The input started with `/` (an absolute path).
    Absolute,
    /// The input contained a `..` component.
    Traversal,
    /// The input had an empty or `.` component, or a NUL/backslash byte.
    InvalidComponent,
    /// A single component exceeded 255 bytes.
    TooLong,
    /// The input had more than 16 components.
    TooDeep,
}

/// Confine the untrusted relative path `user` onto `root`, lexically only.
///
/// Checks run in this order:
/// 1. empty input -> [`ConfineError::Empty`];
/// 2. a NUL byte or backslash anywhere -> [`ConfineError::InvalidComponent`];
/// 3. a leading `/` -> [`ConfineError::Absolute`];
/// 4. each `/`-separated component, left to right: empty or `.` ->
///    [`ConfineError::InvalidComponent`], `..` -> [`ConfineError::Traversal`],
///    longer than 255 bytes -> [`ConfineError::TooLong`];
/// 5. more than 16 components -> [`ConfineError::TooDeep`].
///
/// On success the result is `root` joined with the validated components. The
/// filesystem is never accessed and untrusted input never reaches a panic path.
pub fn confine(root: &Path, user: &str) -> Result<PathBuf, ConfineError> {
    if user.is_empty() {
        return Err(ConfineError::Empty);
    }
    if user.contains('\0') || user.contains('\\') {
        return Err(ConfineError::InvalidComponent);
    }
    if user.starts_with('/') {
        return Err(ConfineError::Absolute);
    }

    // Components are validated before the result is produced. The running count
    // is tracked separately from `result`, because `root` may legitimately carry
    // its own segments that must not count toward the user depth limit.
    let mut result = root.to_path_buf();
    let mut count = 0usize;
    for component in user.split('/') {
        count += 1;
        if component.is_empty() || component == "." {
            return Err(ConfineError::InvalidComponent);
        }
        if component == ".." {
            return Err(ConfineError::Traversal);
        }
        // `str::len()` is the byte length, so this is the intended 255-byte bound.
        if component.len() > 255 {
            return Err(ConfineError::TooLong);
        }
        result.push(component);
    }
    if count > 16 {
        return Err(ConfineError::TooDeep);
    }
    Ok(result)
}
