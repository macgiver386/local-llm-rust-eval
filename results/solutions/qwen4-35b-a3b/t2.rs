//! Lexical confinement for untrusted relative paths.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

/// Reason an untrusted relative path was rejected by [`confine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    /// The input string was empty.
    Empty,
    /// The input string started with `/` and is therefore absolute.
    Absolute,
    /// The input contained a `..` component that would escape the root.
    Traversal,
    /// The input contained an invalid component: an empty segment, `.`,
    /// a NUL byte, or a backslash.
    InvalidComponent,
    /// A component exceeded 255 bytes.
    TooLong,
    /// The path contained more than 16 components.
    TooDeep,
}

/// Lexically confine the untrusted relative path `user` beneath `root`.
///
/// The check is purely lexical and never touches the filesystem. On success
/// the returned path is `root` joined with the validated components of
/// `user`; otherwise a [`ConfineError`] describing the first violation (in the
/// documented check order) is returned. No side effects occur beyond allocating
/// the result.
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

    let parts: Vec<&str> = user.split('/').collect();
    for &part in &parts {
        if part.is_empty() || part == "." {
            return Err(ConfineError::InvalidComponent);
        }
        if part == ".." {
            return Err(ConfineError::Traversal);
        }
        if part.len() > 255 {
            return Err(ConfineError::TooLong);
        }
    }
    if parts.len() > 16 {
        return Err(ConfineError::TooDeep);
    }

    let mut result = root.to_path_buf();
    for part in parts {
        result.push(part);
    }
    Ok(result)
}
