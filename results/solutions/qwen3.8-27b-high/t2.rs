//! Lexical path confinement for untrusted relative paths.
//!
//! [`confine`] validates a user-supplied path string without touching the
//! filesystem and, if it is a safe relative path, joins it onto a trusted root.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

/// Why [`confine`] refused a user-supplied path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    /// The user path was an empty string.
    Empty,
    /// The user path started with `/`.
    Absolute,
    /// A path component was `..`.
    Traversal,
    /// The user path contained a NUL or backslash, or had an empty component
    /// or a component that was exactly `.`.
    InvalidComponent,
    /// A path component was longer than 255 bytes.
    TooLong,
    /// The user path had more than 16 components.
    TooDeep,
}

/// Maximum length of a single path component, in bytes.
const MAX_COMPONENT_BYTES: usize = 255;

/// Maximum number of path components in a user path.
const MAX_COMPONENTS: usize = 16;

/// Lexically confine an untrusted relative path `user` under `root`.
///
/// `user` is accepted only if it is a non-empty relative path whose
/// components are ordinary names: separated by `/` only, never empty,
/// never `.` or `..`, at most 255 bytes each, with at most 16 components.
/// An accepted path is returned as `root` joined with those components.
///
/// The check is purely lexical: no filesystem access is performed, and
/// untrusted input yields only a [`ConfineError`], never a panic.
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

    let components: Vec<&str> = user.split('/').collect();

    for component in &components {
        if component.is_empty() || *component == "." {
            return Err(ConfineError::InvalidComponent);
        }
        if *component == ".." {
            return Err(ConfineError::Traversal);
        }
        if component.len() > MAX_COMPONENT_BYTES {
            return Err(ConfineError::TooLong);
        }
    }

    if components.len() > MAX_COMPONENTS {
        return Err(ConfineError::TooDeep);
    }

    let mut confined = root.to_path_buf();
    for component in &components {
        confined.push(component);
    }
    Ok(confined)
}
