//! Lexical confinement of untrusted relative paths.
//!
//! [`confine`] validates an untrusted path string and joins it beneath a
//! trusted root using purely lexical checks. The filesystem is never touched:
//! no existence, permission, symlink or canonicalization check is performed.
//! If the returned path is later opened, the caller must still resolve it
//! without following links out of the root.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

/// Maximum length of one path component, in bytes.
const MAX_COMPONENT_BYTES: usize = 255;

/// Maximum number of path components in one relative path.
const MAX_COMPONENTS: usize = 16;

/// Refusal reasons produced by [`confine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    /// The input string is empty.
    Empty,
    /// The input starts with `'/'`.
    Absolute,
    /// A component is exactly `..`.
    Traversal,
    /// The input contains a NUL (`'\0'`) or backslash (`'\\'`) anywhere, an
    /// empty component (`a//b` or a trailing `'/'`), or a component that is `.`.
    InvalidComponent,
    /// A component is longer than 255 bytes.
    TooLong,
    /// The input has more than 16 components.
    TooDeep,
}

/// Lexically confine the untrusted relative path `user` beneath `root`.
///
/// Checks run in this order and the first failure is returned:
///
/// 1. `user` is empty -> [`ConfineError::Empty`].
/// 2. `user` contains `'\0'` or `'\\'` anywhere -> [`ConfineError::InvalidComponent`].
/// 3. `user` starts with `'/'` -> [`ConfineError::Absolute`].
/// 4. Components, split on `'/'` and examined left to right: an empty
///    component or exactly `.` -> [`ConfineError::InvalidComponent`]; exactly
///    `..` -> [`ConfineError::Traversal`]; longer than 255 bytes ->
///    [`ConfineError::TooLong`].
/// 5. More than 16 components -> [`ConfineError::TooDeep`].
///
/// On success returns `root` joined with the components; names such as `...`
/// are ordinary names. The filesystem is never touched, and no input can
/// cause a panic.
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

    // Validate every component before applying the depth check, so the
    // per-component refusals of step 4 win over the step 5 depth refusal.
    let mut component_count: usize = 0;
    for component in user.split('/') {
        if component.is_empty() || component == "." {
            return Err(ConfineError::InvalidComponent);
        }
        if component == ".." {
            return Err(ConfineError::Traversal);
        }
        if component.len() > MAX_COMPONENT_BYTES {
            return Err(ConfineError::TooLong);
        }
        component_count += 1;
    }
    if component_count > MAX_COMPONENTS {
        return Err(ConfineError::TooDeep);
    }

    // Each component is now a validated plain name without separators, so
    // pushing them one by one is exactly `root` joined with the components.
    let mut confined = root.to_path_buf();
    for component in user.split('/') {
        confined.push(component);
    }
    Ok(confined)
}
