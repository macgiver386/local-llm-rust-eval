//! Lexical path confinement for an untrusted relative path.

/// Why a user-supplied path was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    Empty,
    Absolute,
    Traversal,
    InvalidComponent,
    TooLong,
    TooDeep,
}

/// Lexically confine `user` to `root` without touching the filesystem.
///
/// `user` must be a relative, `/`-separated path of ordinary components.
/// Checks run in a fixed order: empty -> NUL/backslash -> absolute ->
/// per-component validity (left to right) -> depth. Components exactly
/// equal to `...` are ordinary names; only exactly `..` is traversal.
pub fn confine(root: &std::path::Path, user: &str) -> Result<std::path::PathBuf, ConfineError> {
    if user.is_empty() {
        return Err(ConfineError::Empty);
    }
    if user.contains(['\0', '\\']) {
        return Err(ConfineError::InvalidComponent);
    }
    if user.starts_with('/') {
        return Err(ConfineError::Absolute);
    }

    let mut depth = 0usize;
    for component in user.split('/') {
        depth += 1;
        if component.is_empty() || component == "." {
            return Err(ConfineError::InvalidComponent);
        }
        if component == ".." {
            return Err(ConfineError::Traversal);
        }
        if component.len() > 255 {
            return Err(ConfineError::TooLong);
        }
    }
    if depth > 16 {
        return Err(ConfineError::TooDeep);
    }

    let mut out = root.to_path_buf();
    for component in user.split('/') {
        out.push(component);
    }
    Ok(out)
}
