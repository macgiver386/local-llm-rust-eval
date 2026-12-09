//! Lexical confinement of untrusted relative paths.
//!
//! [`confine`] validates a user-supplied slash-separated relative path
//! component-by-component and joins the accepted components onto a trusted
//! root. It is purely lexical: nothing in this module inspects, creates or
//! resolves anything on the filesystem.

/// Maximum length of a single path component, in bytes.
const MAX_COMPONENT_BYTES: usize = 255;

/// Maximum number of path components in a user-supplied relative path.
const MAX_COMPONENTS: usize = 16;

/// Reasons a user-supplied path was refused by [`confine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    /// The supplied string was empty.
    Empty,
    /// The supplied string started with '/', i.e. it was absolute.
    Absolute,
    /// The supplied string contained a ".." component.
    Traversal,
    /// A component was empty ("a//b", leading or trailing '/') or exactly ".".
    InvalidComponent,
    /// A component exceeded [`MAX_COMPONENT_BYTES`] bytes.
    TooLong,
    /// The path had more than [`MAX_COMPONENTS`] components.
    TooDeep,
}

/// Lexically confine `user` below `root`.
///
/// # Inputs
///
/// * `root` — trusted directory the result is built on; used as-is, never
///   inspected.
/// * `user` — untrusted slash-separated relative path, checked in this order:
///   emptiness, NUL/backslash rejection, leading '/', then each component
///   left to right for empty, ".", ".." and 255-byte length, then the
///   16-component depth limit.
///
/// # Outputs
///
/// On success returns `root` joined with the accepted components, verbatim.
/// Names such as "..." are ordinary names. On failure returns a
/// [`ConfineError`] and no path.
///
/// # Errors
///
/// [`ConfineError::Empty`], [`ConfineError::Absolute`],
/// [`ConfineError::Traversal`], [`ConfineError::InvalidComponent`],
/// [`ConfineError::TooLong`] or [`ConfineError::TooDeep`], as described on
/// the enum.
///
/// # Side effects
///
/// None. The function performs no filesystem access and cannot panic on any
/// input; all inputs are length-checked and the join only ever appends
/// components already validated to be non-empty, non-"." and non-"..".
pub fn confine(root: &std::path::Path, user: &str) -> Result<std::path::PathBuf, ConfineError> {
    if user.is_empty() {
        return Err(ConfineError::Empty);
    }
    if user.contains('\0') || user.contains('\\') {
        return Err(ConfineError::InvalidComponent);
    }
    if user.starts_with('/') {
        return Err(ConfineError::Absolute);
    }

    let mut result = std::path::PathBuf::from(root);
    let mut depth = 0usize;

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

        depth += 1;
        result.push(component);
    }

    if depth > MAX_COMPONENTS {
        return Err(ConfineError::TooDeep);
    }

    Ok(result)
}
