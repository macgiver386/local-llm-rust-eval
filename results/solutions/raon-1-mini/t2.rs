// Lexical path confinement for an untrusted relative path.
//
// All checks are performed against the supplied `user` string only; no
// filesystem operation is ever performed. The returned `PathBuf` is a lexical
// join of `root` with the validated path components.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfineError {
    Empty,
    Absolute,
    Traversal,
    InvalidComponent,
    TooLong,
    TooDeep,
}

pub fn confine(root: &std::path::Path, user: &str) -> Result<std::path::PathBuf, ConfineError> {
    // (1) Empty string.
    if user.is_empty() {
        return Err(ConfineError::Empty);
    }

    // (2) NUL byte or backslash anywhere in the string.
    if user.contains('\0') || user.contains('\\') {
        return Err(ConfineError::InvalidComponent);
    }

    // (3) Absolute path.
    if user.starts_with('/') {
        return Err(ConfineError::Absolute);
    }

    let mut out = root.to_path_buf();
    let mut component_count = 0usize;

    // (4) Split on '/' and validate components left-to-right.
    for component in user.split('/') {
        if component.is_empty() || component == "." {
            return Err(ConfineError::InvalidComponent);
        }

        if component == ".." {
            return Err(ConfineError::Traversal);
        }

        // Component longer than 255 bytes, measured on raw UTF-8 bytes.
        if component.len() > 255 {
            return Err(ConfineError::TooLong);
        }

        component_count += 1;
        if component_count > 16 {
            return Err(ConfineError::TooDeep);
        }

        out.push(component);
    }

    // (5) More than 16 components was already rejected while counting.
    Ok(out)
}
