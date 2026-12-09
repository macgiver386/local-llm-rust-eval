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
    // (1) Empty string
    if user.is_empty() {
        return Err(ConfineError::Empty);
    }

    // (2) Contains null or backslash
    if user.contains('\0') || user.contains('\\') {
        return Err(ConfineError::InvalidComponent);
    }

    // (3) Absolute path
    if user.starts_with('/') {
        return Err(ConfineError::Absolute);
    }

    let mut component_count = 0;
    let mut result = root.to_path_buf();

    // (4) Lexical component validation, left to right
    for component in user.split('/') {
        component_count += 1;

        // Empty component (e.g. "a//b", trailing "/")
        if component.is_empty() {
            return Err(ConfineError::InvalidComponent);
        }

        // Current-directory reference
        if component == "." {
            return Err(ConfineError::InvalidComponent);
        }

        // Parent-directory traversal
        if component == ".." {
            return Err(ConfineError::Traversal);
        }

        // Component exceeds 255 bytes
        if component.len() > 255 {
            return Err(ConfineError::TooLong);
        }

        result.push(component);
    }

    // (5) Depth limit
    if component_count > 16 {
        return Err(ConfineError::TooDeep);
    }

    Ok(result)
}
