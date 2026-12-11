use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactPathError {
    Empty,
    ControlOrForbidden,
    Absolute,
    TooLongTotal,
    EmptySegment,
    DotSegment,
    InvalidSegment,
    TooDeep,
}

pub fn confine_artifact(root: &Path, rel: &str) -> Result<PathBuf, ArtifactPathError> {
    if rel.is_empty() {
        return Err(ArtifactPathError::Empty);
    }
    if rel
        .bytes()
        .any(|b| b < 0x20 || b == 0x7F || b == b'\\' || b == b'%')
    {
        return Err(ArtifactPathError::ControlOrForbidden);
    }
    if rel.starts_with('/') {
        return Err(ArtifactPathError::Absolute);
    }
    if rel.len() > 1024 {
        return Err(ArtifactPathError::TooLongTotal);
    }

    let mut out = root.to_path_buf();
    let mut depth: usize = 0;

    for seg in rel.split('/') {
        if seg.is_empty() {
            return Err(ArtifactPathError::EmptySegment);
        }
        if seg == "." || seg == ".." {
            return Err(ArtifactPathError::DotSegment);
        }
        if seg.len() > 128
            || seg.starts_with('-')
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(ArtifactPathError::InvalidSegment);
        }
        depth += 1;
        out.push(seg);
    }

    if depth > 8 {
        return Err(ArtifactPathError::TooDeep);
    }

    Ok(out)
}
