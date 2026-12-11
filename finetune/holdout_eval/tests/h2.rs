use super::*;
use std::path::{Path, PathBuf};

#[test]
fn valid_paths() {
    let root = Path::new("/var/artifacts");
    assert_eq!(
        confine_artifact(root, "ns/pkg-1.0/file_a.tar.gz"),
        Ok(PathBuf::from("/var/artifacts/ns/pkg-1.0/file_a.tar.gz"))
    );
    assert_eq!(
        confine_artifact(root, "a/b/c/d/e/f/g/h"),
        Ok(PathBuf::from("/var/artifacts/a/b/c/d/e/f/g/h"))
    );
    assert_eq!(
        confine_artifact(root, ".../.hidden"),
        Ok(PathBuf::from("/var/artifacts/.../.hidden"))
    );
}

#[test]
fn empty_and_control_and_forbidden() {
    let root = Path::new("/r");
    assert_eq!(confine_artifact(root, ""), Err(ArtifactPathError::Empty));
    assert_eq!(
        confine_artifact(root, "a\0b"),
        Err(ArtifactPathError::ControlOrForbidden)
    );
    assert_eq!(
        confine_artifact(root, "a\nb"),
        Err(ArtifactPathError::ControlOrForbidden)
    );
    assert_eq!(
        confine_artifact(root, "a\x7fb"),
        Err(ArtifactPathError::ControlOrForbidden)
    );
    assert_eq!(
        confine_artifact(root, r"a\b"),
        Err(ArtifactPathError::ControlOrForbidden)
    );
    assert_eq!(
        confine_artifact(root, "a/%2e%2e/b"),
        Err(ArtifactPathError::ControlOrForbidden)
    );
    // Control checked before Absolute
    assert_eq!(
        confine_artifact(root, "/a\\b"),
        Err(ArtifactPathError::ControlOrForbidden)
    );
}

#[test]
fn absolute_and_total_len() {
    let root = Path::new("/r");
    assert_eq!(
        confine_artifact(root, "/etc/passwd"),
        Err(ArtifactPathError::Absolute)
    );
    let long = "a".repeat(1025);
    assert_eq!(
        confine_artifact(root, &long),
        Err(ArtifactPathError::TooLongTotal)
    );
}

#[test]
fn segments_validation_and_depth() {
    let root = Path::new("/r");
    assert_eq!(
        confine_artifact(root, "a//b"),
        Err(ArtifactPathError::EmptySegment)
    );
    assert_eq!(
        confine_artifact(root, "a/"),
        Err(ArtifactPathError::EmptySegment)
    );
    assert_eq!(
        confine_artifact(root, "a/./b"),
        Err(ArtifactPathError::DotSegment)
    );
    assert_eq!(
        confine_artifact(root, "a/../b"),
        Err(ArtifactPathError::DotSegment)
    );
    assert_eq!(
        confine_artifact(root, "a/-flag"),
        Err(ArtifactPathError::InvalidSegment)
    );
    assert_eq!(
        confine_artifact(root, "a/bad space"),
        Err(ArtifactPathError::InvalidSegment)
    );
    let seg129 = "x".repeat(129);
    assert_eq!(
        confine_artifact(root, &seg129),
        Err(ArtifactPathError::InvalidSegment)
    );
    assert_eq!(
        confine_artifact(root, "a/b/c/d/e/f/g/h/i"),
        Err(ArtifactPathError::TooDeep)
    );
    // Invalid segment in 9th position reported as InvalidSegment before TooDeep
    assert_eq!(
        confine_artifact(root, "a/b/c/d/e/f/g/h/.."),
        Err(ArtifactPathError::DotSegment)
    );
}
