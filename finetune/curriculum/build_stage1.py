#!/usr/bin/env python3
"""Stage 1 Curriculum: Strict Bounded Parsing, Validation & Panic-Free Rust (6 tasks).
Validates every reference solution with cargo build + clippy -D clippy::all + cargo test + 0 panic paths,
then writes data/curriculum_stage1.jsonl.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "holdout_eval"))
import run_holdout  # noqa: E402

STAGE_TASKS = [
    {
        "task_id": "c1_01",
        "cargo_deps": "",
        "spec": """Implement a strict semantic version parser and comparator.

pub struct SemVer { pub major: u32, pub minor: u32, pub patch: u32, pub pre: Option<String> }
pub enum SemVerError { Empty, TooLong, InvalidFormat, InvalidNumber, InvalidPreRelease }
pub fn parse_semver(input: &str) -> Result<SemVer, SemVerError>

`SemVer` must derive `Debug, Clone, PartialEq, Eq`.
`SemVerError` must derive `Debug, Clone, Copy, PartialEq, Eq`.
Implement `Ord` and `PartialOrd` for `SemVer` following SemVer 2.0 precedence:
- Compare `(major, minor, patch)` numerically first.
- A release version (`pre: None`) has HIGHER precedence than any pre-release (`pre: Some(_)`).
- Two pre-releases are compared dot-separated identifier by identifier:
  - Both numeric ASCII identifiers -> compare as `u64` numerically (if too large for `u64`, compare length then lexicographically).
  - One numeric, one non-numeric -> numeric has LOWER precedence.
  - Both non-numeric -> ASCII lexicographical order.
  - If all compared identifiers are equal, fewer identifiers has LOWER precedence.

Parsing rules (in order):
1. Empty -> `Empty`.
2. `input.len() > 128` -> `TooLong`.
3. Split at first `'-'` (if any) into `(core, pre_opt)`. `core` must have exactly 3 dot-separated parts; otherwise `InvalidFormat`.
4. Each of the 3 core parts must be canonical decimal `u32` (non-empty ASCII digits, no leading zero unless `"0"`, no sign, fits in `u32`); otherwise `InvalidNumber`.
5. If `pre_opt` is `Some(pre)`: `pre` must be non-empty; split on `'.'`; every identifier must be non-empty, ASCII `[A-Za-z0-9-]`, and if all-digits must not have a leading zero unless `"0"`; otherwise `InvalidPreRelease`.""",
        "tests": """use super::*;

#[test]
fn valid_and_ordering() {
    let a = parse_semver("1.0.0-alpha").unwrap();
    let b = parse_semver("1.0.0-alpha.1").unwrap();
    let c = parse_semver("1.0.0-alpha.beta").unwrap();
    let d = parse_semver("1.0.0-beta").unwrap();
    let e = parse_semver("1.0.0-beta.2").unwrap();
    let f = parse_semver("1.0.0-beta.11").unwrap();
    let g = parse_semver("1.0.0").unwrap();
    let ordered = [a, b, c, d, e, f, g];
    for w in ordered.windows(2) {
        assert!(w[0] < w[1], "{:?} should be < {:?}", w[0], w[1]);
    }
}

#[test]
fn errors() {
    assert_eq!(parse_semver(""), Err(SemVerError::Empty));
    assert_eq!(parse_semver(&"1".repeat(129)), Err(SemVerError::TooLong));
    assert_eq!(parse_semver("1.2"), Err(SemVerError::InvalidFormat));
    assert_eq!(parse_semver("01.2.3"), Err(SemVerError::InvalidNumber));
    assert_eq!(parse_semver("1.2.4294967296"), Err(SemVerError::InvalidNumber));
    assert_eq!(parse_semver("1.2.3-"), Err(SemVerError::InvalidPreRelease));
    assert_eq!(parse_semver("1.2.3-01"), Err(SemVerError::InvalidPreRelease));
    assert_eq!(parse_semver("1.2.3-a..b"), Err(SemVerError::InvalidPreRelease));
    assert_eq!(parse_semver("1.2.3-a_b"), Err(SemVerError::InvalidPreRelease));
}
""",
        "ref": """use std::cmp::Ordering;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub pre: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemVerError {
    Empty,
    TooLong,
    InvalidFormat,
    InvalidNumber,
    InvalidPreRelease,
}

fn parse_u32_canonical(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || (b.len() > 1 && b.first() == Some(&b'0')) {
        return None;
    }
    if !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    s.parse::<u32>().ok()
}

fn is_numeric_ident(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn cmp_pre_ident(a: &str, b: &str) -> Ordering {
    match (is_numeric_ident(a), is_numeric_ident(b)) {
        (true, true) => match (a.parse::<u64>(), b.parse::<u64>()) {
            (Ok(x), Ok(y)) => x.cmp(&y),
            _ => a.len().cmp(&b.len()).then_with(|| a.cmp(b)),
        },
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.cmp(b),
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => {
                    let mut ia = a.split('.');
                    let mut ib = b.split('.');
                    loop {
                        match (ia.next(), ib.next()) {
                            (Some(x), Some(y)) => {
                                let o = cmp_pre_ident(x, y);
                                if o != Ordering::Equal {
                                    return o;
                                }
                            }
                            (None, Some(_)) => return Ordering::Less,
                            (Some(_), None) => return Ordering::Greater,
                            (None, None) => return Ordering::Equal,
                        }
                    }
                }
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub fn parse_semver(input: &str) -> Result<SemVer, SemVerError> {
    if input.is_empty() {
        return Err(SemVerError::Empty);
    }
    if input.len() > 128 {
        return Err(SemVerError::TooLong);
    }
    let (core, pre_opt) = match input.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (input, None),
    };
    let mut parts = core.split('.');
    let (Some(maj), Some(min), Some(pat), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(SemVerError::InvalidFormat);
    };
    let major = parse_u32_canonical(maj).ok_or(SemVerError::InvalidNumber)?;
    let minor = parse_u32_canonical(min).ok_or(SemVerError::InvalidNumber)?;
    let patch = parse_u32_canonical(pat).ok_or(SemVerError::InvalidNumber)?;

    let pre = match pre_opt {
        None => None,
        Some(p) => {
            if p.is_empty() {
                return Err(SemVerError::InvalidPreRelease);
            }
            for ident in p.split('.') {
                let b = ident.as_bytes();
                if b.is_empty()
                    || !b
                        .iter()
                        .all(|&c| c.is_ascii_alphanumeric() || c == b'-')
                {
                    return Err(SemVerError::InvalidPreRelease);
                }
                if is_numeric_ident(ident) && b.len() > 1 && b.first() == Some(&b'0') {
                    return Err(SemVerError::InvalidPreRelease);
                }
            }
            Some(p.to_string())
        }
    };

    Ok(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}
""",
    },
    {
        "task_id": "c1_02",
        "cargo_deps": "",
        "spec": """Implement a strict IPv4 CIDR parser and containment checker (manual parsing, std only).

pub struct Ipv4Cidr { pub network: u32, pub prefix_len: u8 }
pub enum CidrError { Empty, InvalidFormat, InvalidOctet, InvalidPrefix, NonCanonicalHostBits }
pub fn parse_cidr(input: &str) -> Result<Ipv4Cidr, CidrError>

impl Ipv4Cidr {
    pub fn contains(&self, ip: [u8; 4]) -> bool;
}

Both `Ipv4Cidr` and `CidrError` must derive `Debug, Clone, Copy, PartialEq, Eq`.

Rules (in order):
1. Empty -> `Empty`.
2. Split on single `'/'` into `(addr, prefix)`; if no `'/'` or more than one `'/'` -> `InvalidFormat`.
3. `addr` must have exactly 4 dot-separated parts; otherwise `InvalidFormat`.
4. Each octet must be canonical decimal `0..=255` (ASCII digits, no leading zero unless `"0"`, no sign); otherwise `InvalidOctet`.
5. `prefix` must be canonical decimal `0..=32` (ASCII digits, no leading zero unless `"0"`, no sign); otherwise `InvalidPrefix`.
6. Compute 32-bit big-endian `ip_u32` and mask (`0` if `prefix_len == 0`, else `!0u32 << (32 - prefix_len)`). If `ip_u32 & !mask != 0` -> `NonCanonicalHostBits`.
7. `contains([a,b,c,d])` returns `(u32::from_be_bytes(ip) & mask) == self.network` (never panics for `prefix_len == 0` or `32`).""",
        "tests": """use super::*;

#[test]
fn valid_cidrs_and_contains() {
    let c = parse_cidr("10.0.0.0/24").unwrap();
    assert!(c.contains([10, 0, 0, 1]));
    assert!(c.contains([10, 0, 0, 255]));
    assert!(!c.contains([10, 0, 1, 0]));

    let all = parse_cidr("0.0.0.0/0").unwrap();
    assert!(all.contains([255, 255, 255, 255]));

    let host = parse_cidr("192.168.1.5/32").unwrap();
    assert!(host.contains([192, 168, 1, 5]));
    assert!(!host.contains([192, 168, 1, 6]));
}

#[test]
fn errors() {
    assert_eq!(parse_cidr(""), Err(CidrError::Empty));
    assert_eq!(parse_cidr("10.0.0.0"), Err(CidrError::InvalidFormat));
    assert_eq!(parse_cidr("10.0.0/24"), Err(CidrError::InvalidFormat));
    assert_eq!(parse_cidr("10.0.0.0/24/1"), Err(CidrError::InvalidFormat));
    assert_eq!(parse_cidr("10.01.0.0/24"), Err(CidrError::InvalidOctet));
    assert_eq!(parse_cidr("256.0.0.0/8"), Err(CidrError::InvalidOctet));
    assert_eq!(parse_cidr("10.0.0.0/33"), Err(CidrError::InvalidPrefix));
    assert_eq!(parse_cidr("10.0.0.0/08"), Err(CidrError::InvalidPrefix));
    assert_eq!(parse_cidr("10.0.0.1/24"), Err(CidrError::NonCanonicalHostBits));
}
""",
        "ref": """#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv4Cidr {
    pub network: u32,
    pub prefix_len: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CidrError {
    Empty,
    InvalidFormat,
    InvalidOctet,
    InvalidPrefix,
    NonCanonicalHostBits,
}

fn mask_for(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else {
        !0u32 << (32 - u32::from(prefix_len))
    }
}

impl Ipv4Cidr {
    pub fn contains(&self, ip: [u8; 4]) -> bool {
        let mask = mask_for(self.prefix_len);
        (u32::from_be_bytes(ip) & mask) == self.network
    }
}

fn parse_u8_canonical(s: &str, max: u8) -> Option<u8> {
    let b = s.as_bytes();
    if b.is_empty() || (b.len() > 1 && b.first() == Some(&b'0')) {
        return None;
    }
    if !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let v = s.parse::<u8>().ok()?;
    (v <= max).then_some(v)
}

pub fn parse_cidr(input: &str) -> Result<Ipv4Cidr, CidrError> {
    if input.is_empty() {
        return Err(CidrError::Empty);
    }
    let Some((addr, pref)) = input.split_once('/') else {
        return Err(CidrError::InvalidFormat);
    };
    if pref.contains('/') {
        return Err(CidrError::InvalidFormat);
    }
    let mut parts = addr.split('.');
    let (Some(p0), Some(p1), Some(p2), Some(p3), None) =
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(CidrError::InvalidFormat);
    };
    let o0 = parse_u8_canonical(p0, 255).ok_or(CidrError::InvalidOctet)?;
    let o1 = parse_u8_canonical(p1, 255).ok_or(CidrError::InvalidOctet)?;
    let o2 = parse_u8_canonical(p2, 255).ok_or(CidrError::InvalidOctet)?;
    let o3 = parse_u8_canonical(p3, 255).ok_or(CidrError::InvalidOctet)?;
    let prefix_len = parse_u8_canonical(pref, 32).ok_or(CidrError::InvalidPrefix)?;

    let ip_u32 = u32::from_be_bytes([o0, o1, o2, o3]);
    let mask = mask_for(prefix_len);
    if (ip_u32 & !mask) != 0 {
        return Err(CidrError::NonCanonicalHostBits);
    }
    Ok(Ipv4Cidr {
        network: ip_u32,
        prefix_len,
    })
}
""",
    },
    {
        "task_id": "c1_03",
        "cargo_deps": "",
        "spec": """Implement a strict bounded hex-framed packet decoder with length prefix and XOR checksum.

pub enum FrameError {
    TooLarge,
    OddLength,
    InvalidHex,
    Truncated,
    TrailingBytes,
    ChecksumMismatch,
}

pub fn decode_hex_frame(hex: &str) -> Result<Vec<u8>, FrameError>

`FrameError` must derive `Debug, Clone, Copy, PartialEq, Eq`.

Wire format (after hex decoding into bytes):
- Byte 0..2: big-endian `u16` payload length `L`.
- Byte 2..2+L: payload bytes (`Vec<u8>`).
- Byte 2+L: 1-byte checksum = XOR of all bytes in `0..2+L` (the 2 length bytes and all `L` payload bytes).

Rules (in order):
1. `hex.len() > 4096` -> `TooLarge`.
2. `hex.len() % 2 != 0` -> `OddLength`.
3. Decode ASCII hex (`0-9`, `a-f`, `A-F`) into bytes; any other byte -> `InvalidHex`.
4. If decoded bytes `< 3` -> `Truncated`.
5. Read `L = u16::from_be_bytes([b0, b1]) as usize`. Total expected bytes = `2 + L + 1`.
   - If decoded bytes `< expected` -> `Truncated`.
   - If decoded bytes `> expected` -> `TrailingBytes`.
6. Compute XOR over bytes `0..2+L`; if it != last byte -> `ChecksumMismatch`.
7. Return payload slice as `Vec<u8>`.""",
        "tests": """use super::*;

fn make_frame(payload: &[u8]) -> String {
    let mut raw = Vec::new();
    let len = u16::try_from(payload.len()).unwrap();
    raw.extend_from_slice(&len.to_be_bytes());
    raw.extend_from_slice(payload);
    let cksum = raw.iter().fold(0u8, |acc, &b| acc ^ b);
    raw.push(cksum);
    raw.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn valid_frames() {
    assert_eq!(decode_hex_frame(&make_frame(&[])), Ok(vec![]));
    assert_eq!(decode_hex_frame(&make_frame(b"hello")), Ok(b"hello".to_vec()));
    assert_eq!(
        decode_hex_frame(&make_frame(b"AB").to_uppercase()),
        Ok(b"AB".to_vec())
    );
}

#[test]
fn errors() {
    assert_eq!(decode_hex_frame(&"0".repeat(4097)), Err(FrameError::TooLarge));
    assert_eq!(decode_hex_frame("000"), Err(FrameError::OddLength));
    assert_eq!(decode_hex_frame("00zz"), Err(FrameError::InvalidHex));
    assert_eq!(decode_hex_frame("0000"), Err(FrameError::Truncated));
    assert_eq!(decode_hex_frame("0002aa"), Err(FrameError::Truncated));
    assert_eq!(decode_hex_frame("000000ff"), Err(FrameError::TrailingBytes));
    assert_eq!(decode_hex_frame("000001"), Err(FrameError::ChecksumMismatch));
}
""",
        "ref": """#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    TooLarge,
    OddLength,
    InvalidHex,
    Truncated,
    TrailingBytes,
    ChecksumMismatch,
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn decode_hex_frame(hex: &str) -> Result<Vec<u8>, FrameError> {
    if hex.len() > 4096 {
        return Err(FrameError::TooLarge);
    }
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return Err(FrameError::OddLength);
    }

    let mut bytes = Vec::with_capacity(raw.len() / 2);
    let mut it = raw.iter().copied();
    while let (Some(hi), Some(lo)) = (it.next(), it.next()) {
        let h = hex_nibble(hi).ok_or(FrameError::InvalidHex)?;
        let l = hex_nibble(lo).ok_or(FrameError::InvalidHex)?;
        bytes.push((h << 4) | l);
    }

    let (Some(&b0), Some(&b1)) = (bytes.first(), bytes.get(1)) else {
        return Err(FrameError::Truncated);
    };
    if bytes.len() < 3 {
        return Err(FrameError::Truncated);
    }
    let payload_len = usize::from(u16::from_be_bytes([b0, b1]));
    let expected = payload_len.saturating_add(3);
    if bytes.len() < expected {
        return Err(FrameError::Truncated);
    }
    if bytes.len() > expected {
        return Err(FrameError::TrailingBytes);
    }

    let Some((&cksum, body)) = bytes.split_last() else {
        return Err(FrameError::Truncated);
    };
    let computed = body.iter().fold(0u8, |acc, &b| acc ^ b);
    if computed != cksum {
        return Err(FrameError::ChecksumMismatch);
    }
    Ok(body.get(2..).unwrap_or_default().to_vec())
}
""",
    },
    {
        "task_id": "c1_04",
        "cargo_deps": "",
        "spec": """Implement a strict archive-entry relative path validator (zip-slip / tar-slip defense).

pub enum EntryError { Empty, TooLong, ForbiddenByte, Absolute, Traversal, ReservedName, TooDeep }
pub fn validate_archive_entry(entry: &str) -> Result<String, EntryError>

`EntryError` must derive `Debug, Clone, Copy, PartialEq, Eq`.

Checks (strictly in order):
1. `entry.is_empty()` -> `Empty`.
2. `entry.len() > 512` bytes -> `TooLong`.
3. Any byte `< 0x20`, `0x7F`, `'\\'`, or `':'` -> `ForbiddenByte`.
4. Starts with `'/'` -> `Absolute`.
5. Split on `'/'` and check each segment left-to-right:
   - Empty segment, `"."`, or `".."` -> `Traversal`.
   - Take the stem before the first `'.'` (or full segment if no `'.'`), compare ASCII case-insensitively against Windows reserved device names: `CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9` -> `ReservedName`.
6. Total segment count `> 12` -> `TooDeep`.
7. Return normalized `entry.to_string()`.""",
        "tests": """use super::*;

#[test]
fn valid_entries() {
    assert_eq!(validate_archive_entry("src/lib.rs"), Ok("src/lib.rs".into()));
    assert_eq!(validate_archive_entry("console/aux_file.txt"), Ok("console/aux_file.txt".into()));
}

#[test]
fn errors() {
    assert_eq!(validate_archive_entry(""), Err(EntryError::Empty));
    assert_eq!(validate_archive_entry(&"a".repeat(513)), Err(EntryError::TooLong));
    assert_eq!(validate_archive_entry(r"a\b"), Err(EntryError::ForbiddenByte));
    assert_eq!(validate_archive_entry("C:foo"), Err(EntryError::ForbiddenByte));
    assert_eq!(validate_archive_entry("/etc/hosts"), Err(EntryError::Absolute));
    assert_eq!(validate_archive_entry("a/../b"), Err(EntryError::Traversal));
    assert_eq!(validate_archive_entry("a/./b"), Err(EntryError::Traversal));
    assert_eq!(validate_archive_entry("a//b"), Err(EntryError::Traversal));
    assert_eq!(validate_archive_entry("dir/con.txt"), Err(EntryError::ReservedName));
    assert_eq!(validate_archive_entry("dir/LPT9"), Err(EntryError::ReservedName));
    assert_eq!(validate_archive_entry("1/2/3/4/5/6/7/8/9/10/11/12/13"), Err(EntryError::TooDeep));
}
""",
        "ref": """#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryError {
    Empty,
    TooLong,
    ForbiddenByte,
    Absolute,
    Traversal,
    ReservedName,
    TooDeep,
}

fn is_reserved_stem(stem: &str) -> bool {
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

pub fn validate_archive_entry(entry: &str) -> Result<String, EntryError> {
    if entry.is_empty() {
        return Err(EntryError::Empty);
    }
    if entry.len() > 512 {
        return Err(EntryError::TooLong);
    }
    if entry
        .bytes()
        .any(|b| b < 0x20 || b == 0x7F || b == b'\\\\' || b == b':')
    {
        return Err(EntryError::ForbiddenByte);
    }
    if entry.starts_with('/') {
        return Err(EntryError::Absolute);
    }

    let mut depth: usize = 0;
    for seg in entry.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(EntryError::Traversal);
        }
        let stem = seg.split_once('.').map_or(seg, |(s, _)| s);
        if is_reserved_stem(stem) {
            return Err(EntryError::ReservedName);
        }
        depth += 1;
    }

    if depth > 12 {
        return Err(EntryError::TooDeep);
    }
    Ok(entry.to_string())
}
""",
    },
    {
        "task_id": "c1_05",
        "cargo_deps": "",
        "spec": """Implement a strict bounded INI section parser.

pub type IniDoc = std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>;
pub enum IniError {
    TooLarge,
    Syntax { line: usize },
    KeyOutsideSection { line: usize },
    DuplicateSection { line: usize },
    DuplicateKey { line: usize },
    TooManyEntries { line: usize },
}
pub fn parse_ini(input: &str) -> Result<IniDoc, IniError>

`IniError` must derive `Debug, Clone, Copy, PartialEq, Eq`.

Rules (in order):
1. `input.len() > 8192` bytes -> `TooLarge`.
2. Split on `'\n'` (1-indexed; single trailing `'\n'` allowed). Empty lines and lines starting with `'#'` are ignored.
3. Any non-ignored line containing `'\r'` or `'\t'` -> `Syntax { line }`.
4. Section header: starts with `'['` and ends with `']'`:
   - Inner name must be 1..=32 bytes of `[a-z0-9_-]`; otherwise `Syntax { line }`.
   - Duplicate section name -> `DuplicateSection { line }`.
5. Otherwise must be `key=value` (split on first `'='`):
   - No `'='` -> `Syntax { line }`.
   - `key` must be 1..=32 bytes of `[a-z0-9_]`; otherwise `Syntax { line }`.
   - If no section header has been seen yet -> `KeyOutsideSection { line }`.
   - Total key-value entries across all sections must not exceed 64 (65th -> `TooManyEntries { line }`, checked before duplicate key).
   - Duplicate `key` within the current section -> `DuplicateKey { line }`.
   - `value` must be `<= 128` bytes of printable ASCII `0x20..=0x7E` (empty value allowed); otherwise `Syntax { line }`.""",
        "tests": r"""use super::*;

#[test]
fn valid_ini() {
    let doc = parse_ini("# comment\n[sec_1]\na=1\nb=hello=world\n[sec-2]\nc=\n").unwrap();
    assert_eq!(doc.get("sec_1").and_then(|m| m.get("b")).map(String::as_str), Some("hello=world"));
    assert_eq!(doc.get("sec-2").and_then(|m| m.get("c")).map(String::as_str), Some(""));
}

#[test]
fn errors() {
    assert_eq!(parse_ini(&"a".repeat(8193)), Err(IniError::TooLarge));
    assert_eq!(parse_ini("a=1\n"), Err(IniError::KeyOutsideSection { line: 1 }));
    assert_eq!(parse_ini("[s]\n[s]\n"), Err(IniError::DuplicateSection { line: 2 }));
    assert_eq!(parse_ini("[s]\na=1\na=2\n"), Err(IniError::DuplicateKey { line: 3 }));
    assert_eq!(parse_ini("[Bad]\n"), Err(IniError::Syntax { line: 1 }));
    assert_eq!(parse_ini("[s]\na=1\r\n"), Err(IniError::Syntax { line: 2 }));
}
""",
        "ref": r"""use std::collections::BTreeMap;

pub type IniDoc = BTreeMap<String, BTreeMap<String, String>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IniError {
    TooLarge,
    Syntax { line: usize },
    KeyOutsideSection { line: usize },
    DuplicateSection { line: usize },
    DuplicateKey { line: usize },
    TooManyEntries { line: usize },
}

fn valid_section(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 32
        && b.iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-')
}

fn valid_key(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 32
        && b.iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

fn valid_val(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() <= 128 && b.iter().all(|&c| (0x20..=0x7E).contains(&c))
}

pub fn parse_ini(input: &str) -> Result<IniDoc, IniError> {
    if input.len() > 8192 {
        return Err(IniError::TooLarge);
    }
    let trimmed = input.strip_suffix('\n').unwrap_or(input);
    let mut doc: IniDoc = BTreeMap::new();
    let mut current: Option<String> = None;
    let mut total_entries: usize = 0;

    if !trimmed.is_empty() {
        for (idx, line_str) in trimmed.split('\n').enumerate() {
            let line = idx + 1;
            if line_str.is_empty() || line_str.starts_with('#') {
                continue;
            }
            if line_str.contains('\r') || line_str.contains('\t') {
                return Err(IniError::Syntax { line });
            }
            if let Some(inner) = line_str.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                if !valid_section(inner) {
                    return Err(IniError::Syntax { line });
                }
                if doc.contains_key(inner) {
                    return Err(IniError::DuplicateSection { line });
                }
                doc.insert(inner.to_string(), BTreeMap::new());
                current = Some(inner.to_string());
                continue;
            }
            let Some((k, v)) = line_str.split_once('=') else {
                return Err(IniError::Syntax { line });
            };
            if !valid_key(k) {
                return Err(IniError::Syntax { line });
            }
            let Some(ref sec) = current else {
                return Err(IniError::KeyOutsideSection { line });
            };
            total_entries += 1;
            if total_entries > 64 {
                return Err(IniError::TooManyEntries { line });
            }
            let Some(map) = doc.get_mut(sec) else {
                return Err(IniError::KeyOutsideSection { line });
            };
            if map.contains_key(k) {
                return Err(IniError::DuplicateKey { line });
            }
            if !valid_val(v) {
                return Err(IniError::Syntax { line });
            }
            map.insert(k.to_string(), v.to_string());
        }
    }

    Ok(doc)
}
""",
    },
    {
        "task_id": "c1_06",
        "cargo_deps": "",
        "spec": """Implement a strict bounded query-string key/value parser with percent-decoding.

pub enum QueryError { TooLarge, TooManyPairs, EmptyKey, InvalidPercent, InvalidUtf8, DuplicateKey }
pub fn parse_query(input: &str) -> Result<std::collections::BTreeMap<String, String>, QueryError>

`QueryError` must derive `Debug, Clone, Copy, PartialEq, Eq`.

Rules (in order):
1. `input.len() > 2048` bytes -> `TooLarge`.
2. Empty `input` -> `Ok(BTreeMap::new())`.
3. Split on `'&'`; if pair count `> 32` -> `TooManyPairs`.
4. For each pair left-to-right:
   - Split on first `'='` into `(raw_k, raw_v)` (if no `'='`, `raw_v = ""`).
   - Percent-decode `raw_k` (`%XX` where `XX` are ASCII hex digits; `'+'` is NOT space, keep literal `'+'`):
     - Malformed `%` (fewer than 2 chars or non-hex) -> `InvalidPercent`.
     - Invalid UTF-8 after decoding -> `InvalidUtf8`.
     - Decoded key empty -> `EmptyKey`.
   - Percent-decode `raw_v` with the same `InvalidPercent` / `InvalidUtf8` checks.
   - If decoded key already seen -> `DuplicateKey`.
5. Return `BTreeMap`.""",
        "tests": """use super::*;

#[test]
fn valid_queries() {
    assert!(parse_query("").unwrap().is_empty());
    let m = parse_query("a=1&b=hello%20world&flag&plus=a+b").unwrap();
    assert_eq!(m.get("a").map(String::as_str), Some("1"));
    assert_eq!(m.get("b").map(String::as_str), Some("hello world"));
    assert_eq!(m.get("flag").map(String::as_str), Some(""));
    assert_eq!(m.get("plus").map(String::as_str), Some("a+b"));
}

#[test]
fn errors() {
    assert_eq!(parse_query(&"a".repeat(2049)), Err(QueryError::TooLarge));
    let many = (0..33).map(|i| format!("k{i}=1")).collect::<Vec<_>>().join("&");
    assert_eq!(parse_query(&many), Err(QueryError::TooManyPairs));
    assert_eq!(parse_query("=1"), Err(QueryError::EmptyKey));
    assert_eq!(parse_query("a=%2"), Err(QueryError::InvalidPercent));
    assert_eq!(parse_query("a=%GG"), Err(QueryError::InvalidPercent));
    assert_eq!(parse_query("a=%FF"), Err(QueryError::InvalidUtf8));
    assert_eq!(parse_query("a=1&a=2"), Err(QueryError::DuplicateKey));
}
""",
        "ref": """use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryError {
    TooLarge,
    TooManyPairs,
    EmptyKey,
    InvalidPercent,
    InvalidUtf8,
    DuplicateKey,
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(s: &str) -> Result<String, QueryError> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        if b == b'%' {
            let (Some(&h), Some(&l)) = (bytes.get(i + 1), bytes.get(i + 2)) else {
                return Err(QueryError::InvalidPercent);
            };
            let hi = hex_val(h).ok_or(QueryError::InvalidPercent)?;
            let lo = hex_val(l).ok_or(QueryError::InvalidPercent)?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| QueryError::InvalidUtf8)
}

pub fn parse_query(input: &str) -> Result<BTreeMap<String, String>, QueryError> {
    if input.len() > 2048 {
        return Err(QueryError::TooLarge);
    }
    if input.is_empty() {
        return Ok(BTreeMap::new());
    }
    let pairs: Vec<&str> = input.split('&').collect();
    if pairs.len() > 32 {
        return Err(QueryError::TooManyPairs);
    }

    let mut map = BTreeMap::new();
    for pair in pairs {
        let (rk, rv) = pair.split_once('=').unwrap_or((pair, ""));
        let k = percent_decode(rk)?;
        if k.is_empty() {
            return Err(QueryError::EmptyKey);
        }
        let v = percent_decode(rv)?;
        if map.contains_key(&k) {
            return Err(QueryError::DuplicateKey);
        }
        map.insert(k, v);
    }
    Ok(map)
}
""",
    },
]


def main() -> None:
    out_jsonl = ROOT / "data" / "curriculum_stage1.jsonl"
    rows = []
    for t in STAGE_TASKS:
        tid = t["task_id"]
        # Validate ref solution locally!
        import os, re, shutil, subprocess, tempfile

        tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"curr_{tid}_"))
        try:
            (tmp / "src").mkdir()
            (tmp / "Cargo.toml").write_text(
                run_holdout.CARGO + ("[dependencies]\n" + t["cargo_deps"] if t["cargo_deps"] else "")
            )
            (tmp / "src" / "lib.rs").write_text(t["ref"] + "\n#[cfg(test)]\nmod hidden_tests;\n")
            (tmp / "src" / "hidden_tests.rs").write_text(t["tests"])
            b = subprocess.run(["cargo", "build", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")], capture_output=True, text=True, env=run_holdout.ENV)
            assert b.returncode == 0, f"{tid} build failed:\n{b.stderr}"
            c = subprocess.run(
                ["cargo", "clippy", "--lib", "--message-format=short", "--manifest-path", str(tmp / "Cargo.toml"), "--", "-W", "clippy::unwrap_used", "-W", "clippy::expect_used", "-W", "clippy::panic", "-W", "clippy::indexing_slicing"],
                capture_output=True, text=True, env=run_holdout.ENV,
            )
            assert c.returncode == 0, f"{tid} clippy failed:\n{c.stderr}"
            panics = len(re.findall(r"warning: .*(used `unwrap|used `expect|`panic`|indexing may panic|slicing may panic)", c.stderr))
            assert panics == 0, f"{tid} has {panics} panic paths:\n{c.stderr}"
            tt = subprocess.run(["cargo", "test", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")], capture_output=True, text=True, env=run_holdout.ENV)
            assert tt.returncode == 0, f"{tid} tests failed:\n{tt.stdout}\n{tt.stderr}"
            print(f"  OK {tid} (0 panic paths, clippy clean, tests pass)")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        rows.append(
            {
                "task_id": tid,
                "system": run_holdout.SYSTEM,
                "prompt": t["spec"] + run_holdout.COMMON,
                "hidden_tests": t["tests"],
                "cargo_deps": t["cargo_deps"],
            }
        )

    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"WROTE {len(rows)} tasks to {out_jsonl}")


if __name__ == "__main__":
    main()
