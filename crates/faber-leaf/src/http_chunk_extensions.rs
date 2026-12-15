//! Validation of request chunk extensions before a transport can be reused.

fn token(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

fn whitespace(bytes: &[u8], pos: &mut usize) {
    while matches!(bytes.get(*pos), Some(b' ' | b'\t')) {
        *pos += 1;
    }
}

/// Validate the extension grammar without interpreting extension values.
pub(super) fn valid_chunk_extensions(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut pos = bytes.iter().position(|b| *b == b';').unwrap_or(bytes.len());
    while pos < bytes.len() {
        if bytes[pos] != b';' {
            return false;
        }
        pos += 1;
        whitespace(bytes, &mut pos);
        let start = pos;
        while bytes.get(pos).is_some_and(|b| token(*b)) {
            pos += 1;
        }
        if pos == start {
            return false;
        }
        whitespace(bytes, &mut pos);
        if bytes.get(pos) == Some(&b'=') {
            pos += 1;
            whitespace(bytes, &mut pos);
            if bytes.get(pos) == Some(&b'"') {
                pos += 1;
                loop {
                    match bytes.get(pos).copied() {
                        Some(b'"') => {
                            pos += 1;
                            break;
                        }
                        Some(b'\\') => {
                            pos += 1;
                            match bytes.get(pos).copied() {
                                Some(b'\t' | b' ' | 0x21..=0x7e | 0x80..=0xff) => pos += 1,
                                _ => return false,
                            }
                        }
                        Some(b'\t' | b' ' | 0x21 | 0x23..=0x5b | 0x5d..=0x7e | 0x80..=0xff) => {
                            pos += 1
                        }
                        _ => return false,
                    }
                }
            } else {
                let start = pos;
                while bytes.get(pos).is_some_and(|b| token(*b)) {
                    pos += 1;
                }
                if pos == start {
                    return false;
                }
            }
            whitespace(bytes, &mut pos);
        }
        if pos < bytes.len() && bytes[pos] != b';' {
            return false;
        }
    }
    true
}
