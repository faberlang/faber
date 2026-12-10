//! Stable section ordering and inter-section separator handling for `faber format`.
//!
//! The driver owns the language-level section reader. This module only treats complete marker
//! blocks as opaque bytes, classifies the section headings it knows, and stable-sorts known runs.
//! Unknown headings are anchors: no section crosses one, and the caller reports them.

#[derive(Debug)]
struct Block<'a> {
    marker: Option<&'a str>,
    content: &'a str,
    rank: Option<u8>,
}

/// Put recognized sections in canonical order and return headings the formatter cannot rank.
///
/// Section payloads are borrowed verbatim from the input. At every section boundary exactly one
/// empty physical line is removed from the preceding payload and reintroduced as the separator;
/// all earlier blank lines remain payload. An initial code prefix is the implicit `faber` block.
pub(super) fn canonicalize_sections(source: &str) -> (String, Vec<String>) {
    if source.starts_with("#!") {
        let shebang_end = source.find('\n').map_or(source.len(), |idx| idx + 1);
        let (rest, unknown) = canonicalize_sections_body(&source[shebang_end..]);
        let mut output = String::with_capacity(shebang_end + rest.len());
        output.push_str(&source[..shebang_end]);
        output.push_str(&rest);
        return (output, unknown);
    }
    canonicalize_sections_body(source)
}

fn canonicalize_sections_body(source: &str) -> (String, Vec<String>) {
    let markers = marker_lines(source);
    if markers.is_empty() {
        return (source.to_owned(), Vec::new());
    }

    let mut blocks = Vec::with_capacity(markers.len() + 1);
    if markers[0].0 > 0 {
        let prefix = &source[..markers[0].0];
        blocks.push(Block {
            marker: None,
            content: &source[..without_separator(source, 0, markers[0].0)],
            // EDGE: a marker-less leading program has no `+++ faber` header and `+++ toml`
            // can never follow code, so rank 0 keeps it ahead of `+++ latex explain` (rank 1)
            // rather than letting another section sort in front of it and absorb its bytes.
            rank: Some(0),
        });
        if prefix.trim().is_empty() {
            // Leading trivia before the first marker is invalid in most section forms, but it is
            // still opaque bytes here and must not be lost by a formatter helper.
            if let Some(block) = blocks.last_mut() {
                block.rank = None;
            }
        }
    }

    for (index, (start, header_end, marker)) in markers.iter().copied().enumerate() {
        let next_start = markers.get(index + 1).map_or(source.len(), |entry| entry.0);
        let content_end = if index + 1 < markers.len() {
            without_separator(source, header_end, next_start)
        } else {
            next_start
        };
        blocks.push(Block {
            marker: Some(&source[start..header_end]),
            content: &source[header_end..content_end],
            rank: section_rank(marker),
        });
    }

    let unknown = blocks
        .iter()
        .filter_map(|block| block.marker.filter(|_| block.rank.is_none()))
        .map(|marker| marker.trim_end_matches(['\r', '\n']).to_owned())
        .collect::<Vec<_>>();

    // Unknown blocks are fixed anchors. Stable sorting each known run keeps every unknown in
    // place relative to its neighbours, without moving or discarding any opaque payload.
    let mut run_start = 0;
    while run_start < blocks.len() {
        if blocks[run_start].rank.is_none() {
            run_start += 1;
            continue;
        }
        let mut run_end = run_start + 1;
        while run_end < blocks.len() && blocks[run_end].rank.is_some() {
            run_end += 1;
        }
        blocks[run_start..run_end].sort_by_key(|block| block.rank.unwrap_or(u8::MAX));
        run_start = run_end;
    }

    let mut output = String::with_capacity(source.len() + blocks.len() * 2);
    for (index, block) in blocks.iter().enumerate() {
        if index > 0 {
            if !output.ends_with('\n') {
                output.push('\n');
            }
            output.push('\n');
        }
        if let Some(marker) = block.marker {
            output.push_str(marker);
        }
        output.push_str(block.content);
    }

    (output, unknown)
}

/// Remove complete validated IR marker blocks, including those before the program.
pub(super) fn drop_ir_sections(source: &str) -> String {
    let markers = marker_lines(source);
    let mut output = String::with_capacity(source.len());
    let mut cursor = 0;
    for (index, (start, _, marker)) in markers.iter().copied().enumerate() {
        if radix::module::driver::SexpIrKind::parse_marker(marker).is_some() {
            output.push_str(&source[cursor..start]);
            cursor = markers.get(index + 1).map_or(source.len(), |entry| entry.0);
        }
    }
    output.push_str(&source[cursor..]);
    output
}

/// Byte ranges for physical lines beginning with the section delimiter.
fn marker_lines(source: &str) -> Vec<(usize, usize, &str)> {
    let mut markers = Vec::new();
    let mut start = 0;
    for line in source.split_inclusive('\n') {
        let end = start + line.len();
        let text = line.strip_suffix('\n').unwrap_or(line);
        let text = text.strip_suffix('\r').unwrap_or(text);
        if text.starts_with("+++") {
            markers.push((start, end, text));
        }
        start = end;
    }
    markers
}

/// Rank a section by its canonical category; stream format intentionally does not affect rank.
fn section_rank(marker: &str) -> Option<u8> {
    if let Some((kind, _)) = radix::module::driver::SexpIrKind::parse_marker(marker) {
        return Some(match kind {
            radix::module::driver::SexpIrKind::Hir => 7,
            radix::module::driver::SexpIrKind::Mir => 8,
            radix::module::driver::SexpIrKind::Kir => 9,
        });
    }
    if let Some((kind, _)) = radix::module::driver::LeanSectionKind::parse_marker(marker) {
        return Some(match kind {
            radix::module::driver::LeanSectionKind::Model => 10,
            radix::module::driver::LeanSectionKind::Proof => 11,
        });
    }
    let marker = marker.strip_prefix("+++ ")?;
    match marker {
        "toml" => Some(0),
        "latex explain" => Some(1),
        "faber" => Some(2),
        "faber test" => Some(3),
        _ => {
            let mut words = marker.split(' ');
            let format = words.next()?;
            let stream = words.next()?;
            let stream_rank = match stream {
                "stdin" => 0,
                "stdout" => 1,
                "stderr" => 2,
                _ => return None,
            };
            let valid_format = (matches!(format, "text" | "json" | "jsonl")
                && words.next().is_none())
                || (format == "base64"
                    && words
                        .next()
                        .is_some_and(|digest| digest.starts_with("sha256:"))
                    && words.next().is_none());
            valid_format.then_some(4 + stream_rank)
        }
    }
}

/// End offset after removing the newline that terminates the empty separator line, if present.
fn without_separator(source: &str, start: usize, end: usize) -> usize {
    let ending_len = if source[start..end].ends_with("\r\n") {
        2
    } else if source[start..end].ends_with('\n') {
        1
    } else {
        return end;
    };
    let ending_start = end - ending_len;
    let preceding_line_start = source[start..ending_start]
        .rfind('\n')
        .map_or(start, |offset| start + offset + 1);
    let preceding_line = source[preceding_line_start..ending_start]
        .strip_suffix('\r')
        .unwrap_or(&source[preceding_line_start..ending_start]);
    if preceding_line.is_empty() {
        ending_start
    } else {
        end
    }
}

#[cfg(test)]
#[path = "format_sections_test.rs"]
mod tests;
