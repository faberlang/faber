use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::bfab::{
    BfabErrorKind, BfabLimits, BfabValue, FORMAT_VERSION, HEADER_SIZE, SECTION_FLAG_ITEM_INDEX,
    SectionSpec, SexpSectionSpec, TOC_ENTRY_SIZE, decode_container, decode_item_at,
    decode_section_by_name, decode_sexp_container, decode_sexp_item_at,
    decode_sexp_section_by_name, decode_sleb128, decode_uleb128, encode_container,
    encode_container_with_limits, encode_sexp_container, encode_sleb128, encode_uleb128,
    guard_text_signing_v1,
};
use crate::sexp::{self, Sexp};
use handroll::json::{self, JsonValue};
use handroll::sha256::{Sha256, sha256, sha256_hex};

fn vectors_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/design/bfab-v1-vectors")
}

fn json_obj(val: &JsonValue) -> &BTreeMap<String, JsonValue> {
    let JsonValue::Object(map) = val else {
        panic!("expected JSON object, got {val:?}");
    };
    map
}

fn json_arr(val: &JsonValue) -> &[JsonValue] {
    let JsonValue::Array(items) = val else {
        panic!("expected JSON array, got {val:?}");
    };
    items
}

fn json_str(val: &JsonValue) -> &str {
    let JsonValue::String(s) = val else {
        panic!("expected JSON string, got {val:?}");
    };
    s
}

fn json_bool(val: &JsonValue) -> bool {
    let JsonValue::Bool(b) = val else {
        panic!("expected JSON bool, got {val:?}");
    };
    *b
}

fn json_u64(val: &JsonValue) -> u64 {
    let JsonValue::Number(d) = val else {
        panic!("expected JSON number, got {val:?}");
    };
    let text = d.to_string();
    if text == "0" {
        return 0;
    }
    let (digits, exp_str) = text.split_once('e').expect("canonical scientific form");
    let exp = exp_str
        .parse::<u32>()
        .expect("non-negative integer exponent");
    let base = digits.parse::<u64>().expect("valid u64 digits");
    let scale = 10_u64.checked_pow(exp).expect("scale fits u64");
    base.checked_mul(scale).expect("scaled integer fits u64")
}

fn json_u32(val: &JsonValue) -> u32 {
    u32::try_from(json_u64(val)).expect("valid u32")
}

fn json_to_bfab(val: &JsonValue) -> BfabValue {
    let map = json_obj(val);
    match json_str(&map["kind"]) {
        "list" => {
            let items = json_arr(&map["items"]).iter().map(json_to_bfab).collect();
            BfabValue::List(items)
        }
        "sym" => BfabValue::Symbol(json_str(&map["value"]).to_owned()),
        "qsym" => BfabValue::QuotedSym(json_str(&map["value"]).to_owned()),
        "str" => BfabValue::Str(json_str(&map["value"]).to_owned()),
        "uint" => BfabValue::Uint(json_str(&map["value"]).parse::<u64>().expect("uint")),
        "int" => BfabValue::Int(json_str(&map["value"]).parse::<i128>().expect("int")),
        "float" => {
            let hex = json_str(&map["bits_hex"])
                .strip_prefix("0x")
                .expect("0x prefix");
            let bits = u64::from_str_radix(hex, 16).expect("hex bits");
            BfabValue::Float64(bits)
        }
        "bool" => BfabValue::Bool(json_bool(&map["value"])),
        "sbool" => BfabValue::ShortBool(json_bool(&map["value"])),
        "nil" => BfabValue::Nil,
        other => panic!("unknown manifest value kind: {other}"),
    }
}

fn materialize_root(section: &BTreeMap<String, JsonValue>) -> BfabValue {
    if let Some(root) = section.get("root") {
        return json_to_bfab(root);
    }
    let shape = json_obj(&section["root_shape"]);
    assert_eq!(json_str(&shape["kind"]), "nested_unary");
    let depth = usize::try_from(json_u64(&shape["depth"])).expect("depth usize");
    let mut node = json_to_bfab(&shape["leaf"]);
    for _ in 0..depth {
        node = BfabValue::List(vec![node]);
    }
    node
}

fn rewrite_header_digest(buf: &mut [u8]) {
    let section_count = u32::from_le_bytes(buf[8..12].try_into().expect("section_count")) as usize;
    let toc_end = HEADER_SIZE + section_count * TOC_ENTRY_SIZE;
    let mut hasher = Sha256::new();
    hasher.update(&buf[0..24]);
    hasher.update(&buf[HEADER_SIZE..toc_end]);
    let digest = hasher.finalize();
    buf[24..56].copy_from_slice(&digest);
}

fn build_single_section_raw(encoding_flags: u32, payload: &[u8]) -> Vec<u8> {
    let toc_end = HEADER_SIZE + TOC_ENTRY_SIZE;
    let file_len = (toc_end + payload.len()) as u64;
    let mut buf = Vec::with_capacity(toc_end + payload.len());
    buf.extend_from_slice(b"BFAB");
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf.extend_from_slice(&1_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&file_len.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 32]); // header digest placeholder

    // TOC entry for "hir"
    buf.push(3);
    let mut name = [0_u8; 15];
    name[..3].copy_from_slice(b"hir");
    buf.extend_from_slice(&name);
    buf.extend_from_slice(&168_u32.to_le_bytes());
    buf.extend_from_slice(&encoding_flags.to_le_bytes());
    buf.extend_from_slice(&(toc_end as u64).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&sha256(payload));
    buf.extend_from_slice(payload);

    rewrite_header_digest(&mut buf);
    buf
}

fn build_section_payload(strings: &[&str], token_stream: &[u8], item_index: &[u32]) -> Vec<u8> {
    let mut str_offsets = vec![0_u32];
    let mut str_data = Vec::new();
    for s in strings {
        str_data.extend_from_slice(s.as_bytes());
        str_offsets.push(u32::try_from(str_data.len()).expect("str_data len"));
    }
    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(strings.len()).expect("S").to_le_bytes());
    out.extend_from_slice(&u32::try_from(str_data.len()).expect("B").to_le_bytes());
    out.extend_from_slice(&u32::try_from(token_stream.len()).expect("T").to_le_bytes());
    out.extend_from_slice(&u32::try_from(item_index.len()).expect("I").to_le_bytes());
    for off in str_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&str_data);
    out.extend_from_slice(token_stream);
    for idx in item_index {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    out
}

fn sexp_bits_eq(a: &Sexp, b: &Sexp) -> bool {
    match (a, b) {
        (Sexp::List(xs), Sexp::List(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| sexp_bits_eq(x, y))
        }
        (Sexp::Symbol(x), Sexp::Symbol(y)) | (Sexp::Str(x), Sexp::Str(y)) => x == y,
        (Sexp::Uint(x), Sexp::Uint(y)) => x == y,
        (Sexp::Int(x), Sexp::Int(y)) => x == y,
        (Sexp::Float(x), Sexp::Float(y)) => x.to_bits() == y.to_bits(),
        (Sexp::Bool(x), Sexp::Bool(y)) | (Sexp::ShortBool(x), Sexp::ShortBool(y)) => x == y,
        (Sexp::Nil, Sexp::Nil) => true,
        _ => false,
    }
}

#[test]
fn bfab_golden_vectors_all_63_match_manifest_and_reencode_identically() {
    let dir = vectors_dir();
    let manifest_text =
        std::fs::read_to_string(dir.join("manifest.json")).expect("read manifest.json");
    let manifest = json::parse(&manifest_text).expect("parse manifest.json");
    let manifest_obj = json_obj(&manifest);
    assert_eq!(json_u64(&manifest_obj["format_version"]), 1);

    let vectors = json_arr(&manifest_obj["vectors"]);
    assert_eq!(
        vectors.len(),
        63,
        "expected 7 valid + 56 invalid H2 vectors"
    );

    let limits = BfabLimits::default();
    let mut valid_count = 0_usize;
    let mut invalid_count = 0_usize;

    for vec_val in vectors {
        let entry = json_obj(vec_val);
        let name = json_str(&entry["name"]);
        let file = json_str(&entry["file"]);
        let expect = json_str(&entry["expect"]);
        let expected_len = usize::try_from(json_u64(&entry["byte_len"])).expect("byte_len");
        let expected_sha = json_str(&entry["sha256"]);

        let bytes = std::fs::read(dir.join(file)).expect("read golden vector file");
        assert_eq!(bytes.len(), expected_len, "{name}: byte_len mismatch");
        assert_eq!(sha256_hex(&bytes), expected_sha, "{name}: sha256 mismatch");

        match expect {
            "valid" => {
                valid_count += 1;
                let decoded = decode_container(&bytes, &limits)
                    .unwrap_or_else(|e| panic!("{name}: expected valid, got {e}"));
                assert_eq!(decoded.format_version, FORMAT_VERSION, "{name}");

                let expected_sections = json_arr(&entry["sections"]);
                assert_eq!(decoded.sections.len(), expected_sections.len(), "{name}");

                let mut owned_roots: Vec<(String, u32, bool, BfabValue)> = Vec::new();
                for (sec_dec, sec_json) in decoded.sections.iter().zip(expected_sections) {
                    let s = json_obj(sec_json);
                    let sname = json_str(&s["name"]);
                    let schema = json_u32(&s["tier_schema_version"]);
                    let flags = json_u32(&s["encoding_flags"]);
                    let expected_strings: Vec<String> = json_arr(&s["string_table"])
                        .iter()
                        .map(|v| json_str(v).to_owned())
                        .collect();
                    let expected_index: Vec<u32> =
                        json_arr(&s["item_index"]).iter().map(json_u32).collect();
                    let expected_root = materialize_root(s);

                    assert_eq!(sec_dec.entry.name, sname, "{name}");
                    assert_eq!(sec_dec.entry.tier_schema_version, schema, "{name}");
                    assert_eq!(sec_dec.entry.encoding_flags, flags, "{name}");
                    assert_eq!(sec_dec.strings, expected_strings, "{name}");
                    assert_eq!(sec_dec.item_index, expected_index, "{name}");
                    assert_eq!(sec_dec.root, expected_root, "{name}: root mismatch");

                    // Also verify single-section binary-search lookup matches.
                    let sought = decode_section_by_name(&bytes, sname, &limits)
                        .unwrap_or_else(|e| panic!("{name}/{sname}: seek failed: {e}"))
                        .unwrap_or_else(|| panic!("{name}/{sname}: seek returned None"));
                    assert_eq!(&sought, sec_dec, "{name}/{sname}: sought != full");

                    owned_roots.push((
                        sname.to_owned(),
                        schema,
                        (flags & SECTION_FLAG_ITEM_INDEX) != 0,
                        expected_root,
                    ));
                }

                // Re-encode and verify byte-for-byte identity with the committed golden vector.
                let specs: Vec<SectionSpec<'_>> = owned_roots
                    .iter()
                    .map(|(sname, schema, has_idx, root)| SectionSpec {
                        name: sname,
                        tier_schema_version: *schema,
                        include_item_index: *has_idx,
                        root,
                    })
                    .collect();
                let reencoded = encode_container(&specs)
                    .unwrap_or_else(|e| panic!("{name}: re-encode failed: {e}"));
                assert_eq!(reencoded, bytes, "{name}: re-encoded bytes differ");
            }
            "error" => {
                invalid_count += 1;
                let scope = json_str(&entry["scope"]);
                let expected_kind = json_str(&entry["error_kind"]);
                if scope == "signing" {
                    let sign_err = guard_text_signing_v1(&bytes)
                        .expect_err("signing guard must refuse BFAB bytes");
                    assert_eq!(sign_err.kind.as_str(), expected_kind, "{name}: sign guard");
                    let container_expected = json_str(&entry["container_error_kind"]);
                    let dec_err = decode_container(&bytes, &limits)
                        .expect_err("raw decoder must refuse signed trailer");
                    assert_eq!(
                        dec_err.kind.as_str(),
                        container_expected,
                        "{name}: container err"
                    );
                } else {
                    let err = decode_container(&bytes, &limits)
                        .expect_err(&format!("{name}: expected error {expected_kind}"));
                    assert_eq!(
                        err.kind.as_str(),
                        expected_kind,
                        "{name}: wrong error kind ({err})"
                    );
                }
            }
            other => panic!("unexpected manifest expect value: {other}"),
        }
    }

    assert_eq!(valid_count, 7);
    assert_eq!(invalid_count, 56);
}

#[test]
fn bfab_direct_sexp_round_trip_preserves_exact_atoms_and_bits() {
    let mut deep = Sexp::Nil;
    for _ in 0..1024 {
        deep = Sexp::List(vec![deep]);
    }
    let rich = Sexp::List(vec![
        Sexp::Symbol("root".to_owned()),
        Sexp::Symbol("1".to_owned()),
        Sexp::Symbol("+1".to_owned()),
        Sexp::Symbol("+++".to_owned()),
        Sexp::Symbol("with space".to_owned()),
        Sexp::Symbol("a\nb\0c".to_owned()),
        Sexp::Symbol("".to_owned()),
        Sexp::Str("1".to_owned()),
        Sexp::Str("line1\nline2\r\t\"\\\0λ🚀".to_owned()),
        Sexp::Uint(0),
        Sexp::Uint(15),
        Sexp::Uint(16),
        Sexp::Uint(16_383),
        Sexp::Uint(16_384),
        Sexp::Uint(u64::MAX),
        Sexp::Int(0),
        Sexp::Int(1),
        Sexp::Int(-1),
        Sexp::Int(i128::MAX),
        Sexp::Int(i128::MIN),
        Sexp::Float(f64::from_bits(0x0000_0000_0000_0000)), // +0.0
        Sexp::Float(f64::from_bits(0x8000_0000_0000_0000)), // -0.0
        Sexp::Float(f64::from_bits(0x7FF0_0000_0000_0000)), // +inf
        Sexp::Float(f64::from_bits(0xFFF0_0000_0000_0000)), // -inf
        Sexp::Float(f64::from_bits(0x7FF8_0000_0000_0000)), // canonical quiet NaN
        Sexp::Float(f64::from_bits(0xFFF8_0123_4567_89AB)), // negative quiet NaN payload
        Sexp::Float(f64::from_bits(0x7FF0_0000_0000_0042)), // signaling NaN payload
        Sexp::Bool(true),
        Sexp::Bool(false),
        Sexp::ShortBool(true),
        Sexp::ShortBool(false),
        Sexp::Nil,
    ]);

    let encoded = encode_sexp_container(&[
        SexpSectionSpec {
            name: "deep",
            tier_schema_version: 1,
            include_item_index: false,
            root: &deep,
        },
        SexpSectionSpec {
            name: "hir",
            tier_schema_version: 168,
            include_item_index: true,
            root: &rich,
        },
    ])
    .expect("encode sexp container");

    let decoded = decode_sexp_container(&encoded, &BfabLimits::default()).expect("decode sexp");
    assert_eq!(decoded.sections.len(), 2);
    assert!(sexp_bits_eq(&decoded.sections[0].root, &deep));
    assert!(sexp_bits_eq(&decoded.sections[1].root, &rich));

    // Also verify text -> Sexp -> BFAB -> Sexp -> text round-trip.
    let printed = decoded.sections[1].root.to_string_compact();
    let reparsed = sexp::parse(&printed).expect("reparse printed sexp");
    assert!(sexp_bits_eq(&reparsed, &rich));

    // Also verify BfabValue <-> Sexp conversion round-trips bit-for-bit.
    let as_bfab = BfabValue::from_sexp(&rich);
    assert!(sexp_bits_eq(&as_bfab.to_sexp(), &rich));

    // Verify single-section binary-search lookup into Sexp matches full decode.
    let sought_hir = decode_sexp_section_by_name(&encoded, "hir", &BfabLimits::default())
        .expect("seek sexp ok")
        .expect("hir found");
    assert!(sexp_bits_eq(&sought_hir.root, &rich));

    // Verify direct ITEM_INDEX seek returns exact Sexp subtrees.
    let first_child = decode_sexp_item_at(&encoded, "hir", 0, &BfabLimits::default())
        .expect("seek ok")
        .expect("section found");
    assert!(sexp_bits_eq(&first_child, &Sexp::Symbol("root".to_owned())));
    let neg_zero = decode_sexp_item_at(&encoded, "hir", 21, &BfabLimits::default())
        .expect("seek ok")
        .expect("section found");
    assert!(sexp_bits_eq(
        &neg_zero,
        &Sexp::Float(f64::from_bits(0x8000_0000_0000_0000))
    ));
}

#[test]
fn bfab_single_section_lookup_and_item_index_seek_are_selective() {
    let dir = vectors_dir();
    let mut bytes = std::fs::read(dir.join("valid-multisection-index.bfab"))
        .expect("read valid-multisection-index.bfab");
    let limits = BfabLimits::default();

    // Missing section returns Ok(None).
    assert_eq!(
        decode_section_by_name(&bytes, "mir", &limits).expect("missing lookup"),
        None
    );
    assert_eq!(
        decode_item_at(&bytes, "mir", 0, &limits).expect("missing section seek"),
        None
    );

    // Direct ITEM_INDEX seek on "hir" returns expected depth-1/depth-2 nodes.
    let full_hir = decode_section_by_name(&bytes, "hir", &limits)
        .expect("hir lookup")
        .expect("hir exists");
    assert!(!full_hir.item_index.is_empty());
    let sought_item_0 = decode_item_at(&bytes, "hir", 0, &limits)
        .expect("seek item 0")
        .expect("hir exists");
    assert_eq!(sought_item_0, BfabValue::Symbol("hir".to_owned()));
    let sought_item_2 = decode_item_at(&bytes, "hir", 2, &limits)
        .expect("seek item 2")
        .expect("hir exists");
    assert_eq!(sought_item_2, BfabValue::Symbol("fn".to_owned()));

    // Out-of-range item index and unindexed section return InvalidItemIndex.
    assert_eq!(
        decode_item_at(&bytes, "hir", full_hir.item_index.len(), &limits)
            .expect_err("oob item pos")
            .kind,
        BfabErrorKind::InvalidItemIndex
    );
    assert_eq!(
        decode_item_at(&bytes, "air", 0, &limits)
            .expect_err("unindexed section")
            .kind,
        BfabErrorKind::InvalidItemIndex
    );

    // Flip the final byte (inside "lir" section); seeking "hir" must still succeed!
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    let hir_after_corrupt = decode_section_by_name(&bytes, "hir", &limits)
        .expect("hir unaffected by lir corruption")
        .expect("hir present");
    assert_eq!(hir_after_corrupt, full_hir);
    assert_eq!(
        decode_section_by_name(&bytes, "lir", &limits)
            .expect_err("corrupted lir fails")
            .kind,
        BfabErrorKind::ChecksumMismatch
    );
}

#[test]
fn bfab_unaligned_section_offsets_decode_cleanly() {
    // First section payload has odd byte length (21 bytes: 16 header + 4 offset + 1 Nil byte).
    let odd_root = BfabValue::Nil;
    let second_root = BfabValue::List(vec![
        BfabValue::Symbol("unaligned".to_owned()),
        BfabValue::Float64(0xFFF8_DEAD_BEEF_CAFE),
        BfabValue::Uint(u64::MAX),
        BfabValue::Int(i128::MIN),
    ]);
    let bytes = encode_container(&[
        SectionSpec {
            name: "air",
            tier_schema_version: 1,
            include_item_index: false,
            root: &odd_root,
        },
        SectionSpec {
            name: "hir",
            tier_schema_version: 168,
            include_item_index: true,
            root: &second_root,
        },
    ])
    .expect("encode");

    let decoded = decode_container(&bytes, &BfabLimits::default()).expect("decode");
    assert_eq!(
        decoded.sections[1].entry.byte_offset % 2,
        1,
        "second section must start at an odd offset to exercise unaligned LE reads"
    );
    assert_eq!(decoded.sections[0].root, odd_root);
    assert_eq!(decoded.sections[1].root, second_root);
    let sought = decode_item_at(&bytes, "hir", 1, &BfabLimits::default())
        .expect("seek")
        .expect("present");
    assert_eq!(sought, BfabValue::Float64(0xFFF8_DEAD_BEEF_CAFE));
}

#[test]
fn bfab_truncation_at_every_byte_boundary_fails_bounded_without_panics() {
    let dir = vectors_dir();
    let limits = BfabLimits::default();
    for file in [
        "valid-minimal-nil.bfab",
        "valid-all-atoms.bfab",
        "valid-multisection-index.bfab",
    ] {
        let full = std::fs::read(dir.join(file)).expect("read vector");
        for cut in 0..full.len() {
            let err = decode_container(&full[..cut], &limits)
                .expect_err(&format!("{file} truncated at {cut} must fail"));
            assert_eq!(
                err.kind,
                BfabErrorKind::TruncatedInput,
                "{file} truncated at {cut}: unexpected {err}"
            );
        }
    }
}

#[test]
fn bfab_custom_limits_malicious_counts_and_noncanonical_opcodes() {
    // Tight limits on decode.
    let dir = vectors_dir();
    let all_atoms = std::fs::read(dir.join("valid-all-atoms.bfab")).expect("read all-atoms");

    let tight_file = BfabLimits {
        max_file_bytes: 100,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&all_atoms, &tight_file)
            .expect_err("file limit")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    let tight_strings = BfabLimits {
        max_strings: 10,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&all_atoms, &tight_strings)
            .expect_err("strings limit")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    let tight_string_bytes = BfabLimits {
        max_string_bytes: 10,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&all_atoms, &tight_string_bytes)
            .expect_err("string bytes limit")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    let tight_arity = BfabLimits {
        max_list_arity: 5,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&all_atoms, &tight_arity)
            .expect_err("arity limit")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    let tight_nodes = BfabLimits {
        max_nodes: 5,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&all_atoms, &tight_nodes)
            .expect_err("nodes limit")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    let tight_depth = BfabLimits {
        max_depth: 1,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&all_atoms, &tight_depth)
            .expect_err("depth limit")
            .kind,
        BfabErrorKind::ExcessiveDepth
    );

    let multi = std::fs::read(dir.join("valid-multisection-index.bfab")).expect("read multi");
    let tight_sections = BfabLimits {
        max_sections: 2,
        ..BfabLimits::default()
    };
    assert_eq!(
        decode_container(&multi, &tight_sections)
            .expect_err("sections limit")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    // Malicious header with u32::MAX section_count and u64::MAX file_length (zero allocation).
    let mut bomb = vec![0_u8; HEADER_SIZE];
    bomb[0..4].copy_from_slice(b"BFAB");
    bomb[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    bomb[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    bomb[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        decode_container(&bomb, &BfabLimits::default())
            .expect_err("bomb header")
            .kind,
        BfabErrorKind::LimitExceeded
    );

    // Malicious ListVarint(1_048_576) with zero remaining bytes fails ChildBoundsExceeded.
    let mut bomb_ts = vec![0xF0];
    encode_uleb128(1_048_576, &mut bomb_ts);
    let bomb_container = build_single_section_raw(0, &build_section_payload(&[], &bomb_ts, &[]));
    assert_eq!(
        decode_container(&bomb_container, &BfabLimits::default())
            .expect_err("child bomb")
            .kind,
        BfabErrorKind::ChildBoundsExceeded
    );

    // Non-canonical opcode choices (UintVarint(5), SymVarint(0)) MUST decode cleanly per spec §6.3.
    let noncanon_payload = build_section_payload(&["ok"], &[0x02, 0xF4, 0x05, 0xF1, 0x00], &[]);
    let noncanon = build_single_section_raw(0, &noncanon_payload);
    let decoded =
        decode_container(&noncanon, &BfabLimits::default()).expect("non-canon opcodes ok");
    assert_eq!(
        decoded.sections[0].root,
        BfabValue::List(vec![BfabValue::Uint(5), BfabValue::Symbol("ok".to_owned())])
    );

    // Encoder rejects empty section list, invalid names, duplicate names, and limit violations.
    assert_eq!(
        encode_container(&[]).expect_err("empty").kind,
        BfabErrorKind::InvalidHeader
    );
    assert_eq!(
        encode_container(&[SectionSpec {
            name: "BAD",
            tier_schema_version: 1,
            include_item_index: false,
            root: &BfabValue::Nil,
        }])
        .expect_err("bad name")
        .kind,
        BfabErrorKind::InvalidHeader
    );
    assert_eq!(
        encode_container(&[
            SectionSpec {
                name: "hir",
                tier_schema_version: 168,
                include_item_index: false,
                root: &BfabValue::Nil,
            },
            SectionSpec {
                name: "hir",
                tier_schema_version: 168,
                include_item_index: false,
                root: &BfabValue::Nil,
            },
        ])
        .expect_err("dup")
        .kind,
        BfabErrorKind::DuplicateSection
    );
    assert_eq!(
        encode_container_with_limits(
            &[SectionSpec {
                name: "hir",
                tier_schema_version: 168,
                include_item_index: false,
                root: &BfabValue::List(vec![BfabValue::List(vec![BfabValue::Nil])]),
            }],
            &tight_depth,
        )
        .expect_err("encode depth")
        .kind,
        BfabErrorKind::ExcessiveDepth
    );
}

#[test]
fn bfab_leb128_boundaries_and_signing_guard() {
    for val in [
        0_u64,
        1,
        127,
        128,
        16_383,
        16_384,
        u64::from(u32::MAX),
        u64::MAX,
    ] {
        let mut buf = Vec::new();
        encode_uleb128(val, &mut buf);
        let mut pos = 0;
        let out = decode_uleb128(&buf, &mut pos).expect("decode uleb128");
        assert_eq!(out, val);
        assert_eq!(pos, buf.len());
    }
    for val in [
        0_i128,
        1,
        -1,
        63,
        64,
        -64,
        -65,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        1_i128 << 64,
        i128::MAX,
        i128::MIN,
    ] {
        let mut buf = Vec::new();
        encode_sleb128(val, &mut buf);
        let mut pos = 0;
        let out = decode_sleb128(&buf, &mut pos).expect("decode sleb128");
        assert_eq!(out, val);
        assert_eq!(pos, buf.len());
    }

    // Normal UTF-8 .fab text passes the text v1 signing guard.
    assert!(guard_text_signing_v1(b"+++ hir\n(artifact)\n").is_ok());
    assert!(guard_text_signing_v1(b"").is_ok());
    assert_eq!(
        guard_text_signing_v1(b"BFAB\x01\x00")
            .expect_err("bfab")
            .kind,
        BfabErrorKind::SignedBinaryForbidden
    );
}

#[test]
fn bfab_exact_header_toc_payload_and_sha256_framing_golden() {
    let tree = sexp::parse("(hir (format 2 0) (requires (rational-v1)) (module (name \"app\")))")
        .expect("parse hir tree");
    let bfab_tree = BfabValue::from_sexp(&tree);

    let via_sexp = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: 2,
        include_item_index: true,
        root: &tree,
    }])
    .expect("encode sexp");
    let via_bfab = encode_container(&[SectionSpec {
        name: "hir",
        tier_schema_version: 2,
        include_item_index: true,
        root: &bfab_tree,
    }])
    .expect("encode bfab");
    assert_eq!(via_sexp, via_bfab);

    let toc_end = HEADER_SIZE + TOC_ENTRY_SIZE;
    let payload = &via_sexp[toc_end..];
    assert_eq!(via_sexp.len(), 277);
    assert_eq!(&via_sexp[0..4], b"BFAB");
    assert_eq!(&via_sexp[4..6], &1_u16.to_le_bytes());
    assert_eq!(&via_sexp[6..8], &0_u16.to_le_bytes());
    assert_eq!(&via_sexp[8..12], &1_u32.to_le_bytes());
    assert_eq!(&via_sexp[12..16], &0_u32.to_le_bytes());
    assert_eq!(&via_sexp[16..24], &277_u64.to_le_bytes());

    let mut header_hasher = Sha256::new();
    header_hasher.update(&via_sexp[0..24]);
    header_hasher.update(&via_sexp[HEADER_SIZE..toc_end]);
    assert_eq!(&via_sexp[24..56], &header_hasher.finalize());

    assert_eq!(via_sexp[56], 3);
    assert_eq!(&via_sexp[57..72], b"hir\0\0\0\0\0\0\0\0\0\0\0\0");
    assert_eq!(&via_sexp[72..76], &2_u32.to_le_bytes());
    assert_eq!(&via_sexp[76..80], &SECTION_FLAG_ITEM_INDEX.to_le_bytes());
    assert_eq!(&via_sexp[80..88], &(toc_end as u64).to_le_bytes());
    assert_eq!(&via_sexp[88..96], &(payload.len() as u64).to_le_bytes());
    assert_eq!(&via_sexp[96..128], &sha256(payload));

    // Exact section header, Group 1/2 string table, token stream, and item_index bytes.
    assert_eq!(&payload[0..4], &7_u32.to_le_bytes());
    assert_eq!(&payload[4..8], &41_u32.to_le_bytes());
    assert_eq!(&payload[8..12], &16_u32.to_le_bytes());
    assert_eq!(&payload[12..16], &11_u32.to_le_bytes());
    let expected_offsets: Vec<u8> = [0_u32, 6, 9, 15, 19, 30, 38, 41]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(&payload[16..48], expected_offsets.as_slice());
    assert_eq!(
        &payload[48..89],
        b"formathirmodulenamerational-v1requiresapp"
    );
    assert_eq!(
        &payload[89..105],
        &[
            0x04, 0x71, 0x03, 0x70, 0x22, 0x20, 0x02, 0x75, 0x01, 0x74, 0x02, 0x72, 0x02, 0x73,
            0xF3, 0x06,
        ]
    );
    let expected_index: Vec<u8> = [1_u32, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(&payload[105..149], expected_index.as_slice());

    // Tampering with header/TOC (tier_schema_version), header_toc_sha256, or payload fails SHA-256.
    let limits = BfabLimits::default();
    for offset in [24_usize, 72] {
        let mut bad_toc = via_sexp.clone();
        bad_toc[offset] ^= 0x01;
        assert_eq!(
            decode_container(&bad_toc, &limits)
                .expect_err("header/toc sha256")
                .kind,
            BfabErrorKind::ChecksumMismatch
        );
        assert_eq!(
            decode_section_by_name(&bad_toc, "hir", &limits)
                .expect_err("seek header/toc sha256")
                .kind,
            BfabErrorKind::ChecksumMismatch
        );
        assert_eq!(
            decode_item_at(&bad_toc, "hir", 0, &limits)
                .expect_err("item seek header/toc sha256")
                .kind,
            BfabErrorKind::ChecksumMismatch
        );
    }

    let mut bad_payload = via_sexp.clone();
    let last = bad_payload.len() - 1;
    bad_payload[last] ^= 0x01;
    for err in [
        decode_container(&bad_payload, &limits).expect_err("payload sha256"),
        decode_section_by_name(&bad_payload, "hir", &limits).expect_err("seek payload sha256"),
        decode_item_at(&bad_payload, "hir", 0, &limits).expect_err("item payload sha256"),
    ] {
        assert_eq!(err.kind, BfabErrorKind::ChecksumMismatch);
    }
}

#[test]
fn bfab_format2_hir_item_index_preorder_positions_and_edge_cases() {
    let tree = sexp::parse(
        "(hir (format 2 0) (requires (rational-v1 alpha-v2)) (source (path \"main.fab\")) (module (items (fn main))))",
    )
    .expect("parse format 2 hir tree");
    let bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: 2,
        include_item_index: true,
        root: &tree,
    }])
    .expect("encode");
    let limits = BfabLimits::default();
    let sec = decode_sexp_section_by_name(&bytes, "hir", &limits)
        .expect("decode")
        .expect("hir section");

    assert_eq!(sec.entry.tier_schema_version, 2);
    assert_eq!(sec.entry.encoding_flags, SECTION_FLAG_ITEM_INDEX);
    assert_eq!(
        sec.item_index,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 17, 18, 19]
    );

    let expected_items = [
        "hir",
        "(format 2 0)",
        "format",
        "2",
        "0",
        "(requires (rational-v1 alpha-v2))",
        "requires",
        "(rational-v1 alpha-v2)",
        "(source (path \"main.fab\"))",
        "source",
        "(path \"main.fab\")",
        "(module (items (fn main)))",
        "module",
        "(items (fn main))",
    ];
    assert_eq!(sec.item_index.len(), expected_items.len());
    for (pos, expected_src) in expected_items.iter().enumerate() {
        let expected = sexp::parse(expected_src).expect("expected sexp");
        let got_sexp = decode_sexp_item_at(&bytes, "hir", pos, &limits)
            .expect("seek sexp")
            .expect("hir present");
        assert!(sexp_bits_eq(&got_sexp, &expected), "pos {pos}");
        let got_bfab = decode_item_at(&bytes, "hir", pos, &limits)
            .expect("seek bfab")
            .expect("hir present");
        assert_eq!(got_bfab, BfabValue::from_sexp(&expected), "pos {pos}");
    }

    // Atom root and empty list with SECTION_FLAG_ITEM_INDEX produce empty item_index.
    for root in [Sexp::Uint(7), Sexp::List(vec![])] {
        let encoded = encode_sexp_container(&[SexpSectionSpec {
            name: "hir",
            tier_schema_version: 2,
            include_item_index: true,
            root: &root,
        }])
        .expect("encode empty-index root");
        let decoded = decode_sexp_section_by_name(&encoded, "hir", &limits)
            .expect("decode")
            .expect("hir");
        assert_eq!(decoded.entry.encoding_flags, SECTION_FLAG_ITEM_INDEX);
        assert!(decoded.item_index.is_empty());
        assert_eq!(
            decode_item_at(&encoded, "hir", 0, &limits)
                .expect_err("no item 0")
                .kind,
            BfabErrorKind::InvalidItemIndex
        );
    }

    // Non-empty tree with include_item_index: false leaves flags = 0 and item_index empty.
    let no_index = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: 2,
        include_item_index: false,
        root: &tree,
    }])
    .expect("encode unindexed");
    let no_index_sec = decode_sexp_section_by_name(&no_index, "hir", &limits)
        .expect("decode")
        .expect("hir");
    assert_eq!(no_index_sec.entry.encoding_flags, 0);
    assert!(no_index_sec.item_index.is_empty());

    // Valid SHA-256 over a mismatched item_index is refused with InvalidItemIndex.
    let payload = build_section_payload(&["a", "b"], &[0x02, 0x70, 0x71], &[1]);
    let bad_index = build_single_section_raw(SECTION_FLAG_ITEM_INDEX, &payload);
    assert_eq!(
        decode_container(&bad_index, &limits)
            .expect_err("missing second depth-1 offset")
            .kind,
        BfabErrorKind::InvalidItemIndex
    );
}

#[test]
fn bfab_multisection_toc_sort_and_header_seek_isolation() {
    let air = sexp::parse("(air (schema 1) (types))").unwrap();
    let hir = sexp::parse("(hir (format 2 0) (requires ()))").unwrap();
    let mir = sexp::parse("(mir (schema 2) (program))").unwrap();

    let unsorted = encode_sexp_container(&[
        SexpSectionSpec {
            name: "mir",
            tier_schema_version: 2,
            include_item_index: false,
            root: &mir,
        },
        SexpSectionSpec {
            name: "air",
            tier_schema_version: 1,
            include_item_index: true,
            root: &air,
        },
        SexpSectionSpec {
            name: "hir",
            tier_schema_version: 2,
            include_item_index: true,
            root: &hir,
        },
    ])
    .expect("encode unsorted");
    let sorted = encode_sexp_container(&[
        SexpSectionSpec {
            name: "air",
            tier_schema_version: 1,
            include_item_index: true,
            root: &air,
        },
        SexpSectionSpec {
            name: "hir",
            tier_schema_version: 2,
            include_item_index: true,
            root: &hir,
        },
        SexpSectionSpec {
            name: "mir",
            tier_schema_version: 2,
            include_item_index: false,
            root: &mir,
        },
    ])
    .expect("encode sorted");
    assert_eq!(unsorted, sorted);

    let limits = BfabLimits::default();
    let full = decode_sexp_container(&sorted, &limits).expect("decode");
    let names: Vec<&str> = full
        .sections
        .iter()
        .map(|s| s.entry.name.as_str())
        .collect();
    assert_eq!(names, vec!["air", "hir", "mir"]);

    // Corrupt final byte (inside "mir"); seeking "air" and "hir" still succeeds cleanly.
    let mut damaged = sorted;
    let last = damaged.len() - 1;
    damaged[last] ^= 0xFF;
    assert!(sexp_bits_eq(
        &decode_sexp_section_by_name(&damaged, "air", &limits)
            .expect("air ok")
            .expect("air found")
            .root,
        &air,
    ));
    assert!(sexp_bits_eq(
        &decode_sexp_item_at(&damaged, "hir", 5, &limits)
            .expect("hir item 5 ok")
            .expect("hir found"),
        &sexp::parse("(requires ())").unwrap(),
    ));
    assert_eq!(
        decode_sexp_section_by_name(&damaged, "mir", &limits)
            .expect_err("mir corrupted")
            .kind,
        BfabErrorKind::ChecksumMismatch
    );
}

#[test]
fn bfab_opcode_boundaries_string_dedup_and_codec_refusals() {
    // Dedup across bare Symbol, QuotedSym, and Str + SymInline(127) -> SymVarint(128) boundary.
    let mut items: Vec<BfabValue> = (0..130)
        .map(|i| BfabValue::Symbol(format!("sym-{i:03}")))
        .collect();
    items.push(BfabValue::Symbol("sym-000".to_owned())); // frequency 2 -> slot 0
    items.push(BfabValue::Str("sym-000".to_owned())); // shares slot 0 in Group 1
    items.push(BfabValue::QuotedSym("1".to_owned())); // Group 2
    items.push(BfabValue::Str("1".to_owned())); // shares Group 2 slot with QuotedSym("1")
    items.push(BfabValue::List(vec![BfabValue::Nil; 31])); // ListSmall(31)
    items.push(BfabValue::List(vec![BfabValue::Nil; 32])); // ListVarint(32)
    items.push(BfabValue::Uint(15)); // UintSmall(15)
    items.push(BfabValue::Uint(16)); // Uint14(16)
    items.push(BfabValue::Uint(16_383)); // Uint14(16383)
    items.push(BfabValue::Uint(16_384)); // UintVarint(16384)

    let root = BfabValue::List(items);
    let encoded = encode_container(&[SectionSpec {
        name: "hir",
        tier_schema_version: 169,
        include_item_index: false,
        root: &root,
    }])
    .expect("encode boundaries");
    let limits = BfabLimits::default();
    let decoded = decode_container(&encoded, &limits).expect("decode boundaries");
    let sec = &decoded.sections[0];
    assert_eq!(sec.root, root);
    assert_eq!(sec.strings.len(), 131); // 130 bare symbols + 1 shared Group-2 "1"
    assert_eq!(sec.strings[0], "sym-000");
    assert_eq!(sec.strings[130], "1");
    // Pin SymInline(127) -> SymVarint(128) and UintSmall/Uint14/UintVarint tail opcodes.
    assert!(
        encoded.windows(4).any(|w| w == [0xEF, 0xF1, 0x80, 0x01]),
        "expected SymInline(127)=0xEF followed by SymVarint(128)=[0xF1,0x80,0x01]"
    );
    assert_eq!(
        &encoded[encoded.len() - 9..],
        &[0x2F, 0x30, 0x10, 0x6F, 0xFF, 0xF4, 0x80, 0x80, 0x01]
    );

    // Reserved opcodes 0xFC..=0xFF, varint overflow, and cross-entry invalid UTF-8 refusals.
    for op in 0xFC..=0xFF {
        let bad = build_single_section_raw(0, &build_section_payload(&[], &[op], &[]));
        assert_eq!(
            decode_container(&bad, &limits)
                .expect_err("reserved op")
                .kind,
            BfabErrorKind::InvalidOpcode
        );
    }
    let overlong_uleb =
        build_single_section_raw(0, &build_section_payload(&[], &[0xF4, 0x81, 0x00], &[]));
    assert_eq!(
        decode_container(&overlong_uleb, &limits)
            .expect_err("overlong uleb128")
            .kind,
        BfabErrorKind::NonCanonicalVarint
    );
    let mut overflow_uleb = vec![0xF4];
    overflow_uleb.extend_from_slice(&[0x80; 9]);
    overflow_uleb.push(0x02);
    let overflow_container =
        build_single_section_raw(0, &build_section_payload(&[], &overflow_uleb, &[]));
    assert_eq!(
        decode_container(&overflow_container, &limits)
            .expect_err("uleb128 overflow")
            .kind,
        BfabErrorKind::IntegerOverflow
    );

    // A valid 2-byte UTF-8 character split across two string-table entries must fail InvalidUtf8.
    let mut split_utf8_payload = Vec::new();
    split_utf8_payload.extend_from_slice(&2_u32.to_le_bytes()); // S = 2
    split_utf8_payload.extend_from_slice(&2_u32.to_le_bytes()); // B = 2
    split_utf8_payload.extend_from_slice(&2_u32.to_le_bytes()); // T = 2
    split_utf8_payload.extend_from_slice(&0_u32.to_le_bytes()); // I = 0
    for off in [0_u32, 1, 2] {
        split_utf8_payload.extend_from_slice(&off.to_le_bytes());
    }
    split_utf8_payload.extend_from_slice(&[0xC3, 0xA9]); // "é" split [0xC3] | [0xA9]
    split_utf8_payload.extend_from_slice(&[0x01, 0x70]);
    let split_utf8 = build_single_section_raw(0, &split_utf8_payload);
    assert_eq!(
        decode_container(&split_utf8, &limits)
            .expect_err("split utf8")
            .kind,
        BfabErrorKind::InvalidUtf8
    );
}
