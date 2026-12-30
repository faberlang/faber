use std::collections::BTreeMap;
use std::path::Path;

use crate::arena::Arena;
use crate::rt_v1::*;
use crate::text::text_bytes;
use crate::with_run_arena;

/// Build an 8-byte-aligned `[len: i64 (LE), utf8_bytes...]` buffer matching
/// `radix-lir-lower`'s `DataTable::intern_text` layout byte-for-byte.
#[repr(C, align(8))]
struct AlignedBuf {
    data: Vec<u8>,
}

fn static_length_prefixed(payload: &[u8]) -> AlignedBuf {
    let len = i64::try_from(payload.len()).expect("len fits i64");
    let mut data = Vec::with_capacity(8 + payload.len());
    data.extend_from_slice(&len.to_le_bytes());
    data.extend_from_slice(payload);
    // Keep 8-byte alignment explicitly guaranteed via Box<[u64]>?
    // Vec<u8> may not be 8-byte aligned; tests verify through a properly aligned wrapper.
    AlignedBuf { data }
}

fn with_aligned_static_buf<R>(payload: &[u8], f: impl FnOnce(*const u8) -> R) -> R {
    let raw = static_length_prefixed(payload).data;
    let words_len = raw.len().div_ceil(8);
    let mut words = vec![0_u64; words_len];
    let dst = words.as_mut_ptr().cast::<u8>();
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, raw.len());
    }
    assert_eq!(
        dst.addr() % 8,
        0,
        "static text handle must be 8-byte aligned"
    );
    f(dst.cast_const())
}

/// Extract `SYMBOL_* = "__faber_rt_v1_*"` constants from `crates/radix-abi/src/lib.rs`.
fn load_abi_symbol_map(repo_root: &Path) -> BTreeMap<String, String> {
    let src = std::fs::read_to_string(repo_root.join("crates/radix-abi/src/lib.rs"))
        .expect("read radix-abi/src/lib.rs");
    let mut map = BTreeMap::new();
    for line in src.lines() {
        let trimmed = line.trim();
        let Some((lhs, rhs)) = trimmed.split_once('=') else {
            continue;
        };
        let name = lhs.trim();
        if !name.starts_with("SYMBOL_") {
            continue;
        }
        let val = rhs.trim().trim_end_matches(',').trim_matches('"');
        if val.starts_with("__faber_rt_v1_") {
            map.insert(name.to_owned(), val.to_owned());
        }
    }
    map
}

fn normalize_lir_ty(tok: &str) -> &'static str {
    match tok.trim() {
        "Ty::Ptr" => "ptr",
        "Ty::I8" => "i8",
        "Ty::I16" => "i16",
        "Ty::I32" => "i32",
        "Ty::I64" => "i64",
        "Ty::F32" => "f32",
        "Ty::F64" => "f64",
        other => panic!("unexpected LIR ty token: {other}"),
    }
}

fn normalize_rust_c_ty(tok: &str) -> &'static str {
    let t = tok.trim();
    if t.starts_with('*') || t == "Incipit" {
        "ptr"
    } else if t == "i8" || t == "u8" {
        "i8"
    } else if t == "i16" || t == "u16" {
        "i16"
    } else if t == "i32" || t == "u32" {
        "i32"
    } else if t == "i64" || t == "u64" {
        "i64"
    } else if t == "f32" {
        "f32"
    } else if t == "f64" {
        "f64"
    } else {
        panic!("unexpected C ABI ty token: {t}")
    }
}

fn collect_braced_body<'a>(lines: &mut std::str::Lines<'a>, path: &Path, kind: &str) -> String {
    let mut depth = 1_usize;
    let mut body = String::new();
    for line in lines.by_ref() {
        depth += line.chars().filter(|&c| c == '{').count();
        depth -= line.chars().filter(|&c| c == '}').count();
        if depth == 0 {
            break;
        }
        body.push_str(line);
        body.push('\n');
    }
    assert_eq!(depth, 0, "unterminated {kind} in {}", path.display());
    body
}

fn insert_import_signature(
    result: &mut BTreeMap<String, (Vec<&'static str>, Option<&'static str>)>,
    abi_map: &BTreeMap<String, String>,
    sym_const: &str,
    params_raw: &str,
    rets_raw: &str,
) {
    let sym_const = sym_const.strip_prefix("radix_abi::").unwrap_or(sym_const);
    let sym_name = abi_map
        .get(sym_const)
        .unwrap_or_else(|| panic!("unknown symbol const {sym_const}"));
    let mut params = vec!["ptr"]; // leading canonical `arena: *const Arena`
    for p in params_raw.split(',').filter(|s| !s.is_empty()) {
        params.push(normalize_lir_ty(p));
    }
    let rets_raw = rets_raw.trim_end_matches(',');
    let ret = if rets_raw.is_empty() {
        None
    } else {
        Some(normalize_lir_ty(rets_raw))
    };
    result.insert(sym_name.clone(), (params, ret));
}

fn parse_import_table_signatures(
    repo_root: &Path,
) -> BTreeMap<String, (Vec<&'static str>, Option<&'static str>)> {
    let abi_map = load_abi_symbol_map(repo_root);
    let mut files = vec![repo_root.join("crates/radix-lir-lower/src")];
    let mut impl_bodies = Vec::new();
    let mut tensor_macro_bodies = Vec::new();
    while let Some(path) = files.pop() {
        if path.is_dir() {
            files.extend(
                std::fs::read_dir(&path)
                    .expect("read lower source directory")
                    .map(|entry| entry.expect("read lower source entry").path()),
            );
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let src = std::fs::read_to_string(&path).expect("read lower source");
            let mut lines = src.lines();
            while let Some(line) = lines.next() {
                let trimmed = line.trim();
                if trimmed.starts_with("macro_rules! tensor_imports {") {
                    // Concrete rows are collected from `tensor_imports! { ... }` invocations below.
                    let _ = collect_braced_body(&mut lines, &path, "tensor_imports! definition");
                } else if trimmed.starts_with("impl ImportTable {")
                    || trimmed.starts_with("impl crate::layout::ImportTable {")
                {
                    impl_bodies.push(collect_braced_body(&mut lines, &path, "ImportTable impl"));
                } else if trimmed.starts_with("tensor_imports! {") {
                    tensor_macro_bodies.push(collect_braced_body(
                        &mut lines,
                        &path,
                        "tensor_imports! invocation",
                    ));
                }
            }
        }
    }

    let mut result = BTreeMap::new();
    for body in &impl_bodies {
        let mut cursor = 0;
        while let Some(pos) = body[cursor..].find("self.intern(") {
            let abs = cursor + pos + "self.intern(".len();
            let close = body[abs..]
                .find(')')
                .expect("closing paren for self.intern");
            let call = &body[abs..abs + close];
            cursor = abs + close + 1;

            let compact: String = call.chars().filter(|c| !c.is_whitespace()).collect();
            let Some((sym_const, after_sym)) = compact.split_once(",vec![") else {
                continue;
            };
            let Some((params_raw, after_params)) = after_sym.split_once("],vec![") else {
                panic!("unexpected self.intern format: {call}");
            };
            let rets_raw = after_params.trim_end_matches("],").trim_end_matches(']');
            insert_import_signature(&mut result, &abi_map, sym_const, params_raw, rets_raw);
        }
    }
    for body in &tensor_macro_bodies {
        let stripped: String = body
            .lines()
            .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .collect::<Vec<_>>()
            .join("\n");
        for entry in stripped.split(';') {
            let compact: String = entry.chars().filter(|c| !c.is_whitespace()).collect();
            if compact.is_empty() {
                continue;
            }
            let (_, rhs) = compact
                .split_once("=>")
                .unwrap_or_else(|| panic!("unexpected tensor_imports! row: {entry}"));
            let inner = rhs
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .unwrap_or_else(|| panic!("unexpected tensor_imports! tuple: {entry}"));
            let Some((sym_const, after_sym)) = inner.split_once(",[") else {
                panic!("unexpected tensor_imports! params: {entry}");
            };
            let Some((params_raw, after_params)) = after_sym.split_once("],[") else {
                panic!("unexpected tensor_imports! returns: {entry}");
            };
            let rets_raw = after_params
                .strip_suffix(']')
                .unwrap_or_else(|| panic!("unexpected tensor_imports! closing bracket: {entry}"));
            insert_import_signature(&mut result, &abi_map, sym_const, params_raw, rets_raw);
        }
    }
    result
}

fn parse_rt_v1_signatures(
    repo_root: &Path,
) -> BTreeMap<String, (Vec<&'static str>, Option<&'static str>)> {
    let mut result = BTreeMap::new();
    for rel in [
        "runtime/clif/src/rt_v1.rs",
        "runtime/clif/src/rt_v1_collections.rs",
        "runtime/clif/src/rt_v1_provider.rs",
        "runtime/clif/src/rt_v1_numerics.rs",
        "runtime/clif/src/rt_v1_instans.rs",
        "runtime/clif/src/rt_v1_tensor.rs",
        "runtime/clif/src/rt_v1_pages.rs",
        "runtime/clif/src/rt_v1_containers.rs",
        "runtime/clif/src/rt_v1_wide.rs",
        "runtime/clif/src/rt_v1_lifecycle.rs",
    ] {
        parse_rt_v1_signatures_from(&repo_root.join(rel), &mut result);
    }
    result
}

fn parse_rt_v1_signatures_from(
    path: &Path,
    result: &mut BTreeMap<String, (Vec<&'static str>, Option<&'static str>)>,
) {
    let src = std::fs::read_to_string(path).expect("read rt_v1 source");
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let Some(rest) = line
            .strip_prefix("pub extern \"C\" fn ")
            .or_else(|| line.strip_prefix("pub unsafe extern \"C\" fn "))
        else {
            i += 1;
            continue;
        };
        let mut sig = rest.to_owned();
        while !sig.contains('{') {
            i += 1;
            sig.push(' ');
            sig.push_str(lines[i].trim());
        }
        let (fn_name, after_name) = sig.split_once('(').expect("open paren");
        let (params_raw, after_params) = after_name.split_once(')').expect("close paren");
        let mut params = Vec::new();
        for p in params_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (_, ty) = p.split_once(':').expect("param colon");
            params.push(normalize_rust_c_ty(ty));
        }
        let ret_part = after_params.split('{').next().unwrap_or("").trim();
        let ret = if let Some(ty) = ret_part.strip_prefix("->") {
            let ty = ty.trim();
            if ty == "!" {
                None
            } else {
                Some(normalize_rust_c_ty(ty))
            }
        } else {
            None
        };
        result.insert(fn_name.trim().to_owned(), (params, ret));
        i += 1;
    }
}

#[test]
fn rt_v1_signatures_match_radix_lir_lower_import_table() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("runtime/")
        .parent()
        .expect("repo root");
    let abi_map = load_abi_symbol_map(repo_root);
    let imports = parse_import_table_signatures(repo_root);
    let exports = parse_rt_v1_signatures(repo_root);
    let table: BTreeMap<&str, *const u8> = crate::runtime_symbols().into_iter().collect();

    assert!(
        imports.len() >= 30,
        "expected ImportTable to expose at least 30 symbols, found {}",
        imports.len()
    );
    for symbol in [
        "SYMBOL_SERMO_SEND",
        "SYMBOL_SERMO_RECEIVE",
        "SYMBOL_CHAR_CODE",
        "SYMBOL_TENSOR_EMPTY",
        "SYMBOL_TENSOR_LENGTH",
        "SYMBOL_TENSOR_SET",
        "SYMBOL_SPARSE_NONZERO_COUNT",
        "SYMBOL_VALOR_TENSOR",
    ] {
        let name = &abi_map[symbol];
        assert!(imports.contains_key(name), "missing import {symbol}");
    }
    for (name, expected_sig) in &imports {
        let actual_sig = exports
            .get(name)
            .unwrap_or_else(|| panic!("rt_v1.rs missing ImportTable symbol {name}"));
        assert_eq!(actual_sig, expected_sig, "signature mismatch for {name}");
        assert!(
            table.contains_key(name.as_str()),
            "runtime_symbols() missing {name}"
        );
    }
}

#[test]
fn static_handle_layout_parity_for_text_ascii_and_bytes() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);

    let long_a = "faber-rt-v1-long-static-buffer-".repeat(4);
    let long_b = format!("{long_a}");
    for (left, right) in [
        ("", ""),
        ("a", "a"),
        ("hello", "hello"),
        (long_a.as_str(), long_b.as_str()),
    ] {
        with_aligned_static_buf(left.as_bytes(), |lp| {
            with_aligned_static_buf(right.as_bytes(), |rp| unsafe {
                assert_eq!(__faber_rt_v1_text_eq(arena_ptr, lp, rp), 1);
                assert_eq!(__faber_rt_v1_text_ne(arena_ptr, lp, rp), 0);
            });
        });
    }

    with_aligned_static_buf(b"hello ", |lp| {
        with_aligned_static_buf(b"world", |rp| unsafe {
            assert_eq!(__faber_rt_v1_text_eq(arena_ptr, lp, rp), 0);
            assert_eq!(__faber_rt_v1_text_ne(arena_ptr, lp, rp), 1);
            let joined = __faber_rt_v1_text_concat(arena_ptr, lp, rp);
            assert_eq!(text_bytes(joined), b"hello world");

            let boxed = __faber_rt_v1_valor_text(arena_ptr, joined);
            assert_eq!(
                __faber_rt_v1_valor_is(arena_ptr, boxed, VALOR_CLASS_TEXTUS, 0),
                1
            );
            let unboxed = __faber_rt_v1_valor_get_text_or(arena_ptr, boxed, lp);
            assert_eq!(text_bytes(unboxed), b"hello world");
        });
    });

    unsafe {
        let ascii_a = b"alpha\0";
        let ascii_b = b"alpha\0";
        let ascii_c = b"beta\0";
        assert_eq!(
            __faber_rt_v1_ascii_eq(arena_ptr, ascii_a.as_ptr(), ascii_b.as_ptr()),
            1
        );
        assert_eq!(
            __faber_rt_v1_ascii_ne(arena_ptr, ascii_a.as_ptr(), ascii_b.as_ptr()),
            0
        );
        assert_eq!(
            __faber_rt_v1_ascii_eq(arena_ptr, ascii_a.as_ptr(), ascii_c.as_ptr()),
            0
        );
        assert_eq!(
            __faber_rt_v1_ascii_ne(arena_ptr, ascii_a.as_ptr(), ascii_c.as_ptr()),
            1
        );

        let boxed_ascii = __faber_rt_v1_valor_ascii(arena_ptr, ascii_a.as_ptr());
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, boxed_ascii, VALOR_CLASS_TEXTUS, 0),
            1
        );
        let ascii_text = __faber_rt_v1_valor_get_text_or(arena_ptr, boxed_ascii, std::ptr::null());
        assert_eq!(text_bytes(ascii_text), b"alpha");
    }

    with_aligned_static_buf(&[0xDE, 0xAD, 0xBE, 0xEF], |bytes_ptr| unsafe {
        let boxed_bytes = __faber_rt_v1_valor_octeti(arena_ptr, bytes_ptr);
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, boxed_bytes, VALOR_CLASS_OCTETI, 0),
            1
        );
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, boxed_bytes, VALOR_CLASS_LISTA, 0),
            1
        );
    });

    drop(arena);
}

#[test]
fn valor_array_map_formatting_and_ownership_inside_arena() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);

    unsafe {
        // Formatting helpers
        assert_eq!(text_bytes(__faber_rt_v1_text_i64(arena_ptr, -42)), b"-42");
        assert_eq!(text_bytes(__faber_rt_v1_text_f64(arena_ptr, 3.5)), b"3.5");
        assert_eq!(text_bytes(__faber_rt_v1_text_i1(arena_ptr, 1)), b"true");
        assert_eq!(text_bytes(__faber_rt_v1_text_i1(arena_ptr, 0)), b"false");

        // Valor scalar round-trips & fallbacks
        let nihil = __faber_rt_v1_valor_nihil(arena_ptr);
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, nihil, VALOR_CLASS_NIHIL, 0),
            1
        );
        assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, nihil, 77), 77);
        assert_eq!(__faber_rt_v1_valor_get_f64_or(arena_ptr, nihil, 1.25), 1.25);
        assert_eq!(__faber_rt_v1_valor_get_i1_or(arena_ptr, nihil, 1), 1);

        let vi = __faber_rt_v1_valor_i64(arena_ptr, 123);
        let vf = __faber_rt_v1_valor_f64(arena_ptr, 2.5);
        let vb = __faber_rt_v1_valor_i1(arena_ptr, 1);
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, vi, VALOR_CLASS_NUMERUS, 0),
            1
        );
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, vf, VALOR_CLASS_FRACTUS, 0),
            1
        );
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, vb, VALOR_CLASS_BIVALENS, 0),
            1
        );
        assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, vi, -1), 123);
        assert_eq!(__faber_rt_v1_valor_get_f64_or(arena_ptr, vf, -1.0), 2.5);
        assert_eq!(__faber_rt_v1_valor_get_i1_or(arena_ptr, vb, 0), 1);
        // Type mismatches fall back cleanly
        assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, vf, 99), 99);
        assert_eq!(__faber_rt_v1_valor_get_f64_or(arena_ptr, vi, 9.5), 9.5);
        assert_eq!(__faber_rt_v1_valor_get_i1_or(arena_ptr, vi, 0), 0);

        // Array operations (VALUE_KIND_I64 = 4)
        let arr = __faber_rt_v1_array_new(arena_ptr, 4);
        assert_eq!(__faber_rt_v1_array_push(arena_ptr, arr, 10), arr);
        assert_eq!(__faber_rt_v1_array_push(arena_ptr, arr, 20), arr);
        assert_eq!(__faber_rt_v1_array_push(arena_ptr, arr, 30), arr);
        assert_eq!(__faber_rt_v1_array_length(arena_ptr, arr), 3);
        assert_eq!(__faber_rt_v1_array_get(arena_ptr, arr, 1), 20);
        __faber_rt_v1_array_set(arena_ptr, arr, 1, 99);
        assert_eq!(__faber_rt_v1_array_get(arena_ptr, arr, 1), 99);

        let arr_val = __faber_rt_v1_valor_array(arena_ptr, arr);
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, arr_val, VALOR_CLASS_LISTA, 0),
            1
        );

        // Map operations (VALUE_KIND_TEXT = 14, VALUE_KIND_I64 = 4)
        let map = __faber_rt_v1_map_new(arena_ptr, 14, 4);
        with_aligned_static_buf(b"key", |k1| {
            with_aligned_static_buf(b"key", |k2| {
                let k1_i64 = i64::try_from(k1.addr()).expect("addr fits i64");
                let k2_i64 = i64::try_from(k2.addr()).expect("addr fits i64");
                assert_eq!(__faber_rt_v1_map_put(arena_ptr, map, k1_i64, 42), map);
                // Lookup with a distinct buffer proves content equality, not pointer equality.
                assert_eq!(__faber_rt_v1_map_get(arena_ptr, map, k2_i64), 42);

                let map_val = __faber_rt_v1_valor_map(arena_ptr, map);
                assert_eq!(
                    __faber_rt_v1_valor_is(arena_ptr, map_val, VALOR_CLASS_TABULA, 0),
                    1
                );
                let recovered =
                    __faber_rt_v1_valor_get_map_or(arena_ptr, map_val, std::ptr::null_mut());
                assert!(!recovered.is_null());
                assert_eq!(__faber_rt_v1_map_get(arena_ptr, recovered, k2_i64), 42);
            });
        });

        // Verify earlier allocations remain valid until arena teardown.
        assert_eq!(__faber_rt_v1_array_get(arena_ptr, arr, 0), 10);
        assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, vi, -1), 123);
    }

    drop(arena);
}

#[test]
fn sermo_echo_roundtrip_and_trap_formatting() {
    unsafe {
        with_run_arena(Vec::new(), |raw_arena| {
            let arena_ptr = raw_arena.cast::<Arena>();
            with_aligned_static_buf(b"faber:echo", |route| {
                with_aligned_static_buf(b"ping", |payload| {
                    let ch = __faber_rt_v1_sermo_open(arena_ptr, route);
                    assert!(!ch.is_null(), "built-in echo route must open");
                    let boxed = __faber_rt_v1_valor_text(arena_ptr, payload);
                    __faber_rt_v1_sermo_set_opener(arena_ptr, ch, boxed);
                    let reply_text = __faber_rt_v1_sermo_materialize_text(arena_ptr, ch);
                    assert_eq!(text_bytes(reply_text), b"ping");
                    let reply_val = __faber_rt_v1_sermo_materialize_valor(arena_ptr, ch);
                    assert_eq!(
                        __faber_rt_v1_valor_is(arena_ptr, reply_val, VALOR_CLASS_TEXTUS, 0),
                        1
                    );
                    let unboxed =
                        __faber_rt_v1_valor_get_text_or(arena_ptr, reply_val, std::ptr::null());
                    assert_eq!(text_bytes(unboxed), b"ping");
                    __faber_rt_v1_sermo_release_storage(arena_ptr, ch);
                });
            });
        });
    }

    let (logic_line, logic_code) = format_trap_outcome("bad index", TRAP_KIND_PROGRAM_LOGIC);
    assert_eq!(logic_line, "error: bad index");
    assert_eq!(logic_code, 70);

    let (conv_line, conv_code) = format_trap_outcome("invalid int", TRAP_KIND_CONVERSION);
    assert_eq!(conv_line, "error: invalid int");
    assert_eq!(conv_code, 65);

    let (abort_line, abort_code) = format_trap_outcome("fatal", TRAP_KIND_ABORT);
    assert_eq!(abort_line, "abort: fatal");
    assert_eq!(abort_code, 70);

    let (mori_nf_line, mori_nf_code) = format_trap_outcome("ERR001 missing", TRAP_KIND_ABORT);
    assert_eq!(mori_nf_line, "abort: ERR001 missing");
    assert_eq!(mori_nf_code, 66);

    let (mori_perm_line, mori_perm_code) = format_trap_outcome("ERR002 denied", TRAP_KIND_ABORT);
    assert_eq!(mori_perm_line, "abort: ERR002 denied");
    assert_eq!(mori_perm_code, 77);

    let (io_nf_line, io_nf_code) = format_trap_outcome("ERR001 IoFault.NotFound", TRAP_KIND_ABORT);
    assert_eq!(io_nf_line, "error: ERR001 IoFault.NotFound");
    assert_eq!(io_nf_code, 66);

    let (io_exists_line, io_exists_code) =
        format_trap_outcome("ERR006 IoFault.AlreadyExists", TRAP_KIND_ABORT);
    assert_eq!(io_exists_line, "error: ERR006 IoFault.AlreadyExists");
    assert_eq!(io_exists_code, 73);

    let (io_other_line, io_other_code) = format_trap_outcome("ERR011 IoFault.Io", TRAP_KIND_ABORT);
    assert_eq!(io_other_line, "error: ERR011 IoFault.Io");
    assert_eq!(io_other_code, 74);

    let (io_mismatch_line, io_mismatch_code) =
        format_trap_outcome("ERR002 IoFault.NotFound", TRAP_KIND_ABORT);
    assert_eq!(io_mismatch_line, "abort: ERR002 IoFault.NotFound");
    assert_eq!(io_mismatch_code, 77);

    let (site_line, site_code) = format_trap_kind_site(TRAP_KIND_PROGRAM_LOGIC, 7);
    assert_eq!(site_line, "error: trap kind=0 site=7");
    assert_eq!(site_code, 70);

    let (ovf_line, ovf_code) = format_trap_kind_site(TRAP_KIND_LIR_STORE_OVERFLOW, 0);
    assert_eq!(ovf_line, "error[ERR033]: integer overflow");
    assert_eq!(ovf_code, 70);

    let (div_line, div_code) = format_trap_kind_site(TRAP_KIND_LIR_DIV_BY_ZERO, 0);
    assert_eq!(div_line, "error[ERR032]: integer division failed");
    assert_eq!(div_code, 70);

    let (oob_line, oob_code) = format_trap_kind_site(TRAP_KIND_LIR_INDEX_OOB, 0);
    assert_eq!(oob_line, "error[ERR019]: array index out of bounds");
    assert_eq!(oob_code, 70);

    let (unh_line, unh_code) = format_trap_kind_site(TRAP_KIND_LIR_UNHANDLED_ERROR, 0);
    assert_eq!(unh_line, "error: unhandled error");
    assert_eq!(unh_code, 70);
}

#[test]
fn rt_v1_display_wrappers_match_clif_contract() {
    use crate::rt_v1_numerics::{__faber_rt_v1_dec_from_int, __faber_rt_v1_inf_int};

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        // Bits hex formatting at declared widths.
        assert_eq!(
            text_bytes(__faber_rt_v1_text_bits(arena_ptr, 0x0f, 8)),
            b"0x0f"
        );
        assert_eq!(
            text_bytes(__faber_rt_v1_text_bits(arena_ptr, 0xab, 16)),
            b"0x00ab"
        );
        assert_eq!(
            text_bytes(__faber_rt_v1_text_bits(arena_ptr, 1, 64)),
            b"0x0000000000000001"
        );

        // Narrow float formatting preserves f32 precision.
        assert_eq!(
            text_bytes(__faber_rt_v1_text_f32(arena_ptr, 0.1_f32)),
            b"0.1"
        );

        // Default and localized tokens for none and tuple prefix.
        assert_eq!(text_bytes(__faber_rt_v1_text_none(arena_ptr)), b"none");
        assert_eq!(
            text_bytes(__faber_rt_v1_text_tuple_prefix(arena_ptr)),
            b"tuple ["
        );
        __faber_rt_v1_set_display_tokens(
            arena_ptr,
            b"verum".as_ptr(),
            5,
            b"falsum".as_ptr(),
            6,
            b"nihil".as_ptr(),
            5,
            b"iuncta".as_ptr(),
            6,
        );
        assert_eq!(text_bytes(__faber_rt_v1_text_none(arena_ptr)), b"nihil");
        assert_eq!(
            text_bytes(__faber_rt_v1_text_tuple_prefix(arena_ptr)),
            b"iuncta ["
        );

        // Quoted/escaped collection text display.
        with_aligned_static_buf(b"a\nb", |txt| {
            assert_eq!(
                text_bytes(__faber_rt_v1_text_debug(arena_ptr, txt)),
                br#""a\nb""#
            );
        });

        // Dynamic valor display: null -> active none token, text -> bare, int -> decimal.
        assert_eq!(
            text_bytes(__faber_rt_v1_valor_display(arena_ptr, std::ptr::null(), 1)),
            b"nihil"
        );
        with_aligned_static_buf(b"salve", |txt| {
            let boxed = __faber_rt_v1_valor_text(arena_ptr, txt);
            assert_eq!(
                text_bytes(__faber_rt_v1_valor_display(arena_ptr, boxed, 1)),
                b"salve"
            );
        });
        let boxed_int = __faber_rt_v1_valor_i64(arena_ptr, 42);
        assert_eq!(
            text_bytes(__faber_rt_v1_valor_display(arena_ptr, boxed_int, 1)),
            b"42"
        );

        // Sermo channel display returns a valid text handle.
        let ch_txt = __faber_rt_v1_sermo_text(arena_ptr, std::ptr::null_mut());
        assert!(!ch_txt.is_null());

        // Decimal and inf format specs.
        let dec = __faber_rt_v1_dec_from_int(arena_ptr, 12);
        with_aligned_static_buf(b".2", |spec| {
            assert_eq!(
                text_bytes(__faber_rt_v1_format_dec_spec(arena_ptr, dec, spec)),
                b"12.00"
            );
        });
        let inf = __faber_rt_v1_inf_int(arena_ptr, 7);
        with_aligned_static_buf(b"04d", |spec| {
            assert_eq!(
                text_bytes(__faber_rt_v1_format_inf_spec(arena_ptr, inf, spec)),
                b"0007"
            );
        });

        // Conversion fault coded display and unknown variant returning null.
        with_aligned_static_buf(b"Failed", |variant| {
            with_aligned_static_buf(b"textus", |from| {
                with_aligned_static_buf(b"numerus", |to| {
                    let rendered =
                        __faber_rt_v1_conversion_fault_text(arena_ptr, variant, from, to);
                    assert!(!rendered.is_null());
                    let s = std::str::from_utf8(text_bytes(rendered)).expect("utf8");
                    assert_eq!(s, "[ERR016] text to integer conversion failed");
                });
            });
        });
        with_aligned_static_buf(b"NoSuchVariant", |variant| {
            with_aligned_static_buf(b"a", |from| {
                with_aligned_static_buf(b"b", |to| {
                    assert!(
                        __faber_rt_v1_conversion_fault_text(arena_ptr, variant, from, to).is_null()
                    );
                });
            });
        });
    }
}

#[test]
fn rt_v1_array_sum_wide_returns_exact_signed_and_unsigned_i128() {
    use crate::rt_v1_collections::__faber_rt_v1_array_sum_wide;
    use crate::rt_v1_wide::__faber_rt_v1_wide_hi;

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        // Signed overflow past i64::MAX: [i64::MAX, 1] -> i128(i64::MAX) + 1.
        let s_arr = __faber_rt_v1_array_new(arena_ptr, 4); // VALUE_KIND_I64
        __faber_rt_v1_array_push(arena_ptr, s_arr, i64::MAX);
        __faber_rt_v1_array_push(arena_ptr, s_arr, 1);
        let s_lo = __faber_rt_v1_array_sum_wide(arena_ptr, s_arr, 0);
        let s_hi = __faber_rt_v1_wide_hi(arena_ptr);
        let s_sum = (i128::from(s_hi) << 64) | i128::from(s_lo.cast_unsigned());
        assert_eq!(s_sum, i128::from(i64::MAX) + 1);

        // Unsigned u64 overflow past u64::MAX: [u64::MAX, 1] -> 18446744073709551616.
        let u_arr = __faber_rt_v1_array_new(arena_ptr, 12); // VALUE_KIND_U64
        __faber_rt_v1_array_push(arena_ptr, u_arr, u64::MAX.cast_signed());
        __faber_rt_v1_array_push(arena_ptr, u_arr, 1);
        let u_lo = __faber_rt_v1_array_sum_wide(arena_ptr, u_arr, 1);
        let u_hi = __faber_rt_v1_wide_hi(arena_ptr);
        let u_sum = (i128::from(u_hi) << 64) | i128::from(u_lo.cast_unsigned());
        assert_eq!(u_sum, i128::from(u64::MAX) + 1);
    }
}

#[test]
fn rt_v1_sermo_handler_fault_and_integer_wrappers() {
    use crate::values::TAG_MAP;

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        // Null route returns null channel; unknown channel fails closed.
        assert!(__faber_rt_v1_sermo_open_handler(arena_ptr, std::ptr::null()).is_null());
        assert_eq!(
            __faber_rt_v1_sermo_failed(arena_ptr, std::ptr::null_mut()),
            1
        );
        assert!(__faber_rt_v1_sermo_fault_record(arena_ptr, std::ptr::null_mut()).is_null());
        assert_eq!(
            text_bytes(__faber_rt_v1_sermo_fault_message(
                arena_ptr,
                std::ptr::null_mut()
            )),
            b""
        );
        assert_eq!(
            __faber_rt_v1_sermo_integer_status(arena_ptr, std::ptr::null_mut()),
            0
        );

        // Open a local handler and record a valid integer reply.
        let ch = with_aligned_static_buf(b"m:answer", |route| {
            __faber_rt_v1_sermo_open_handler(arena_ptr, route)
        });
        assert!(!ch.is_null());
        let ok_reply = __faber_rt_v1_valor_i64(arena_ptr, 42);
        __faber_rt_v1_sermo_set_handler_reply(arena_ptr, ch, ok_reply);
        assert_eq!(__faber_rt_v1_sermo_failed(arena_ptr, ch), 0);
        assert!(__faber_rt_v1_sermo_fault_record(arena_ptr, ch).is_null());
        assert_eq!(
            __faber_rt_v1_sermo_materialize_integer(arena_ptr, ch, -1, i64::MIN, i64::MAX),
            42
        );
        assert_eq!(__faber_rt_v1_sermo_integer_status(arena_ptr, ch), 0);

        // Out-of-range float reply records integer conversion status 7.
        let float_reply = __faber_rt_v1_valor_f64(arena_ptr, 128.0);
        __faber_rt_v1_sermo_set_handler_reply(arena_ptr, ch, float_reply);
        assert_eq!(
            __faber_rt_v1_sermo_materialize_integer(arena_ptr, ch, -9, -128, 127),
            -9
        );
        assert_eq!(__faber_rt_v1_sermo_integer_status(arena_ptr, ch), 7);

        // Null payload records a unit reply without failing.
        __faber_rt_v1_sermo_set_handler_reply(arena_ptr, ch, std::ptr::null());
        assert_eq!(__faber_rt_v1_sermo_failed(arena_ptr, ch), 0);

        // Non-numeric text reply records integer conversion status 1 (not a leaf fault).
        with_aligned_static_buf(b"nope", |bad| {
            let boxed = __faber_rt_v1_valor_text(arena_ptr, bad);
            __faber_rt_v1_sermo_set_handler_reply(arena_ptr, ch, boxed);
        });
        assert_eq!(
            __faber_rt_v1_sermo_materialize_integer(arena_ptr, ch, -7, i64::MIN, i64::MAX),
            -7
        );
        assert_eq!(__faber_rt_v1_sermo_integer_status(arena_ptr, ch), 1);
        assert_eq!(__faber_rt_v1_sermo_failed(arena_ptr, ch), 0);

        // Alternate-exit handler error sets failed == 1 and surfaces exact message.
        with_aligned_static_buf(b"bad 4", |msg| {
            __faber_rt_v1_sermo_set_handler_error(arena_ptr, ch, msg);
        });
        assert_eq!(__faber_rt_v1_sermo_failed(arena_ptr, ch), 1);
        assert_eq!(
            text_bytes(__faber_rt_v1_sermo_fault_message(arena_ptr, ch)),
            b"bad 4"
        );
        __faber_rt_v1_sermo_release_storage(arena_ptr, ch);

        // Real leaf fault records a boxed {kind, path} fault record and non-empty message.
        let leaf_ch = with_aligned_static_buf(b"tempus:dormiet", |route| {
            __faber_rt_v1_sermo_open(arena_ptr, route)
        });
        assert!(!leaf_ch.is_null());
        let zero = __faber_rt_v1_valor_i64(arena_ptr, 0);
        __faber_rt_v1_sermo_set_opener(arena_ptr, leaf_ch, zero);
        assert_eq!(
            __faber_rt_v1_sermo_materialize_integer(arena_ptr, leaf_ch, -5, i64::MIN, i64::MAX),
            -5
        );
        assert_eq!(__faber_rt_v1_sermo_failed(arena_ptr, leaf_ch), 1);
        let rec = __faber_rt_v1_sermo_fault_record(arena_ptr, leaf_ch);
        let present = rec.as_ref().expect("fault record present");
        assert_eq!(present.tag, TAG_MAP);
        // Extracting a raw open-data fault record as `map<string, value>` boxes raw
        // entries into `Present` handles so `map_get` and `map_get_opt_out` return
        // values that `valor_get_text_or` can unwrap.
        let empty_valor_map = __faber_rt_v1_map_new(arena_ptr, 14, 15);
        let extracted = __faber_rt_v1_valor_get_map_or(arena_ptr, rec, empty_valor_map);
        assert!(!extracted.is_null());
        assert_eq!((*extracted).val_tag, crate::values::TAG_OPT);
        with_aligned_static_buf(b"kind", |k_kind| {
            with_aligned_static_buf(b"", |empty_fb| {
                let raw_got = __faber_rt_v1_map_get(arena_ptr, extracted, k_kind.addr() as i64);
                let got_ptr = std::ptr::with_exposed_provenance::<crate::values::Present>(
                    usize::try_from(raw_got).expect("addr fits usize"),
                );
                let kind_text = __faber_rt_v1_valor_get_text_or(arena_ptr, got_ptr, empty_fb);
                assert!(!text_bytes(kind_text).is_empty());

                let mut out_val = 0_i64;
                assert_eq!(
                    crate::rt_v1_collections::__faber_rt_v1_map_get_opt_out(
                        arena_ptr,
                        extracted,
                        k_kind.addr() as i64,
                        &mut out_val,
                    ),
                    1
                );
                let opt_ptr = std::ptr::with_exposed_provenance::<crate::values::Present>(
                    usize::try_from(out_val).expect("addr fits usize"),
                );
                assert_eq!(
                    text_bytes(__faber_rt_v1_valor_get_text_or(
                        arena_ptr, opt_ptr, empty_fb
                    )),
                    text_bytes(kind_text)
                );
            });
        });
        assert!(!text_bytes(__faber_rt_v1_sermo_fault_message(arena_ptr, leaf_ch)).is_empty());
        __faber_rt_v1_sermo_release_storage(arena_ptr, leaf_ch);
    }
}

#[test]
fn rt_v1_valor_get_map_or_normalizes_mixed_raw_and_nil_entries() {
    use crate::map::__faber_clif_v1_map_new;
    use crate::map::__faber_clif_v1_map_set;
    use crate::values::{Present, TAG_INT, TAG_MAP, TAG_OPT, TAG_TEXT};

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        let raw_map = __faber_clif_v1_map_new(arena_ptr, 0);
        with_aligned_static_buf(b"missing", |k_nil| {
            with_aligned_static_buf(b"path", |k_path| {
                with_aligned_static_buf(b"exit 3", |v_path| {
                    // First entry is Nil (`TAG_OPT`, 0); second is raw `TAG_TEXT`.
                    __faber_clif_v1_map_set(
                        arena_ptr,
                        raw_map,
                        TAG_TEXT,
                        k_nil.addr() as i64,
                        TAG_OPT,
                        0,
                    );
                    __faber_clif_v1_map_set(
                        arena_ptr,
                        raw_map,
                        TAG_TEXT,
                        k_path.addr() as i64,
                        TAG_TEXT,
                        v_path.addr() as i64,
                    );
                    let boxed = crate::arena::ArenaPointer::put(
                        arena_ptr,
                        Present {
                            tag: TAG_MAP,
                            bits: raw_map as i64,
                        },
                    );
                    let empty_valor_map = __faber_rt_v1_map_new(arena_ptr, 14, 15);
                    let normalized =
                        __faber_rt_v1_valor_get_map_or(arena_ptr, boxed, empty_valor_map);
                    assert_eq!((*normalized).val_tag, TAG_OPT);

                    // Nil entry stays null (not double-boxed).
                    assert_eq!(
                        __faber_rt_v1_map_get(arena_ptr, normalized, k_nil.addr() as i64),
                        0
                    );
                    // Raw text entry is boxed into `Present { tag: TAG_TEXT, .. }`.
                    let got = __faber_rt_v1_map_get(arena_ptr, normalized, k_path.addr() as i64);
                    let got_ptr = std::ptr::with_exposed_provenance::<Present>(
                        usize::try_from(got).expect("addr fits usize"),
                    );
                    with_aligned_static_buf(b"", |empty_fb| {
                        assert_eq!(
                            text_bytes(__faber_rt_v1_valor_get_text_or(
                                arena_ptr, got_ptr, empty_fb
                            )),
                            b"exit 3"
                        );
                    });

                    // Original raw map stays untouched for non-valor callers.
                    let typed_fb = __faber_rt_v1_map_new(arena_ptr, 14, 4);
                    assert_eq!((*typed_fb).val_tag, TAG_INT);
                    let typed = __faber_rt_v1_valor_get_map_or(arena_ptr, boxed, typed_fb);
                    assert_eq!((*typed).map, raw_map);
                    assert_eq!(
                        __faber_rt_v1_map_get(arena_ptr, typed, k_path.addr() as i64),
                        v_path.addr() as i64
                    );
                });
            });
        });
    }
}

#[test]
fn rt_v1_valor_get_map_normalizes_without_fallback_parity() {
    use crate::map::{__faber_clif_v1_map_new, __faber_clif_v1_map_set};
    use crate::values::{Present, TAG_INT, TAG_MAP, TAG_OPT, TAG_TEXT};

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        let raw_map = __faber_clif_v1_map_new(arena_ptr, 0);
        with_aligned_static_buf(b"missing", |k_nil| {
            with_aligned_static_buf(b"path", |k_path| {
                with_aligned_static_buf(b"exit 3", |v_path| {
                    __faber_clif_v1_map_set(
                        arena_ptr,
                        raw_map,
                        TAG_TEXT,
                        k_nil.addr() as i64,
                        TAG_OPT,
                        0,
                    );
                    __faber_clif_v1_map_set(
                        arena_ptr,
                        raw_map,
                        TAG_TEXT,
                        k_path.addr() as i64,
                        TAG_TEXT,
                        v_path.addr() as i64,
                    );
                    let boxed = crate::arena::ArenaPointer::put(
                        arena_ptr,
                        Present {
                            tag: TAG_MAP,
                            bits: raw_map as i64,
                        },
                    );
                    // `VALUE_KIND_TEXT = 14`, `VALUE_KIND_VALOR = 15` (`TAG_OPT`).
                    let normalized = __faber_rt_v1_valor_get_map(arena_ptr, boxed, 14, 15);
                    assert!(!normalized.is_null());
                    assert_eq!((*normalized).key_tag, TAG_TEXT);
                    assert_eq!((*normalized).val_tag, TAG_OPT);
                    assert_eq!(
                        __faber_rt_v1_map_get(arena_ptr, normalized, k_nil.addr() as i64),
                        0
                    );
                    let got = __faber_rt_v1_map_get(arena_ptr, normalized, k_path.addr() as i64);
                    let got_ptr = std::ptr::with_exposed_provenance::<Present>(
                        usize::try_from(got).expect("addr fits usize"),
                    );
                    with_aligned_static_buf(b"", |empty_fb| {
                        assert_eq!(
                            text_bytes(__faber_rt_v1_valor_get_text_or(
                                arena_ptr, got_ptr, empty_fb
                            )),
                            b"exit 3"
                        );
                    });

                    // Non-valor `val_kind` (`VALUE_KIND_I64 = 4`) leaves raw map untouched.
                    let typed = __faber_rt_v1_valor_get_map(arena_ptr, boxed, 14, 4);
                    assert_eq!((*typed).map, raw_map);
                    assert_eq!(
                        __faber_rt_v1_map_get(arena_ptr, typed, k_path.addr() as i64),
                        v_path.addr() as i64
                    );

                    // Empty map defaults `key_tag` from `key_kind` and `val_tag` to `TAG_OPT`.
                    let empty_raw = __faber_clif_v1_map_new(arena_ptr, 0);
                    let boxed_empty = crate::arena::ArenaPointer::put(
                        arena_ptr,
                        Present {
                            tag: TAG_MAP,
                            bits: empty_raw as i64,
                        },
                    );
                    let empty_extracted =
                        __faber_rt_v1_valor_get_map(arena_ptr, boxed_empty, 14, 15);
                    assert_eq!((*empty_extracted).key_tag, TAG_TEXT);
                    assert_eq!((*empty_extracted).val_tag, TAG_OPT);
                    assert_eq!((*empty_extracted).map, empty_raw);

                    // Null or non-map input returns null without allocating.
                    let int_val = __faber_rt_v1_valor_i64(arena_ptr, 7);
                    assert!(
                        __faber_rt_v1_valor_get_map(arena_ptr, std::ptr::null(), 14, 15).is_null()
                    );
                    assert!(__faber_rt_v1_valor_get_map(arena_ptr, int_val, 14, 15).is_null());
                    assert_eq!((*int_val).tag, TAG_INT);
                });
            });
        });
    }
}

#[test]
fn float_store_message_rt_v1_formats_f32_and_f64() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let suffix = b" does not fit in `trapping<f32, 0.0 \xe2\x80\xa6 1.0>`";
    let suffix_len = i64::try_from(suffix.len()).expect("len");
    for (value, narrow, expected) in [
        (
            3.0_f64,
            1_i8,
            "3 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            f64::from(1.1_f32),
            1_i8,
            "1.1 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            f64::from(1.003_906_25_f32),
            1_i8,
            "1.0039062 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            f64::from(-0.0001_f32),
            1_i8,
            "-0.0001 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            3.5_f64,
            0_i8,
            "3.5 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
    ] {
        let handle = unsafe {
            __faber_rt_v1_float_store_message(arena_ptr, value, suffix.as_ptr(), suffix_len, narrow)
        };
        let rendered = unsafe { text_bytes(handle) };
        assert_eq!(std::str::from_utf8(rendered).expect("utf8"), expected);
    }
}

#[test]
fn rt_v1_map_set_key_desc_handles_struct_option_and_magnus_keys() {
    use crate::rt_v1::__faber_rt_v1_map_set_key_desc;
    use crate::rt_v1_collections::{
        __faber_rt_v1_map_contains, __faber_rt_v1_map_delete, __faber_rt_v1_map_length,
    };
    use crate::rt_v1_containers::{
        __faber_rt_v1_set_add, __faber_rt_v1_set_contains, __faber_rt_v1_set_new,
    };
    use crate::rt_v1_numerics::{__faber_rt_v1_inf_digits, __faber_rt_v1_inf_int};

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);

    unsafe {
        // 1. Struct key `{ string name }` at offset 0: compares by text bytes, not pointer.
        let mut struct_desc = Vec::<u8>::new();
        for word in [2u32, 1, 0, 1, 14] {
            struct_desc.extend_from_slice(&word.to_le_bytes());
        }
        let m = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_set_key_desc(arena_ptr, m, struct_desc.as_ptr());
        let name1 = make_static_text(b"a");
        let name2 = make_static_text(b"a");
        let name3 = make_static_text(b"b");
        let k1: [*const u8; 1] = [name1];
        let k2: [*const u8; 1] = [name2];
        let k3: [*const u8; 1] = [name3];
        assert_ne!(name1, name2);
        __faber_rt_v1_map_put(arena_ptr, m, k1.as_ptr() as i64, 42);
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, k2.as_ptr() as i64),
            1
        );
        assert_eq!(__faber_rt_v1_map_get(arena_ptr, m, k2.as_ptr() as i64), 42);
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, k3.as_ptr() as i64),
            0
        );
        assert_eq!(
            __faber_rt_v1_map_delete(arena_ptr, m, k2.as_ptr() as i64),
            1
        );
        assert_eq!(__faber_rt_v1_map_length(arena_ptr, m), 0);

        // 2. Option key `int | none` (`tag_offset = 0`, `payload_offset = 8`, `VALUE_KIND_I64 = 4`).
        let mut opt_desc = Vec::<u8>::new();
        for word in [3u32, 0, 8, 1, 4] {
            opt_desc.extend_from_slice(&word.to_le_bytes());
        }
        #[repr(C)]
        struct OptI64 {
            tag: u8,
            _pad: [u8; 7],
            val: i64,
        }
        let m_opt = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_set_key_desc(arena_ptr, m_opt, opt_desc.as_ptr());
        let none_a = OptI64 {
            tag: 0,
            _pad: [0; 7],
            val: 0,
        };
        let none_b = OptI64 {
            tag: 0,
            _pad: [0; 7],
            val: 99,
        };
        let five_a = OptI64 {
            tag: 1,
            _pad: [0; 7],
            val: 5,
        };
        let five_b = OptI64 {
            tag: 1,
            _pad: [0; 7],
            val: 5,
        };
        __faber_rt_v1_map_put(arena_ptr, m_opt, std::ptr::from_ref(&none_a) as i64, 10);
        __faber_rt_v1_map_put(arena_ptr, m_opt, std::ptr::from_ref(&five_a) as i64, 50);
        assert_eq!(__faber_rt_v1_map_length(arena_ptr, m_opt), 2);
        assert_eq!(
            __faber_rt_v1_map_get(arena_ptr, m_opt, std::ptr::from_ref(&none_b) as i64),
            10
        );
        assert_eq!(
            __faber_rt_v1_map_get(arena_ptr, m_opt, std::ptr::from_ref(&five_b) as i64),
            50
        );
        assert_eq!(
            __faber_rt_v1_map_delete(arena_ptr, m_opt, std::ptr::from_ref(&none_b) as i64),
            1
        );
        assert_eq!(__faber_rt_v1_map_length(arena_ptr, m_opt), 1);
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m_opt, std::ptr::from_ref(&none_b) as i64),
            0
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m_opt, std::ptr::from_ref(&five_b) as i64),
            1
        );

        // 3. `set<inf>` using `VALUE_KIND_MAGNUS = 19` compares arbitrary-precision values.
        let s = __faber_rt_v1_set_new(arena_ptr, 19);
        let big1 = __faber_rt_v1_inf_digits(arena_ptr, make_static_text(b"18446744073709551616"));
        let big2 = __faber_rt_v1_inf_digits(arena_ptr, make_static_text(b"18446744073709551616"));
        let small1 = __faber_rt_v1_inf_int(arena_ptr, 5);
        let small2 = __faber_rt_v1_inf_int(arena_ptr, 5);
        let six = __faber_rt_v1_inf_int(arena_ptr, 6);
        __faber_rt_v1_set_add(arena_ptr, s, big1 as i64);
        __faber_rt_v1_set_add(arena_ptr, s, small1 as i64);
        assert_eq!(__faber_rt_v1_set_contains(arena_ptr, s, big2 as i64), 1);
        assert_eq!(__faber_rt_v1_set_contains(arena_ptr, s, small2 as i64), 1);
        assert_eq!(__faber_rt_v1_set_contains(arena_ptr, s, six as i64), 0);

        // 4. `map<inf, i64>` promoted via `KEY_DESC_ROOT_MAGNUS = 5`.
        let root_magnus = 5u32.to_le_bytes();
        let m_inf = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_set_key_desc(arena_ptr, m_inf, root_magnus.as_ptr());
        __faber_rt_v1_map_put(arena_ptr, m_inf, big1 as i64, 99);
        assert_eq!(__faber_rt_v1_map_contains(arena_ptr, m_inf, big2 as i64), 1);
        assert_eq!(__faber_rt_v1_map_get(arena_ptr, m_inf, big2 as i64), 99);
        assert_eq!(__faber_rt_v1_map_contains(arena_ptr, m_inf, six as i64), 0);
    }
}

#[test]
fn rt_v1_map_set_key_desc_handles_tagged_keys() {
    use crate::rt_v1::__faber_rt_v1_map_set_key_desc;
    use crate::rt_v1_collections::{
        __faber_rt_v1_map_contains, __faber_rt_v1_map_delete, __faber_rt_v1_map_length,
    };

    #[repr(C)]
    struct TaggedKey {
        tag: i32,
        _pad: i32,
        f0: u64,
        f1: u64,
    }

    #[repr(C)]
    struct OptTaggedWithSibling {
        opt_tag: u8,
        _pad: [u8; 7],
        inner: TaggedKey,
        sibling: i64,
    }

    fn encode_desc(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    // Tagged layout: tag at 0, 3 members:
    //   tag 0: 1 field (i64 at 8)
    //   tag 1: 1 field (text ptr at 8)
    //   tag 2: 2 fields (i64 at 8, i64 at 16) — exercises short-circuit + skip_key_desc
    let tagged_words: [u32; 21] = [
        6, 0, 3, // KEY_DESC_TAGGED, tag_offset=0, member_count=3
        0, 1, 8, 1, 4, // tag=0, 1 field: off=8, LEAF I64
        1, 1, 8, 1, 14, // tag=1, 1 field: off=8, LEAF TEXT
        2, 2, 8, 1, 4, 16, 1, 4, // tag=2, 2 fields: off=8 I64, off=16 I64
    ];
    let tagged_desc = encode_desc(&tagged_words);

    // Outer struct: field 0 = Option<Tagged> (tag_off=0, pay_off=8), field 1 = sibling i64 at 32.
    let mut nested_words = vec![2u32, 2, 0, 3, 0, 8];
    nested_words.extend_from_slice(&tagged_words);
    nested_words.extend_from_slice(&[32, 1, 4]);
    let nested_desc = encode_desc(&nested_words);

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);

    unsafe {
        let m = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_set_key_desc(arena_ptr, m, tagged_desc.as_ptr());

        let t0_a = TaggedKey {
            tag: 0,
            _pad: 0,
            f0: 42,
            f1: 0,
        };
        let t0_b = TaggedKey {
            tag: 0,
            _pad: 0,
            f0: 42,
            f1: 999,
        };
        let t0_diff = TaggedKey {
            tag: 0,
            _pad: 0,
            f0: 43,
            f1: 0,
        };
        let t1_a_str = make_static_text(b"alpha");
        let t1_b_str = make_static_text(b"alpha");
        assert_ne!(t1_a_str, t1_b_str);
        let t1_a = TaggedKey {
            tag: 1,
            _pad: 0,
            f0: t1_a_str as u64,
            f1: 0,
        };
        let t1_b = TaggedKey {
            tag: 1,
            _pad: 0,
            f0: t1_b_str as u64,
            f1: 777,
        };
        // Cross-tag with identical payload bytes as t0_a (42).
        let t_cross = TaggedKey {
            tag: 2,
            _pad: 0,
            f0: 42,
            f1: 0,
        };
        let t2_a = TaggedKey {
            tag: 2,
            _pad: 0,
            f0: 10,
            f1: 20,
        };
        let t2_diff_f0 = TaggedKey {
            tag: 2,
            _pad: 0,
            f0: 11,
            f1: 20,
        };
        let t2_diff_f1 = TaggedKey {
            tag: 2,
            _pad: 0,
            f0: 10,
            f1: 21,
        };
        let unknown_a = TaggedKey {
            tag: 99,
            _pad: 0,
            f0: 42,
            f1: 0,
        };
        let unknown_b = TaggedKey {
            tag: 99,
            _pad: 0,
            f0: 42,
            f1: 0,
        };

        __faber_rt_v1_map_put(arena_ptr, m, std::ptr::from_ref(&t0_a) as i64, 100);
        __faber_rt_v1_map_put(arena_ptr, m, std::ptr::from_ref(&t1_a) as i64, 200);
        __faber_rt_v1_map_put(arena_ptr, m, std::ptr::from_ref(&t2_a) as i64, 300);
        __faber_rt_v1_map_put(arena_ptr, m, std::ptr::from_ref(&unknown_a) as i64, 400);

        // Equal same-tag distinct allocations match across get/contains/delete.
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t0_b) as i64),
            1
        );
        assert_eq!(
            __faber_rt_v1_map_get(arena_ptr, m, std::ptr::from_ref(&t0_b) as i64),
            100
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t1_b) as i64),
            1
        );
        assert_eq!(
            __faber_rt_v1_map_get(arena_ptr, m, std::ptr::from_ref(&t1_b) as i64),
            200
        );

        // Cross-tag identical payload and same-tag differing payload do not match.
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t_cross) as i64),
            0
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t0_diff) as i64),
            0
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t2_diff_f0) as i64),
            0
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t2_diff_f1) as i64),
            0
        );

        // Unknown tag returns false and never panics.
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&unknown_b) as i64),
            0
        );

        assert_eq!(
            __faber_rt_v1_map_delete(arena_ptr, m, std::ptr::from_ref(&t1_b) as i64),
            1
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, m, std::ptr::from_ref(&t1_a) as i64),
            0
        );
        assert_eq!(__faber_rt_v1_map_length(arena_ptr, m), 3);

        // Nested kind-6 under KEY_DESC_OPTION none: skip_key_desc ignores bogus inner ptr
        // and preserves the cursor for the trailing sibling field.
        let m_nested = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_set_key_desc(arena_ptr, m_nested, nested_desc.as_ptr());
        let opt_none_a = OptTaggedWithSibling {
            opt_tag: 0,
            _pad: [0; 7],
            inner: TaggedKey {
                tag: 1,
                _pad: 0,
                f0: 0xDEAD_BEEF,
                f1: 0,
            },
            sibling: 77,
        };
        let opt_none_same_sib = OptTaggedWithSibling {
            opt_tag: 0,
            _pad: [0; 7],
            inner: TaggedKey {
                tag: 99,
                _pad: 0,
                f0: 0xCAFE_BABE,
                f1: 123,
            },
            sibling: 77,
        };
        let opt_none_diff_sib = OptTaggedWithSibling {
            opt_tag: 0,
            _pad: [0; 7],
            inner: TaggedKey {
                tag: 1,
                _pad: 0,
                f0: 0xDEAD_BEEF,
                f1: 0,
            },
            sibling: 88,
        };
        let opt_some_diff_f0 = OptTaggedWithSibling {
            opt_tag: 1,
            _pad: [0; 7],
            inner: t2_a,
            sibling: 77,
        };
        let opt_some_diff_f0_probe = OptTaggedWithSibling {
            opt_tag: 1,
            _pad: [0; 7],
            inner: t2_diff_f0,
            sibling: 77,
        };
        __faber_rt_v1_map_put(
            arena_ptr,
            m_nested,
            std::ptr::from_ref(&opt_none_a) as i64,
            55,
        );
        __faber_rt_v1_map_put(
            arena_ptr,
            m_nested,
            std::ptr::from_ref(&opt_some_diff_f0) as i64,
            66,
        );
        assert_eq!(
            __faber_rt_v1_map_get(
                arena_ptr,
                m_nested,
                std::ptr::from_ref(&opt_none_same_sib) as i64,
            ),
            55
        );
        assert_eq!(
            __faber_rt_v1_map_contains(
                arena_ptr,
                m_nested,
                std::ptr::from_ref(&opt_none_diff_sib) as i64,
            ),
            0
        );
        // Short-circuit inside tag 2 still skips f1 and reaches sibling cleanly.
        assert_eq!(
            __faber_rt_v1_map_contains(
                arena_ptr,
                m_nested,
                std::ptr::from_ref(&opt_some_diff_f0_probe) as i64,
            ),
            0
        );
    }
}

fn make_static_text(bytes: &[u8]) -> *const u8 {
    let mut buf = Vec::with_capacity(8 + bytes.len());
    buf.extend_from_slice(&(bytes.len() as i64).to_le_bytes());
    buf.extend_from_slice(bytes);
    Box::leak(buf.into_boxed_slice()).as_ptr()
}

#[test]
fn rt_v1_unhandled_io_fault_with_payload_uses_error_prefix() {
    let msg = "ERR011 IoFault.Io { path = \"refused item\" }";
    let (line, _code) = format_trap_outcome(msg, TRAP_KIND_ABORT);
    assert!(
        line.starts_with("error: "),
        "expected error: prefix for unhandled IoFault with payload, got {line:?}"
    );
}

#[test]
fn rt_v1_sermo_materialize_strs_bytes_and_channel_ops() {
    const ENV_KEY: &str = "FABER_RT_V1_SERMO_TEST_CHILD";
    if std::env::var_os(ENV_KEY).is_none() {
        let exe = std::env::current_exe().expect("current test binary");
        let status = std::process::Command::new(exe)
            .arg("--exact")
            .arg("rt_v1::rt_v1_test::rt_v1_sermo_materialize_strs_bytes_and_channel_ops")
            .arg("--nocapture")
            .env(ENV_KEY, "1")
            .status()
            .expect("spawn isolated sermo rt_v1 child");
        assert!(status.success(), "isolated sermo test child failed");
        return;
    }
    use crate::list::{list_new_from, list_ref};
    use crate::values::{Present, TAG_BITS, TAG_LIST, TAG_TEXT};

    unsafe {
        with_run_arena(Vec::new(), |arena_raw| {
            let arena_ptr = arena_raw.cast::<Arena>();
            // 1. `sermo_materialize_strs` wraps a handler's `list<text>` into `RtArray(TAG_TEXT)`.
            let route = make_static_text(b"test:strs");
            let ch = __faber_rt_v1_sermo_open_handler(arena_ptr, route);
            assert!(!ch.is_null());
            let a = make_static_text(b"alpha");
            let b = make_static_text(b"beta");
            let str_list = list_new_from(arena_ptr, &[(TAG_TEXT, a as i64), (TAG_TEXT, b as i64)]);
            let boxed_strs = Present {
                tag: TAG_LIST,
                bits: str_list as i64,
            };
            __faber_rt_v1_sermo_set_handler_reply(arena_ptr, ch, &boxed_strs);
            let arr_ptr = __faber_rt_v1_sermo_materialize_strs(arena_ptr, ch);
            assert!(!arr_ptr.is_null());
            assert_eq!((*arr_ptr).elem_tag, TAG_TEXT);
            let list = list_ref((*arr_ptr).list);
            assert_eq!(list.items.len(), 2);
            let (t0, b0) = list.items.get(0).unwrap();
            let (t1, b1) = list.items.get(1).unwrap();
            assert_eq!(t0, TAG_TEXT);
            assert_eq!(t1, TAG_TEXT);
            assert_eq!(text_bytes(b0 as *const u8), b"alpha");
            assert_eq!(text_bytes(b1 as *const u8), b"beta");
            assert_eq!(__faber_rt_v1_sermo_failed(arena_ptr, ch), 0);

            // 2. `sermo_materialize_bytes` packs bytes into `[len: i64 (LE), raw_bytes...]`.
            let route_b = make_static_text(b"test:bytes");
            let ch_b = __faber_rt_v1_sermo_open_handler(arena_ptr, route_b);
            let byte_list = list_new_from(
                arena_ptr,
                &[(TAG_BITS, 0x41), (TAG_BITS, 0x42), (TAG_BITS, 0x43)],
            );
            let boxed_bytes = Present {
                tag: TAG_LIST,
                bits: byte_list as i64,
            };
            __faber_rt_v1_sermo_set_handler_reply(arena_ptr, ch_b, &boxed_bytes);
            let raw_ptr = __faber_rt_v1_sermo_materialize_bytes(arena_ptr, ch_b);
            assert!(!raw_ptr.is_null());
            assert_eq!(raw_ptr.addr() % 8, 0);
            let len = std::ptr::read_unaligned(raw_ptr.cast::<i64>());
            assert_eq!(len, 3);
            assert_eq!(std::slice::from_raw_parts(raw_ptr.add(8), 3), b"ABC");

            // 3. Directional send/flush/finish/receive/route/id/close on `runtime:echo`.
            let echo_route = make_static_text(b"runtime:echo");
            let echo = __faber_rt_v1_sermo_open(arena_ptr, echo_route);
            assert!(!echo.is_null());
            let opener = Present {
                tag: TAG_TEXT,
                bits: make_static_text(b"salve") as i64,
            };
            __faber_rt_v1_sermo_set_opener(arena_ptr, echo, &opener);
            let ping = Present {
                tag: TAG_TEXT,
                bits: make_static_text(b"ping") as i64,
            };
            assert_eq!(__faber_rt_v1_sermo_send(arena_ptr, echo, &ping), 1);
            assert_eq!(__faber_rt_v1_sermo_flush(arena_ptr, echo), 1);
            assert_eq!(__faber_rt_v1_sermo_finish(arena_ptr, echo), 0); // close send half
            assert_eq!(__faber_rt_v1_sermo_flush(arena_ptr, echo), 0);
            assert_eq!(__faber_rt_v1_sermo_send(arena_ptr, echo, &ping), 0);

            // Negated handle = inbound `ReceiveView` (`tuus`).
            let recv_view = id_to_channel(-channel_to_id(echo));
            assert!(channel_to_id(recv_view) < 0);
            assert_eq!(
                text_bytes(__faber_rt_v1_sermo_route(arena_ptr, recv_view)),
                b"runtime:echo"
            );
            let id_bytes = text_bytes(__faber_rt_v1_sermo_id(arena_ptr, recv_view));
            assert!(!id_bytes.is_empty());

            let f1 = __faber_rt_v1_sermo_receive(arena_ptr, recv_view);
            assert!(!f1.is_null());
            assert_eq!(text_bytes((*f1).bits as *const u8), b"salve");
            let f2 = __faber_rt_v1_sermo_receive(arena_ptr, recv_view);
            assert!(!f2.is_null());
            assert_eq!(text_bytes((*f2).bits as *const u8), b"ping");
            assert!(__faber_rt_v1_sermo_receive(arena_ptr, recv_view).is_null());

            // Close mailbox reports handler failure.
            let fail_route = make_static_text(b"test:fail");
            let ch_f = __faber_rt_v1_sermo_open_handler(arena_ptr, fail_route);
            let boom = make_static_text(b"defecit 7");
            __faber_rt_v1_sermo_set_handler_error(arena_ptr, ch_f, boom);
            assert_eq!(__faber_rt_v1_sermo_close(arena_ptr, ch_f), 1);
            assert_eq!(__faber_rt_v1_sermo_close_failed(arena_ptr, ch_f), 1);
            assert_eq!(
                text_bytes(__faber_rt_v1_sermo_close_error(arena_ptr, ch_f)),
                b"defecit 7"
            );
            assert_eq!(__faber_rt_v1_sermo_close_failed(arena_ptr, ch_f), 0);
            assert_eq!(__faber_rt_v1_sermo_close(arena_ptr, ch_f), 0);
        });
    }
}

#[test]
fn rt_v1_valor_struct_converts_to_map_preserving_order_and_class_semantics() {
    use crate::arena::ArenaPointer;
    use crate::list::list_ref;
    use crate::map::map_new_from_entries;
    use crate::rt_v1_collections::{__faber_rt_v1_map_keys, __faber_rt_v1_map_length};
    use crate::rt_v1_instans::{
        __faber_rt_v1_instans_from_text, __faber_rt_v1_valor_struct_from_ledger,
    };
    use crate::text::text_new;
    use crate::values::{
        __faber_clif_v1_record_new, __faber_clif_v1_record_set, Present, Record, TAG_BOOL, TAG_INS,
        TAG_INT, TAG_LEDGER, TAG_LIST, TAG_MAP, TAG_OPT, TAG_STRUCT, TAG_TEXT,
    };

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        // 1. Boxed struct via `__faber_rt_v1_valor_struct_from_ledger`: declaration order
        //    (`y`, `say "hi"`, `{brace} {0}`, `nested`, `when`, `absent`), nested struct,
        //    instant, and null optional field.
        let inner_name = text_new(arena_ptr, b"Inner");
        let k_tag = text_new(arena_ptr, b"tag");
        let v_tag = __faber_rt_v1_valor_text(arena_ptr, text_new(arena_ptr, b"leaf"));
        let inner_map = map_new_from_entries(
            arena_ptr,
            false,
            true,
            &[(TAG_TEXT, k_tag as i64, TAG_OPT, v_tag as i64)],
        );
        let inner_ledger = arena_ptr.put(RtMap {
            key_tag: TAG_TEXT,
            val_tag: TAG_OPT,
            map: inner_map,
            key_desc: std::ptr::null(),
            key_desc_required: false,
        });
        let boxed_inner =
            __faber_rt_v1_valor_struct_from_ledger(arena_ptr, inner_name, inner_ledger);

        let k_y = text_new(arena_ptr, b"y");
        let k_quoted = text_new(arena_ptr, br#"say "hi""#);
        let k_braced = text_new(arena_ptr, b"{brace} {0}");
        let k_nested = text_new(arena_ptr, b"nested");
        let k_when = text_new(arena_ptr, b"when");
        let k_absent = text_new(arena_ptr, b"absent");

        let v_y = __faber_rt_v1_valor_i64(arena_ptr, 4);
        let v_quoted = __faber_rt_v1_valor_i64(arena_ptr, 1);
        let v_braced = __faber_rt_v1_valor_i1(arena_ptr, 1);
        let ins_handle = __faber_rt_v1_instans_from_text(
            arena_ptr,
            text_new(arena_ptr, b"1979-05-27T07:32:00Z"),
            0,
        );
        assert!(!ins_handle.is_null());
        let v_when = arena_ptr.put(Present {
            tag: TAG_INS,
            bits: ins_handle as i64,
        });

        let outer_name = text_new(arena_ptr, b"Outer");
        let outer_map = map_new_from_entries(
            arena_ptr,
            false,
            true,
            &[
                (TAG_TEXT, k_y as i64, TAG_OPT, v_y as i64),
                (TAG_TEXT, k_quoted as i64, TAG_OPT, v_quoted as i64),
                (TAG_TEXT, k_braced as i64, TAG_OPT, v_braced as i64),
                (TAG_TEXT, k_nested as i64, TAG_OPT, boxed_inner as i64),
                (TAG_TEXT, k_when as i64, TAG_OPT, v_when as i64),
                (TAG_TEXT, k_absent as i64, TAG_OPT, 0),
            ],
        );
        let outer_ledger = arena_ptr.put(RtMap {
            key_tag: TAG_TEXT,
            val_tag: TAG_OPT,
            map: outer_map,
            key_desc: std::ptr::null(),
            key_desc_required: false,
        });
        let boxed_outer =
            __faber_rt_v1_valor_struct_from_ledger(arena_ptr, outer_name, outer_ledger);
        assert_eq!((*boxed_outer).tag, TAG_STRUCT);

        // Class predicates match clif-jit: TABULA is false for TAG_STRUCT, GENUS is true.
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, boxed_outer, VALOR_CLASS_GENUS, 0),
            1
        );
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, boxed_outer, VALOR_CLASS_TABULA, 0),
            0
        );
        let plain_ledger = arena_ptr.put(Present {
            tag: TAG_LEDGER,
            bits: outer_map as i64,
        });
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, plain_ledger, VALOR_CLASS_TABULA, 0),
            1
        );
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, plain_ledger, VALOR_CLASS_GENUS, 0),
            0
        );

        // Extract via both `valor_get_map_or` and `valor_get_map` (`VALUE_KIND_TEXT=14, VALOR=15`).
        let fallback = __faber_rt_v1_map_new(arena_ptr, 14, 15);
        for extracted in [
            __faber_rt_v1_valor_get_map_or(arena_ptr, boxed_outer, fallback),
            __faber_rt_v1_valor_get_map(arena_ptr, boxed_outer, 14, 15),
        ] {
            assert!(!extracted.is_null());
            assert_ne!(extracted, fallback);
            assert_eq!((*extracted).key_tag, TAG_TEXT);
            assert_eq!((*extracted).val_tag, TAG_OPT);
            assert_eq!(__faber_rt_v1_map_length(arena_ptr, extracted), 6);

            // Declaration order is preserved in map keys.
            let keys_arr = __faber_rt_v1_map_keys(arena_ptr, extracted);
            let key_names: Vec<&[u8]> = list_ref((*keys_arr).list)
                .items
                .as_slice()
                .iter()
                .map(|&(_, kb)| text_bytes(std::ptr::with_exposed_provenance(kb as usize)))
                .collect();
            assert_eq!(
                key_names,
                vec![
                    b"y".as_slice(),
                    br#"say "hi""#.as_slice(),
                    b"{brace} {0}".as_slice(),
                    b"nested".as_slice(),
                    b"when".as_slice(),
                    b"absent".as_slice(),
                ]
            );

            // Field values round-trip cleanly, including null optional (`0`) and nested struct.
            let got_y = std::ptr::with_exposed_provenance::<Present>(__faber_rt_v1_map_get(
                arena_ptr, extracted, k_y as i64,
            ) as usize);
            assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, got_y, -1), 4);
            let got_quoted = std::ptr::with_exposed_provenance::<Present>(__faber_rt_v1_map_get(
                arena_ptr,
                extracted,
                k_quoted as i64,
            ) as usize);
            assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, got_quoted, -1), 1);
            let got_braced = std::ptr::with_exposed_provenance::<Present>(__faber_rt_v1_map_get(
                arena_ptr,
                extracted,
                k_braced as i64,
            ) as usize);
            assert_eq!(__faber_rt_v1_valor_get_i1_or(arena_ptr, got_braced, 0), 1);
            assert_eq!(
                __faber_rt_v1_map_get(arena_ptr, extracted, k_absent as i64),
                0
            );
            let got_nested = std::ptr::with_exposed_provenance::<Present>(__faber_rt_v1_map_get(
                arena_ptr,
                extracted,
                k_nested as i64,
            ) as usize);
            let nested_map = __faber_rt_v1_valor_get_map_or(arena_ptr, got_nested, fallback);
            assert_ne!(nested_map, fallback);
            let got_tag = std::ptr::with_exposed_provenance::<Present>(__faber_rt_v1_map_get(
                arena_ptr,
                nested_map,
                k_tag as i64,
            ) as usize);
            assert_eq!(
                text_bytes(__faber_rt_v1_valor_get_text_or(
                    arena_ptr,
                    got_tag,
                    std::ptr::null()
                )),
                b"leaf"
            );
            let got_when = std::ptr::with_exposed_provenance::<Present>(__faber_rt_v1_map_get(
                arena_ptr,
                extracted,
                k_when as i64,
            ) as usize);
            assert_eq!((*got_when).tag, TAG_INS);
        }

        // 2. Empty `TAG_STRUCT` converts cleanly to an empty map with fallback tags.
        let empty_ledger = __faber_rt_v1_map_new(arena_ptr, 14, 15);
        let empty_struct = __faber_rt_v1_valor_struct_from_ledger(
            arena_ptr,
            text_new(arena_ptr, b"Empty"),
            empty_ledger,
        );
        let extracted_empty = __faber_rt_v1_valor_get_map_or(arena_ptr, empty_struct, fallback);
        assert_ne!(extracted_empty, fallback);
        assert_eq!((*extracted_empty).key_tag, TAG_TEXT);
        assert_eq!((*extracted_empty).val_tag, TAG_OPT);
        assert_eq!(__faber_rt_v1_map_length(arena_ptr, extracted_empty), 0);

        // 3. Direct `Record` with out-of-order writes preserves first-write display order
        //    and converts both to normalized `TAG_OPT` and raw `TAG_INT` maps.
        let rec = __faber_clif_v1_record_new(arena_ptr, text_new(arena_ptr, b"Direct"), 0);
        let f_b = text_new(arena_ptr, b"b");
        let f_a = text_new(arena_ptr, b"a");
        __faber_clif_v1_record_set(arena_ptr, rec, 1, f_b, TAG_INT, 20);
        __faber_clif_v1_record_set(arena_ptr, rec, 0, f_a, TAG_INT, 10);
        let direct_boxed = arena_ptr.put(Present {
            tag: TAG_STRUCT,
            bits: rec as i64,
        });
        let raw_fb = __faber_rt_v1_map_new(arena_ptr, 14, 4);
        let raw_map = __faber_rt_v1_valor_get_map_or(arena_ptr, direct_boxed, raw_fb);
        assert_eq!((*raw_map).val_tag, TAG_INT);
        assert_eq!(__faber_rt_v1_map_get(arena_ptr, raw_map, f_b as i64), 20);
        assert_eq!(__faber_rt_v1_map_get(arena_ptr, raw_map, f_a as i64), 10);
        let direct_keys = __faber_rt_v1_map_keys(arena_ptr, raw_map);
        let direct_names: Vec<&[u8]> = list_ref((*direct_keys).list)
            .items
            .as_slice()
            .iter()
            .map(|&(_, kb)| text_bytes(std::ptr::with_exposed_provenance(kb as usize)))
            .collect();
        assert_eq!(direct_names, vec![b"b".as_slice(), b"a".as_slice()]);

        // Direct `Record` with empty `display_order` falls back to `fields` slot order.
        let raw_rec = arena_ptr.put(Record {
            fields: crate::arena::ArenaBuf::from_slice(
                arena_ptr,
                &[radix_runtime_contract::clif_shapes::FaberClifRecordField {
                    name: f_a,
                    tag: TAG_BOOL,
                    initialized: 1,
                    bits: 1,
                }],
            ),
            display_order: crate::arena::ArenaBuf::new(),
            wide_storage: crate::arena::ArenaBuf::new(),
            name: text_new(arena_ptr, b"NoOrder"),
            variant: false,
        });
        let raw_rec_val = arena_ptr.put(Present {
            tag: TAG_STRUCT,
            bits: raw_rec as i64,
        });
        let raw_rec_map = __faber_rt_v1_valor_get_map_or(arena_ptr, raw_rec_val, fallback);
        assert_eq!(__faber_rt_v1_map_length(arena_ptr, raw_rec_map), 1);

        // 4. Null/zero `TAG_STRUCT`, enum variants, and non-map/non-struct values fail cleanly.
        let zero_struct = arena_ptr.put(Present {
            tag: TAG_STRUCT,
            bits: 0,
        });
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, zero_struct, VALOR_CLASS_GENUS, 0),
            0
        );
        assert_eq!(
            __faber_rt_v1_valor_get_map_or(arena_ptr, zero_struct, fallback),
            fallback
        );
        assert!(__faber_rt_v1_valor_get_map(arena_ptr, zero_struct, 14, 15).is_null());

        let variant_rec = __faber_clif_v1_record_new(arena_ptr, text_new(arena_ptr, b"Some"), 1);
        let variant_val = arena_ptr.put(Present {
            tag: TAG_STRUCT,
            bits: variant_rec as i64,
        });
        assert_eq!(
            __faber_rt_v1_valor_is(arena_ptr, variant_val, VALOR_CLASS_GENUS, 0),
            0
        );
        assert_eq!(
            __faber_rt_v1_valor_get_map_or(arena_ptr, variant_val, fallback),
            fallback
        );
        assert!(__faber_rt_v1_valor_get_map(arena_ptr, variant_val, 14, 15).is_null());

        let v_int = __faber_rt_v1_valor_i64(arena_ptr, 7);
        let v_txt = __faber_rt_v1_valor_text(arena_ptr, text_new(arena_ptr, b"hi"));
        let v_list = __faber_rt_v1_valor_array(arena_ptr, __faber_rt_v1_array_new(arena_ptr, 4));
        assert_eq!((*v_list).tag, TAG_LIST);
        assert_eq!(TAG_MAP, 11);
        for bad in [std::ptr::null(), v_int, v_txt, v_list] {
            assert_eq!(
                __faber_rt_v1_valor_get_map_or(arena_ptr, bad, fallback),
                fallback
            );
            assert!(__faber_rt_v1_valor_get_map(arena_ptr, bad, 14, 15).is_null());
        }
    }
}

#[test]
fn rt_v1_missing_required_key_desc_never_matches_identity() {
    use crate::rt_v1::__faber_rt_v1_map_set_key_desc;
    use crate::rt_v1_collections::{
        __faber_rt_v1_map_contains, __faber_rt_v1_map_delete, __faber_rt_v1_map_get_opt_out,
    };
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let key = [42i64];
    let key = key.as_ptr() as i64;
    unsafe {
        let map = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_put(arena_ptr, map, key, 9);
        __faber_rt_v1_map_set_key_desc(arena_ptr, map, std::ptr::null());
        assert_eq!(__faber_rt_v1_map_contains(arena_ptr, map, key), 0);
        let mut value = 0;
        assert_eq!(
            __faber_rt_v1_map_get_opt_out(arena_ptr, map, key, &mut value),
            0
        );
        assert_eq!(__faber_rt_v1_map_delete(arena_ptr, map, key), 0);
        __faber_rt_v1_map_put(arena_ptr, map, key, 10);
        assert_eq!(__faber_rt_v1_map_contains(arena_ptr, map, key), 0);
    }
}

#[test]
fn rt_v1_valor_get_map_or_propagates_fallback_key_desc() {
    use crate::map::{__faber_clif_v1_map_new, __faber_clif_v1_map_set};
    use crate::rt_v1::__faber_rt_v1_map_set_key_desc;
    use crate::rt_v1_collections::__faber_rt_v1_map_contains;
    use crate::values::{Present, TAG_INT, TAG_MAP};

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    unsafe {
        // Struct key `{ string name }` descriptor, same wire shape as
        // `rt_v1_map_set_key_desc_handles_struct_option_and_magnus_keys`.
        let mut struct_desc = Vec::<u8>::new();
        for word in [2u32, 1, 0, 1, 14] {
            struct_desc.extend_from_slice(&word.to_le_bytes());
        }
        // Descriptor-bearing fallback: pointer (7) keys, `i64` (4) values, so
        // extraction keeps raw entries instead of normalizing to `TAG_OPT`.
        let fallback = __faber_rt_v1_map_new(arena_ptr, 7, 4);
        __faber_rt_v1_map_set_key_desc(arena_ptr, fallback, struct_desc.as_ptr());
        assert!((*fallback).key_desc_required);

        let name1 = make_static_text(b"a");
        let name2 = make_static_text(b"a");
        let name3 = make_static_text(b"b");
        let k1: [*const u8; 1] = [name1];
        let k2: [*const u8; 1] = [name2];
        let k3: [*const u8; 1] = [name3];
        assert_ne!(name1, name2);

        // Raw derived map (as produced by a sermo reply) holding the struct
        // key through pointer `name1`.
        let raw_map = __faber_clif_v1_map_new(arena_ptr, 0);
        __faber_clif_v1_map_set(arena_ptr, raw_map, TAG_INT, k1.as_ptr() as i64, TAG_INT, 42);
        let boxed = crate::arena::ArenaPointer::put(
            arena_ptr,
            Present {
                tag: TAG_MAP,
                bits: raw_map as i64,
            },
        );

        // Extraction through the descriptor-bearing fallback propagates the
        // descriptor pair instead of hard-coding `null`/`false`, so the
        // distinct but structurally-equal `k2` hits rather than falling back
        // to pointer identity.
        let extracted = __faber_rt_v1_valor_get_map_or(arena_ptr, boxed, fallback);
        assert!(!extracted.is_null());
        assert_ne!(extracted, fallback);
        assert_eq!((*extracted).key_desc, (*fallback).key_desc);
        assert!((*extracted).key_desc_required);
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, extracted, k2.as_ptr() as i64),
            1
        );
        assert_eq!(
            __faber_rt_v1_map_get(arena_ptr, extracted, k2.as_ptr() as i64),
            42
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, extracted, k3.as_ptr() as i64),
            0
        );

        // Without a fallback (`valor_get_map`), no descriptor is synthesized
        // and the same raw map still compares keys by pointer identity.
        let plain = __faber_rt_v1_valor_get_map(arena_ptr, boxed, 7, 4);
        assert!(!plain.is_null());
        assert!(!(*plain).key_desc_required);
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, plain, k1.as_ptr() as i64),
            1
        );
        assert_eq!(
            __faber_rt_v1_map_contains(arena_ptr, plain, k2.as_ptr() as i64),
            0
        );
    }
}
