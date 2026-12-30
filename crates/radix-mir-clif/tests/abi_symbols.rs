//! D3 proof: the generator's runtime symbol table and the `runtime/clif`
//! exports agree (goal `radix-mir-clif`).
//!
//! This crate cannot depend on `runtime/*`, so the test reads the runtime's
//! sources (every `.rs` file under `runtime/clif/src`): every table entry must be an exported `extern "C"` function there,
//! and every `__faber_clif_v1_*` export there must be in the table.

use std::collections::BTreeSet;
use std::path::Path;

use radix_mir_clif::abi::{AbiTy, RUNTIME_SYMBOLS};

fn runtime_exports() -> BTreeSet<String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/clif/src");
    let mut exports = BTreeSet::new();
    for entry in std::fs::read_dir(&dir).expect("runtime/clif/src is readable") {
        let path = entry.expect("directory entry").path();
        if path.extension().is_none_or(|extension| extension != "rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("runtime source is readable");
        for line in text.lines() {
            let line = line.trim();
            let Some(rest) = line
                .strip_prefix("pub extern \"C\" fn ")
                .or_else(|| line.strip_prefix("pub unsafe extern \"C\" fn "))
            else {
                continue;
            };
            let name: String = rest
                .chars()
                .take_while(|ch| ch.is_alphanumeric() || *ch == '_')
                .collect();
            if name.starts_with("__faber_clif_v1_") {
                exports.insert(name);
            }
        }
    }
    exports
}

#[test]
fn every_table_symbol_has_a_runtime_export() {
    let exports = runtime_exports();
    for symbol in RUNTIME_SYMBOLS {
        assert!(
            exports.contains(symbol.name),
            "runtime/clif does not export {}",
            symbol.name
        );
    }
}

#[test]
fn every_runtime_export_is_in_the_table() {
    let table: BTreeSet<&str> = RUNTIME_SYMBOLS.iter().map(|symbol| symbol.name).collect();
    for export in runtime_exports() {
        assert!(
            table.contains(export.as_str()),
            "runtime/clif exports {export}, which the generator's table does not declare"
        );
    }
}

#[test]
fn text_find_signature_has_character_offset_and_nullable_pointer_result() {
    use AbiTy::{I64, Ptr};
    let symbol = RUNTIME_SYMBOLS
        .iter()
        .find(|symbol| symbol.name == "__faber_clif_v1_text_find")
        .expect("text find import");
    assert_eq!(symbol.params, &[Ptr, Ptr, I64]);
    assert_eq!(symbol.ret, Some(Ptr));
    // The neighbouring text test returns a boolean and takes a mode, not an offset.
    let test = &radix_mir_clif::abi::TEXT_TEST;
    assert_eq!(test.params, &[Ptr, Ptr, AbiTy::I32]);
    assert_eq!(test.ret, Some(AbiTy::I8));
}

#[test]
fn byte_view_signatures_match_runtime() {
    use AbiTy::{I64, Ptr};
    for (name, params, ret) in [
        ("__faber_clif_v1_byte_view", &[Ptr, I64, I64][..], Ptr),
        (
            "__faber_clif_v1_byte_list_view",
            &[I64, Ptr, I64, I64][..],
            Ptr,
        ),
        ("__faber_clif_v1_byte_view_get", &[Ptr, I64][..], I64),
        (
            "__faber_clif_v1_byte_list_read_scalar",
            &[I64, Ptr, AbiTy::I32, AbiTy::I32][..],
            I64,
        ),
    ] {
        let symbol = RUNTIME_SYMBOLS
            .iter()
            .find(|symbol| symbol.name == name)
            .unwrap();
        assert_eq!(symbol.params, params);
        assert_eq!(symbol.ret, Some(ret));
    }
}

#[test]
fn tensor_store_signature_matches_runtime() {
    use AbiTy::{I64, Ptr};
    let symbol = RUNTIME_SYMBOLS
        .iter()
        .find(|symbol| symbol.name == "__faber_clif_v1_tensor_store")
        .expect("tensor store import");
    assert_eq!(symbol.params, &[I64, I64, Ptr, I64]);
    assert_eq!(symbol.ret, Some(I64));
    // The object archive exports the store beside the checked narrowing it shares wording with.
    let exports = runtime_exports();
    assert!(exports.contains("__faber_clif_v1_tensor_store"));
    assert!(exports.contains("__faber_clif_v1_tensor_narrow_checked"));
}

#[test]
fn packed_view_signatures_match_runtime() {
    use AbiTy::{I64, Ptr};
    for (name, params) in [
        ("__faber_clif_v1_packed_tensor_reshape", &[I64, Ptr][..]),
        (
            "__faber_clif_v1_packed_tensor_slice",
            &[I64, I64, I64, I64][..],
        ),
        (
            "__faber_clif_v1_packed_tensor_slice_nd",
            &[I64, Ptr, Ptr, Ptr, Ptr, Ptr][..],
        ),
        ("__faber_clif_v1_packed_tensor_transpose", &[I64][..]),
    ] {
        let symbol = RUNTIME_SYMBOLS
            .iter()
            .find(|symbol| symbol.name == name)
            .expect(name);
        assert_eq!(symbol.params, params, "{name}");
        assert_eq!(symbol.ret, Some(I64), "{name}");
    }
}

/// Custom edge-resolution callbacks the host bridge serves have no `runtime/clif` export, so the
/// table must not declare them: a declaration there would fail the reverse direction above.
#[test]
fn embedder_only_edge_symbols_stay_outside_the_table() {
    use radix_mir_clif::abi::device;
    let table: BTreeSet<&str> = RUNTIME_SYMBOLS.iter().map(|symbol| symbol.name).collect();
    for symbol in [&device::TENSOR_LIMES_CUSTOM] {
        assert!(
            !table.contains(symbol.name),
            "{} is embedder-only but the table declares it",
            symbol.name
        );
    }
}

#[test]
fn runtime_import_names_are_unique() {
    let mut names = BTreeSet::new();
    for symbol in RUNTIME_SYMBOLS {
        assert!(
            names.insert(symbol.name),
            "duplicate import {}",
            symbol.name
        );
    }
}

#[test]
fn dense_tensor_transpose_signature_matches_runtime() {
    let symbol = RUNTIME_SYMBOLS
        .iter()
        .find(|symbol| symbol.name == "__faber_clif_v1_tensor_transpose")
        .expect("dense tensor transpose import");
    assert_eq!(symbol.params, &[AbiTy::I64]);
    assert_eq!(symbol.ret, Some(AbiTy::I64));
}

#[test]
fn fault_record_message_signature_is_nullable_text_pointer() {
    let symbol = &radix_mir_clif::abi::FAULT_RECORD_MESSAGE;
    assert_eq!(symbol.params, &[AbiTy::Ptr]);
    assert_eq!(symbol.ret, Some(AbiTy::Ptr));
    assert!(
        RUNTIME_SYMBOLS
            .iter()
            .any(|entry| entry.name == symbol.name)
    );
    assert_eq!(radix_mir_clif::abi::FAULT_RECORD_TEXT.params, symbol.params);
}

#[test]
fn answer_route_producer_and_list_materialization_signatures_match_runtime() {
    use AbiTy::{I32, I64, Ptr};
    let producer = &radix_mir_clif::abi::SERMO_SET_HANDLER_PRODUCER;
    assert_eq!(producer.params, &[I64, Ptr, Ptr, I64, I64, I32]);
    assert_eq!(producer.ret, Some(I64));
    let list = &radix_mir_clif::abi::SERMO_MATERIALIZE_LIST;
    assert_eq!(list.params, &[I64, Ptr, I32, I32]);
    assert_eq!(list.ret, Some(Ptr));
}

#[test]
fn rational_handle_signatures_match_runtime() {
    use AbiTy::Ptr;
    for (symbol, params, ret) in [
        (
            &radix_mir_clif::abi::RATIONAL_NEW,
            &[Ptr, Ptr][..],
            Some(Ptr),
        ),
        (&radix_mir_clif::abi::RATIONAL_RETAIN, &[Ptr][..], None),
        (&radix_mir_clif::abi::RATIONAL_RELEASE, &[Ptr][..], None),
        (
            &radix_mir_clif::abi::RATIONAL_NUMERATOR,
            &[Ptr][..],
            Some(Ptr),
        ),
        (
            &radix_mir_clif::abi::RATIONAL_DENOMINATOR,
            &[Ptr][..],
            Some(Ptr),
        ),
    ] {
        assert_eq!(symbol.params, params);
        assert_eq!(symbol.ret, ret);
        assert!(
            RUNTIME_SYMBOLS
                .iter()
                .any(|entry| entry.name == symbol.name)
        );
    }
}

#[test]
fn model_a_text_and_text_trap_signatures_match_runtime() {
    use AbiTy::{I64, Ptr};
    for (symbol, params, ret) in [
        (
            &radix_mir_clif::abi::TEXT_SLICE_FROM,
            &[Ptr, I64][..],
            Some(Ptr),
        ),
        (
            &radix_mir_clif::abi::TEXT_SLICE_BYTES,
            &[Ptr, I64, I64][..],
            Some(Ptr),
        ),
        (&radix_mir_clif::abi::TEXT_BYTE_LEN, &[Ptr][..], Some(I64)),
        (&radix_mir_clif::abi::TRAP_TEXT, &[Ptr][..], None),
        (&radix_mir_clif::abi::TRAP_CONVERSION_TEXT, &[Ptr][..], None),
    ] {
        assert_eq!(symbol.params, params, "{}", symbol.name);
        assert_eq!(symbol.ret, ret, "{}", symbol.name);
        assert!(
            RUNTIME_SYMBOLS
                .iter()
                .any(|entry| entry.name == symbol.name),
            "{} missing from RUNTIME_SYMBOLS",
            symbol.name
        );
    }
}

#[test]
fn packed_byte_list_signatures_match_runtime() {
    use AbiTy::{I8, I64, Ptr};
    for (symbol, params, ret) in [
        (
            &radix_mir_clif::abi::PACKED_BYTE_LIST_NEW,
            &[][..],
            Some(Ptr),
        ),
        (
            &radix_mir_clif::abi::PACKED_BYTE_LIST_PUSH,
            &[Ptr, I8][..],
            None,
        ),
        (
            &radix_mir_clif::abi::PACKED_BYTE_LIST_GET,
            &[Ptr, I64][..],
            Some(I64),
        ),
    ] {
        assert_eq!(symbol.params, params, "{}", symbol.name);
        assert_eq!(symbol.ret, ret, "{}", symbol.name);
        assert!(
            RUNTIME_SYMBOLS
                .iter()
                .any(|entry| entry.name == symbol.name),
            "{} missing from RUNTIME_SYMBOLS",
            symbol.name
        );
    }
}

#[test]
fn dense_tensor_to_bytes_signature_matches_runtime() {
    use AbiTy::{I32, I64, Ptr};
    let symbol = &radix_mir_clif::abi::device::TENSOR_TO_BYTES;
    assert_eq!(symbol.name, "__faber_clif_v1_tensor_to_bytes");
    assert_eq!(symbol.params, &[I64, I32, I32]);
    assert_eq!(symbol.ret, Some(Ptr));
    assert!(
        RUNTIME_SYMBOLS
            .iter()
            .any(|entry| entry.name == symbol.name),
        "{} missing from RUNTIME_SYMBOLS",
        symbol.name
    );
    let exports = runtime_exports();
    assert!(exports.contains(symbol.name));

    let packed = &radix_mir_clif::abi::device::TENSOR_TO_PACKED_BYTES;
    assert_eq!(packed.name, "__faber_clif_v1_tensor_to_packed_bytes");
    assert_eq!(packed.params, &[I64, I32, I32]);
    assert_eq!(packed.ret, Some(Ptr));
    assert!(
        RUNTIME_SYMBOLS
            .iter()
            .any(|entry| entry.name == packed.name),
        "{} missing from RUNTIME_SYMBOLS",
        packed.name
    );
    assert!(exports.contains(packed.name));
}

#[test]
fn stackless_producer_signatures_match_runtime() {
    use AbiTy::{I32, I64, Ptr};
    for (symbol, params) in [
        (
            &radix_mir_clif::abi::PRODUCER_START_STACKLESS,
            &[Ptr, Ptr][..],
        ),
        (
            &radix_mir_clif::abi::SERMO_SET_HANDLER_STACKLESS,
            &[I64, Ptr, Ptr, I64, I64, I32][..],
        ),
    ] {
        assert_eq!(symbol.params, params);
        assert_eq!(symbol.ret, Some(I64));
        assert!(
            RUNTIME_SYMBOLS
                .iter()
                .any(|entry| entry.name == symbol.name)
        );
    }
}
