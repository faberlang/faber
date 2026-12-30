//! Carrier-selection and paired-carrier bookkeeping fixtures for the immutable
//! `ref list<b8>` borrowed view. Selection is pinned by formal type and mode;
//! paired definitions keep both SSA words (kind and handle) inseparable.

use radix_mir::{MirParamMode, MirValueId};
use radix_types::{BitsWidth, TypeTable};

use super::Rep;
use super::state::FunctionCfg;

fn types_with_carrier_shapes() -> (TypeTable, Vec<radix_types::TypeId>) {
    use radix_types::SemanticMutability::{Immutable, Mutable};

    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let byte_list = types.array(byte);
    let immutable_ref = types.reference(Immutable, byte_list);
    let mutable_ref = types.reference(Mutable, byte_list);
    let wide = types.bits(BitsWidth::B16);
    let wide_list = types.array(wide);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded = types.bounded_octeti(capacity);
    let bounded_ref = types.reference(Immutable, bounded);
    let scalar_ref = types.reference(Immutable, byte);
    (
        types,
        vec![
            byte,
            byte_list,
            immutable_ref,
            mutable_ref,
            wide_list,
            bounded,
            bounded_ref,
            scalar_ref,
        ],
    )
}

/// `MirParamMode::Ref` plus an unbounded `b8` list referent selects the two-word
/// `ByteRef` carrier; every other mode or referent keeps its existing rep, and
/// the formal ABI is never inferred from anything but the declared pair.
#[test]
fn byte_list_carrier_param_rep_classification() {
    let (types, shapes) = types_with_carrier_shapes();
    let [
        _byte,
        byte_list,
        immutable_ref,
        mutable_ref,
        wide_list,
        _bounded,
        bounded_ref,
        scalar_ref,
    ] = shapes[..]
    else {
        panic!("fixture shapes");
    };

    let rep = |mode, id| {
        super::carrier_param_rep(&types, mode, radix_mir::MirType::semantic(id)).unwrap()
    };
    assert_eq!(rep(MirParamMode::Ref, immutable_ref), Rep::ByteRef);
    // Owned and mutable references keep the packed byte representation; immutable bounded
    // byte references share the two-word `ByteRef` carrier with unbounded ones.
    assert_eq!(rep(MirParamMode::Owned, byte_list), Rep::PackedBytes);
    assert_eq!(rep(MirParamMode::Ref, byte_list), Rep::ByteRef);
    assert_eq!(rep(MirParamMode::MutRef, mutable_ref), Rep::PackedBytes);
    assert_eq!(rep(MirParamMode::Ref, mutable_ref), Rep::PackedBytes);
    assert_eq!(rep(MirParamMode::Move, byte_list), Rep::PackedBytes);
    assert_eq!(rep(MirParamMode::Ref, bounded_ref), Rep::ByteRef);
    assert_eq!(rep(MirParamMode::Owned, _bounded), Rep::PackedBytes);
    // Non-`b8` element lists and scalar referents never become carriers.
    assert_eq!(rep(MirParamMode::Ref, wide_list), Rep::List);
    assert_eq!(rep(MirParamMode::Ref, scalar_ref), Rep::Bits(BitsWidth::B8));
}

/// `param_value_type` keeps the reference itself for immutable unbounded and bounded
/// byte-list refs so function-value signatures can see the borrowed carrier, and still
/// strips every other reference (including mutable refs).
#[test]
fn byte_list_carrier_param_value_type_preserves_ref_identity() {
    let (types, shapes) = types_with_carrier_shapes();
    let [
        byte,
        byte_list,
        immutable_ref,
        mutable_ref,
        _wide_list,
        _bounded,
        bounded_ref,
        scalar_ref,
    ] = shapes[..]
    else {
        panic!("fixture shapes");
    };

    assert_eq!(
        super::param_value_type(&types, immutable_ref),
        immutable_ref
    );
    assert_eq!(super::param_value_type(&types, bounded_ref), bounded_ref);
    assert_eq!(super::param_value_type(&types, byte_list), byte_list);
    // Every other reference still strips to its referent.
    assert_eq!(super::param_value_type(&types, mutable_ref), byte_list);
    // A scalar referent also strips, so the function-value path never sees a carrier.
    assert_eq!(super::param_value_type(&types, scalar_ref), byte);
}

#[test]
fn byte_list_carrier_function_value_formals_match_direct_representations() {
    use radix_types::{ParamType, SemanticParamMode};
    let (types, shapes) = types_with_carrier_shapes();
    for (id, expected) in [
        (shapes[1], Rep::ByteRef),
        (shapes[2], Rep::ByteRef),
        (shapes[3], Rep::PackedBytes),
        (shapes[6], Rep::ByteRef),
    ] {
        let formal = ParamType {
            ty: id,
            mode: SemanticParamMode::Ref,
            optional: false,
            sponte: false,
        };
        assert_eq!(
            super::function_param_rep(&types, &formal).unwrap(),
            expected
        );
        assert_eq!(
            super::carrier_param_rep(&types, MirParamMode::Ref, radix_mir::MirType::semantic(id))
                .unwrap(),
            expected
        );
    }
}

/// A paired definition records both words and `value_pair` returns them together;
/// a scalar definition never reports a second word, and `value` keeps its contract.
#[test]
fn byte_list_carrier_value_pair_roundtrip() {
    let (_, shapes) = types_with_carrier_shapes();
    let [immutable_ref, ..] = shapes[2..] else {
        panic!("fixture shapes");
    };
    let ty = radix_mir::MirType::semantic(immutable_ref);
    let mut cfg: FunctionCfg<u32, u32> = FunctionCfg::default();

    cfg.define_value_pair(MirValueId(1), Some(10), Some(11), Rep::ByteRef, ty);
    assert_eq!(
        cfg.value_pair(MirValueId(1)),
        Some((Some(10), Some(11), Rep::ByteRef))
    );
    // Neither word is available through the scalar lookup.
    assert_eq!(cfg.value(MirValueId(1)), None);
    assert_eq!(cfg.value_ty(MirValueId(1)), Some(ty));

    // Scalar definitions keep a `None` second word rather than a half carrier.
    cfg.define_value(MirValueId(2), Some(20), Rep::List, ty);
    assert_eq!(
        cfg.value_pair(MirValueId(2)),
        Some((Some(20), None, Rep::List))
    );

    // A pair that lost its second word is not reported as a complete pair.
    cfg.define_value_pair(MirValueId(3), Some(30), None, Rep::ByteRef, ty);
    assert_eq!(
        cfg.value_pair(MirValueId(3)),
        Some((Some(30), None, Rep::ByteRef))
    );
    assert_eq!(cfg.value_pair(MirValueId(4)), None);
}

mod execution {
    use crate::lower::{ProgramInput, lower_program_jit};
    use crate::{StructMeta, abi};
    use radix_lexer::{Interner, Span};
    use radix_mir::*;
    use radix_types::{BitsWidth, Primitive, TypeTable};
    use std::ffi::c_void;

    unsafe extern "C" fn boundary(_: *const c_void) {}
    unsafe extern "C" fn tokens(
        _: *const c_void,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
    ) {
    }
    unsafe extern "C" fn trap(_: *const c_void, _: *const u8, _: i64) {
        std::process::exit(92)
    }
    unsafe extern "C" fn trap_text(_: *const c_void, _: *const u8) {
        std::process::exit(92)
    }
    unsafe extern "C" fn trap_conversion_fault(
        _: *const c_void,
        _: *const u8,
        _: *const u8,
        _: i8,
    ) {
        std::process::exit(92)
    }
    thread_local! {
        static LISTS: std::cell::RefCell<Vec<Box<Vec<i64>>>> = const { std::cell::RefCell::new(Vec::new()) };
        static PACKED: std::cell::RefCell<Vec<Box<StubPacked>>> = const { std::cell::RefCell::new(Vec::new()) };
        static PACKED_BUFS: std::cell::RefCell<Vec<Box<[u8]>>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    #[repr(C)]
    struct StubPacked {
        items: *mut u8,
        len: usize,
        cap: usize,
    }
    unsafe fn packed_slice<'a>(handle: i64) -> &'a [u8] {
        let header = unsafe { &*(handle as *const StubPacked) };
        unsafe { std::slice::from_raw_parts(header.items, header.len) }
    }
    fn alloc_packed(bytes: &[u8]) -> i64 {
        let cap = bytes.len().max(8);
        let mut backing = vec![0_u8; cap].into_boxed_slice();
        backing[..bytes.len()].copy_from_slice(bytes);
        let items = backing.as_mut_ptr();
        PACKED_BUFS.with(|bufs| bufs.borrow_mut().push(backing));
        PACKED.with(|lists| {
            let mut header = Box::new(StubPacked {
                items,
                len: bytes.len(),
                cap,
            });
            let ptr = (&mut *header as *mut StubPacked) as i64;
            lists.borrow_mut().push(header);
            ptr
        })
    }
    unsafe extern "C" fn packed_new(_: *const c_void) -> i64 {
        alloc_packed(&[])
    }
    unsafe extern "C" fn packed_with_capacity(_: *const c_void, cap: i64) -> i64 {
        let cap = usize::try_from(cap).unwrap_or(0).max(8);
        let mut backing = vec![0_u8; cap].into_boxed_slice();
        let items = backing.as_mut_ptr();
        PACKED_BUFS.with(|bufs| bufs.borrow_mut().push(backing));
        PACKED.with(|lists| {
            let mut header = Box::new(StubPacked { items, len: 0, cap });
            let ptr = (&mut *header as *mut StubPacked) as i64;
            lists.borrow_mut().push(header);
            ptr
        })
    }
    unsafe extern "C" fn packed_push(_: *const c_void, ptr: *mut StubPacked, byte: i8) {
        let header = unsafe { &mut *ptr };
        if header.len == header.cap {
            let new_cap = header.cap.max(8) * 2;
            let mut backing = vec![0_u8; new_cap].into_boxed_slice();
            let old = unsafe { std::slice::from_raw_parts(header.items, header.len) };
            backing[..header.len].copy_from_slice(old);
            header.items = backing.as_mut_ptr();
            header.cap = new_cap;
            PACKED_BUFS.with(|bufs| bufs.borrow_mut().push(backing));
        }
        unsafe { *header.items.add(header.len) = byte as u8 };
        header.len += 1;
    }
    unsafe extern "C" fn packed_len(_: *const c_void, ptr: *const StubPacked) -> i64 {
        unsafe { (*ptr).len as i64 }
    }
    unsafe extern "C" fn packed_get(_: *const c_void, ptr: *const StubPacked, index: i64) -> i64 {
        let bytes = unsafe { packed_slice(ptr as i64) };
        match usize::try_from(index).ok().and_then(|i| bytes.get(i)) {
            Some(b) => i64::from(*b),
            None => std::process::exit(91),
        }
    }
    unsafe extern "C" fn packed_get_opt(
        _: *const c_void,
        ptr: *const StubPacked,
        index: i64,
    ) -> i64 {
        let bytes = unsafe { packed_slice(ptr as i64) };
        match usize::try_from(index).ok().and_then(|i| bytes.get(i)) {
            Some(b) => i64::from(*b),
            None => 0,
        }
    }
    unsafe extern "C" fn packed_from_list(_: *const c_void, list: *const Vec<i64>) -> i64 {
        let bytes: Vec<u8> = unsafe { &*list }.iter().map(|v| *v as u8).collect();
        alloc_packed(&bytes)
    }
    unsafe extern "C" fn packed_to_list(arena: *const c_void, ptr: *const StubPacked) -> i64 {
        let bytes = unsafe { packed_slice(ptr as i64) };
        let list = unsafe { list_new(arena) };
        unsafe { &mut *(list as *mut Vec<i64>) }.extend(bytes.iter().map(|b| i64::from(*b)));
        list
    }
    unsafe extern "C" fn packed_decode(_: *const c_void, ptr: *const StubPacked, mode: i32) -> i64 {
        assert_eq!(unsafe { packed_slice(ptr as i64) }, b"hello");
        assert_eq!(mode, 8);
        note_helper(2048);
        777
    }
    unsafe extern "C" fn packed_to_text(_: *const c_void, ptr: *const StubPacked, _: i32) -> i64 {
        assert_eq!(unsafe { packed_slice(ptr as i64) }, &[1, 2, 3]);
        777
    }
    unsafe extern "C" fn packed_slice_carrier(
        _: *const c_void,
        kind: i64,
        handle: i64,
        start: i64,
        end: i64,
    ) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        let bit = match (start, end) {
            (1, 4) => 4,
            (0, 2) => 32,
            (3, 5) => 64,
            (2, 5) => 128,
            (0, i64::MAX) => 1024,
            _ => panic!("bad slice"),
        };
        note_helper(bit);
        if bit == 1024 {
            alloc_packed(b"hello")
        } else {
            alloc_packed(&[])
        }
    }
    unsafe extern "C" fn packed_reversed_carrier(_: *const c_void, kind: i64, handle: i64) -> i64 {
        if kind == 1 {
            assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
            note_helper(256);
            return alloc_packed(&[]);
        }
        assert_eq!(kind, abi::BYTE_LIST_CARRIER_PACKED);
        let bytes: Vec<u8> = unsafe { packed_slice(handle) }
            .iter()
            .copied()
            .rev()
            .collect();
        alloc_packed(&bytes)
    }
    unsafe extern "C" fn packed_sorted_carrier(_: *const c_void, kind: i64, handle: i64) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        note_helper(8);
        alloc_packed(&[])
    }
    unsafe extern "C" fn packed_appended_carrier(
        _: *const c_void,
        kind: i64,
        handle: i64,
        byte: i64,
    ) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        assert_eq!(byte, i64::from(b'e'));
        note_helper(16);
        alloc_packed(&[])
    }
    unsafe extern "C" fn list_new(_: *const c_void) -> i64 {
        LISTS.with(|lists| {
            let mut list = Box::new(Vec::new());
            let ptr = (&mut *list as *mut Vec<i64>) as i64;
            lists.borrow_mut().push(list);
            ptr
        })
    }
    unsafe extern "C" fn list_push(_: *const c_void, list: *mut Vec<i64>, _: i32, value: i64) {
        unsafe { &mut *list }.push(value);
    }
    unsafe extern "C" fn list_get(_: *const c_void, list: *const Vec<i64>, index: i64) -> i64 {
        (unsafe { &*list })[index as usize]
    }
    unsafe extern "C" fn byte_get(_: *const c_void, kind: i64, handle: i64, index: i64) -> i64 {
        if kind == 1 {
            let length = unsafe { *(handle as *const i64) } as usize;
            let bytes = unsafe { std::slice::from_raw_parts((handle as *const u8).add(8), length) };
            assert_eq!(bytes, b"hello");
            assert_eq!(index, 1);
            TEXT_GET_CALLED.with(|called| called.set(true));
            return i64::from(bytes[index as usize]);
        }
        if kind == abi::BYTE_LIST_CARRIER_PACKED {
            let bytes = unsafe { packed_slice(handle) };
            return match usize::try_from(index).ok().and_then(|i| bytes.get(i)) {
                Some(value) => i64::from(*value),
                None => std::process::exit(91),
            };
        }
        assert_eq!(kind, 0);
        let list = unsafe { &*(handle as *const Vec<i64>) };
        match usize::try_from(index).ok().and_then(|i| list.get(i)) {
            Some(value) => *value,
            None => std::process::exit(91),
        }
    }
    unsafe extern "C" fn byte_get_opt(_: *const c_void, kind: i64, handle: i64, index: i64) -> i64 {
        if kind == 1 {
            assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
            assert_eq!(index, 99);
            note_helper(512);
            return 0;
        }
        if kind == abi::BYTE_LIST_CARRIER_PACKED {
            let bytes = unsafe { packed_slice(handle) };
            assert!(
                usize::try_from(index)
                    .ok()
                    .and_then(|i| bytes.get(i))
                    .is_none()
            );
            return 0;
        }
        assert_eq!(kind, 0);
        let list = unsafe { &*(handle as *const Vec<i64>) };
        assert!(
            usize::try_from(index)
                .ok()
                .and_then(|i| list.get(i))
                .is_none()
        );
        0
    }
    unsafe extern "C" fn byte_reversed(arena: *const c_void, kind: i64, handle: i64) -> i64 {
        if kind == 1 {
            assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
            note_helper(256);
            return unsafe { list_new(arena) };
        }
        assert_eq!(kind, 0);
        let list = unsafe { &*(handle as *const Vec<i64>) };
        let copy = unsafe { list_new(arena) };
        unsafe { &mut *(copy as *mut Vec<i64>) }.extend(list.iter().rev());
        copy
    }
    unsafe extern "C" fn sorted_by_keys(
        arena: *const c_void,
        list: *const Vec<i64>,
        keys: *const Vec<i64>,
    ) -> i64 {
        assert_eq!(unsafe { &*keys }.as_slice(), &[1, 2, 3]);
        let copy = unsafe { list_new(arena) };
        unsafe { &mut *(copy as *mut Vec<i64>) }.extend(unsafe { &*list }.iter().copied());
        copy
    }
    unsafe extern "C" fn byte_read(
        _: *const c_void,
        kind: i64,
        handle: i64,
        width: i32,
        flags: i32,
    ) -> i64 {
        assert_eq!(width, 8);
        assert_eq!(flags, 0);
        if kind == 1 {
            let length = unsafe { *(handle as *const i64) } as usize;
            let bytes = unsafe { std::slice::from_raw_parts((handle as *const u8).add(8), length) };
            assert_eq!(bytes, b"\x07\0\0\0\0\0\0\0");
            return 7;
        }
        if kind == abi::BYTE_LIST_CARRIER_PACKED {
            let bytes = unsafe { packed_slice(handle) };
            return bytes
                .iter()
                .take(8)
                .enumerate()
                .fold(0_i64, |v, (i, byte)| v | (i64::from(*byte) << (8 * i)));
        }
        assert_eq!(kind, 0);
        let list = unsafe { &*(handle as *const Vec<i64>) };
        list.iter()
            .take(8)
            .enumerate()
            .fold(0_i64, |v, (i, byte)| v | (byte << (8 * i)))
    }
    unsafe extern "C" fn text_from_list(_: *const c_void, list: *const Vec<i64>, _: i32) -> i64 {
        assert_eq!(unsafe { &*list }.as_slice(), &[1, 2, 3]);
        777
    }
    unsafe extern "C" fn open_console(_: *const c_void, route: *const u8, len: i64) -> i64 {
        assert_eq!(
            unsafe { std::slice::from_raw_parts(route, len as usize) },
            b"consolum:dic"
        );
        42
    }
    unsafe extern "C" fn send_text(_: *const c_void, handle: i64, tag: i32, text: i64) -> i8 {
        assert_eq!(handle, 42);
        assert_eq!(i64::from(tag), abi::TAG_TEXT);
        assert_eq!(text, 777);
        1
    }
    unsafe extern "C" fn byte_len(_: *const c_void, kind: i64, handle: i64) -> i64 {
        if kind == abi::BYTE_LIST_CARRIER_PACKED {
            assert_ne!(handle, 0);
            unsafe { (*(handle as *const StubPacked)).len as i64 }
        } else if kind == 0 {
            assert_ne!(handle, 0);
            (unsafe { &*(handle as *const Vec<i64>) }).len() as i64
        } else {
            assert_eq!(kind, 1);
            // SAFETY: text literals are live header-prefixed bytes in the JIT image.
            unsafe { *(handle as *const i64) }
        }
    }
    thread_local! { static TEXT_GET_CALLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
    thread_local! { static TEXT_HELPERS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
    unsafe fn text_bytes<'a>(kind: i64, handle: i64) -> &'a [u8] {
        assert_eq!(kind, 1);
        let length = unsafe { *(handle as *const i64) } as usize;
        unsafe { std::slice::from_raw_parts((handle as *const u8).add(8), length) }
    }
    fn note_helper(bit: u32) {
        TEXT_HELPERS.with(|seen| seen.set(seen.get() | bit));
    }
    unsafe extern "C" fn byte_contains(_: *const c_void, kind: i64, handle: i64, byte: i64) -> i8 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        assert_eq!(byte, i64::from(b'e'));
        note_helper(1);
        1
    }
    unsafe extern "C" fn byte_compare(
        _: *const c_void,
        kind: i64,
        handle: i64,
        other_kind: i64,
        other: i64,
    ) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        assert_eq!(unsafe { text_bytes(other_kind, other) }, b"hello");
        note_helper(2);
        0
    }
    unsafe extern "C" fn byte_slice(
        arena: *const c_void,
        kind: i64,
        handle: i64,
        start: i64,
        end: i64,
    ) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        let bit = match (start, end) {
            (1, 4) => 4,
            (0, 2) => 32,
            (3, 5) => 64,
            (2, 5) => 128,
            (0, i64::MAX) => 1024,
            _ => panic!("bad slice"),
        };
        note_helper(bit);
        let list = unsafe { list_new(arena) };
        if bit == 1024 {
            unsafe { &mut *(list as *mut Vec<i64>) }.extend(b"hello".iter().map(|b| i64::from(*b)));
        }
        list
    }
    unsafe extern "C" fn list_decode(_: *const c_void, list: *const Vec<i64>, mode: i32) -> i64 {
        assert_eq!(unsafe { &*list }.as_slice(), &[104, 101, 108, 108, 111]);
        assert_eq!(mode, 8);
        note_helper(2048);
        777
    }
    unsafe extern "C" fn byte_sorted(arena: *const c_void, kind: i64, handle: i64) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        note_helper(8);
        unsafe { list_new(arena) }
    }
    unsafe extern "C" fn byte_appended(
        arena: *const c_void,
        kind: i64,
        handle: i64,
        byte: i64,
    ) -> i64 {
        assert_eq!(unsafe { text_bytes(kind, handle) }, b"hello");
        assert_eq!(byte, i64::from(b'e'));
        note_helper(16);
        unsafe { list_new(arena) }
    }
    fn place(id: u32) -> MirOperand {
        MirOperand::Place(MirPlace::local(MirLocalId(id)))
    }
    fn local(id: u32, ty: MirType) -> MirLocal {
        MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span: Span::default(),
        }
    }
    fn param(id: u32, ty: MirType, mode: MirParamMode) -> MirParam {
        MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode,
            span: Span::default(),
        }
    }
    fn stmt(kind: MirStatementKind) -> MirStatement {
        MirStatement {
            kind,
            span: Span::default(),
        }
    }
    fn assign(id: u32, value_id: u32, operand: MirOperand, ty: MirType) -> MirStatement {
        stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(id)),
            value: MirValue {
                id: MirValueId(value_id),
                kind: MirValueKind::Operand(operand),
                ty,
                span: Span::default(),
            },
        })
    }
    fn function(
        id: u32,
        params: Vec<MirParam>,
        locals: Vec<MirLocal>,
        blocks: Vec<MirBlock>,
        return_ty: MirType,
    ) -> MirFunction {
        MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            params,
            locals,
            temps: Vec::new(),
            blocks,
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }
    }
    fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
        MirBlock {
            id: MirBlockId(id),
            statements,
            terminator: MirTerminator {
                kind,
                span: Span::default(),
            },
            span: Span::default(),
        }
    }
    fn call(dest: u32, function: u32, args: Vec<MirOperand>) -> MirStatement {
        stmt(MirStatementKind::Call {
            destination: Some(MirPlace::local(MirLocalId(dest))),
            callee: MirCallee::Function(MirFunctionId(function)),
            args,
        })
    }
    fn len(dest: u32, arg: MirOperand, ty: MirType) -> MirStatement {
        stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                args: vec![arg],
                return_ty: ty,
            },
        })
    }
    fn run(program: &MirProgram, types: &TypeTable, interner: &Interner) -> i32 {
        let structs = StructMeta::default();
        let input = ProgramInput {
            structs: &structs,
            program,
            types,
            interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let runtime = [
            (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
            (abi::CALL_ENTER.name, boundary as *const u8),
            (abi::CALL_LEAVE.name, boundary as *const u8),
            (abi::LIST_NEW.name, list_new as *const u8),
            (abi::LIST_PUSH.name, list_push as *const u8),
            (abi::LIST_GET.name, list_get as *const u8),
            (abi::LIST_SORTED_BY_KEYS.name, sorted_by_keys as *const u8),
            (abi::LIST_DECODE.name, list_decode as *const u8),
            (abi::TRAP.name, trap as *const u8),
            (abi::TRAP_TEXT.name, trap_text as *const u8),
            (abi::TRAP_CONVERSION.name, trap as *const u8),
            (abi::TRAP_CONVERSION_TEXT.name, trap_text as *const u8),
            (
                abi::TRAP_CONVERSION_FAULT.name,
                trap_conversion_fault as *const u8,
            ),
            (abi::BYTE_LIST_LEN.name, byte_len as *const u8),
            (abi::BYTE_LIST_GET.name, byte_get as *const u8),
            (abi::BYTE_LIST_GET_OPT.name, byte_get_opt as *const u8),
            (abi::BYTE_LIST_REVERSED.name, byte_reversed as *const u8),
            (abi::BYTE_LIST_CONTAINS.name, byte_contains as *const u8),
            (abi::BYTE_LIST_COMPARE.name, byte_compare as *const u8),
            (abi::BYTE_LIST_SLICE.name, byte_slice as *const u8),
            (abi::BYTE_LIST_SORTED.name, byte_sorted as *const u8),
            (abi::BYTE_LIST_APPENDED.name, byte_appended as *const u8),
            (abi::BYTE_LIST_READ_SCALAR.name, byte_read as *const u8),
            (abi::PACKED_BYTE_LIST_NEW.name, packed_new as *const u8),
            (
                abi::PACKED_BYTE_LIST_WITH_CAPACITY.name,
                packed_with_capacity as *const u8,
            ),
            (abi::PACKED_BYTE_LIST_PUSH.name, packed_push as *const u8),
            (abi::PACKED_BYTE_LIST_LEN.name, packed_len as *const u8),
            (abi::PACKED_BYTE_LIST_GET.name, packed_get as *const u8),
            (
                abi::PACKED_BYTE_LIST_GET_OPT.name,
                packed_get_opt as *const u8,
            ),
            (
                abi::PACKED_BYTE_LIST_FROM_LIST.name,
                packed_from_list as *const u8,
            ),
            (
                abi::PACKED_BYTE_LIST_TO_LIST.name,
                packed_to_list as *const u8,
            ),
            (
                abi::PACKED_BYTE_LIST_DECODE.name,
                packed_decode as *const u8,
            ),
            (
                abi::PACKED_BYTE_LIST_TO_TEXT.name,
                packed_to_text as *const u8,
            ),
            (
                abi::BYTE_LIST_SLICE_PACKED.name,
                packed_slice_carrier as *const u8,
            ),
            (
                abi::BYTE_LIST_REVERSED_PACKED.name,
                packed_reversed_carrier as *const u8,
            ),
            (
                abi::BYTE_LIST_SORTED_PACKED.name,
                packed_sorted_carrier as *const u8,
            ),
            (
                abi::BYTE_LIST_APPENDED_PACKED.name,
                packed_appended_carrier as *const u8,
            ),
            (abi::TEXT_FROM_LIST.name, text_from_list as *const u8),
            (abi::SERMO_OPEN.name, open_console as *const u8),
            (abi::SERMO_SEND.name, send_text as *const u8),
        ];
        let jit = lower_program_jit(&input, &runtime).expect("carrier MIR lowers");
        // SAFETY: the test stubs do not dereference the null arena; literals remain live in jit.
        unsafe { (jit.incipit())(std::ptr::null()) }
    }

    #[test]
    fn byte_list_carrier_direct_call_trailing_scalar_and_return() {
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list = MirType::semantic(types.array(byte));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let callee = function(
            1,
            vec![
                param(0, list, MirParamMode::Ref),
                param(1, number, MirParamMode::Owned),
            ],
            vec![
                local(0, list),
                local(1, number),
                local(2, number),
                local(3, number),
            ],
            vec![block(
                0,
                vec![
                    len(2, place(0), number),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(3)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: place(2),
                                rhs: place(1),
                            },
                            ty: number,
                            span: Span::default(),
                        },
                    }),
                ],
                MirTerminatorKind::Return(Some(place(3))),
            )],
            number,
        );
        let entry = function(
            0,
            vec![],
            vec![local(0, list), local(1, number)],
            vec![block(
                0,
                vec![
                    stmt(MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list,
                            fields: MirAggregateFields::Ordered(
                                [1, 2, 3]
                                    .into_iter()
                                    .map(|n| {
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Int(n),
                                        ))
                                    })
                                    .collect(),
                            ),
                        },
                    }),
                    call(
                        1,
                        1,
                        vec![place(0), MirOperand::Constant(MirConstant::Int(12))],
                    ),
                ],
                MirTerminatorKind::Return(Some(place(1))),
            )],
            number,
        );
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry, callee]
                },
                &types,
                &Interner::new()
            ),
            15
        );
    }
    #[test]
    fn byte_list_carrier_mixed_join_direct_indirect_return() {
        use radix_types::{FuncSig, ParamType, SemanticMutability, SemanticParamMode};
        for text in [false, true] {
            let mut types = TypeTable::new();
            let byte = types.bits(BitsWidth::B8);
            let list_id = types.array(byte);
            let reference_id = types.reference(SemanticMutability::Immutable, list_id);
            let list = MirType::semantic(list_id);
            let reference = MirType::semantic(reference_id);
            let number = MirType::semantic(types.primitive(Primitive::Int));
            let function_ty = MirType::semantic(types.function(FuncSig {
                type_params: vec![],
                params: vec![ParamType {
                    ty: list_id,
                    mode: SemanticParamMode::Ref,
                    optional: false,
                    sponte: false,
                }],
                ret: reference_id,
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            }));
            let identity = function(
                1,
                vec![param(0, list, MirParamMode::Ref)],
                vec![local(0, list)],
                vec![block(0, vec![], MirTerminatorKind::Return(Some(place(0))))],
                reference,
            );
            let mut interner = Interner::new();
            let string = interner.intern("hello");
            let entry = function(
                0,
                vec![],
                vec![
                    local(0, list),
                    local(1, reference),
                    local(2, reference),
                    local(3, function_ty),
                    local(4, reference),
                    local(5, number),
                ],
                vec![
                    block(
                        0,
                        vec![stmt(MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: list,
                                fields: MirAggregateFields::Ordered(
                                    [1, 2, 3]
                                        .into_iter()
                                        .map(|n| {
                                            MirAggregateItem::Operand(MirOperand::Constant(
                                                MirConstant::Int(n),
                                            ))
                                        })
                                        .collect(),
                                ),
                            },
                        })],
                        MirTerminatorKind::Branch {
                            condition: MirOperand::Constant(MirConstant::Bool(text)),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(2),
                        },
                    ),
                    block(
                        1,
                        vec![assign(
                            1,
                            1,
                            MirOperand::Constant(MirConstant::String(string)),
                            reference,
                        )],
                        MirTerminatorKind::Goto(MirBlockId(3)),
                    ),
                    block(
                        2,
                        vec![assign(1, 2, place(0), reference)],
                        MirTerminatorKind::Goto(MirBlockId(3)),
                    ),
                    block(
                        3,
                        vec![
                            call(2, 1, vec![place(1)]),
                            assign(
                                3,
                                3,
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                                function_ty,
                            ),
                            stmt(MirStatementKind::Call {
                                destination: Some(MirPlace::local(MirLocalId(4))),
                                callee: MirCallee::Value(place(3)),
                                args: vec![place(2)],
                            }),
                            len(5, place(4), number),
                        ],
                        MirTerminatorKind::Return(Some(place(5))),
                    ),
                ],
                number,
            );
            assert_eq!(
                run(
                    &MirProgram {
                        functions: vec![entry, identity]
                    },
                    &types,
                    &interner
                ),
                if text { 5 } else { 3 }
            );
        }
    }

    #[test]
    fn byte_list_carrier_failable_direct_and_indirect_exits() {
        use radix_types::{FuncSig, ParamType, SemanticMutability, SemanticParamMode};
        for indirect in [false, true] {
            for fails in [false, true] {
                let mut types = TypeTable::new();
                let byte = types.bits(BitsWidth::B8);
                let list_id = types.array(byte);
                let reference_id = types.reference(SemanticMutability::Immutable, list_id);
                let list = MirType::semantic(list_id);
                let reference = MirType::semantic(reference_id);
                let number_id = types.primitive(Primitive::Int);
                let number = MirType::semantic(number_id);
                let function_ty = MirType::semantic(types.function(FuncSig {
                    type_params: vec![],
                    params: vec![ParamType {
                        ty: list_id,
                        mode: SemanticParamMode::Ref,
                        optional: false,
                        sponte: false,
                    }],
                    ret: reference_id,
                    err: Some(number_id),
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                }));
                let mut callee = function(
                    1,
                    vec![param(0, list, MirParamMode::Ref)],
                    vec![local(0, list)],
                    vec![block(
                        0,
                        vec![],
                        if fails {
                            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(
                                77,
                            )))
                        } else {
                            MirTerminatorKind::Return(Some(place(0)))
                        },
                    )],
                    reference,
                );
                callee.error_ty = Some(number);
                let mut statements = vec![stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list,
                        fields: MirAggregateFields::Ordered(
                            [1, 2, 3]
                                .into_iter()
                                .map(|n| {
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(n),
                                    ))
                                })
                                .collect(),
                        ),
                    },
                })];
                let target = if indirect {
                    statements.push(assign(
                        3,
                        0,
                        MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                        function_ty,
                    ));
                    MirCallee::Value(place(3))
                } else {
                    MirCallee::Function(MirFunctionId(1))
                };
                let entry = function(
                    0,
                    vec![],
                    vec![
                        local(0, list),
                        local(1, reference),
                        local(2, number),
                        local(3, function_ty),
                        local(4, number),
                    ],
                    vec![
                        block(
                            0,
                            statements,
                            MirTerminatorKind::TryCall {
                                destination: Some(MirPlace::local(MirLocalId(1))),
                                callee: target,
                                args: vec![place(0)],
                                ok_block: MirBlockId(1),
                                error_place: MirPlace::local(MirLocalId(2)),
                                error_block: MirBlockId(2),
                            },
                        ),
                        block(
                            1,
                            vec![len(4, place(1), number)],
                            MirTerminatorKind::Return(Some(place(4))),
                        ),
                        block(2, vec![], MirTerminatorKind::Return(Some(place(2)))),
                    ],
                    number,
                );
                assert_eq!(
                    run(
                        &MirProgram {
                            functions: vec![entry, callee]
                        },
                        &types,
                        &Interner::new()
                    ),
                    if fails { 77 } else { 3 }
                );
            }
        }
    }

    fn indexed_program(index: i64, optional: bool) -> (MirProgram, TypeTable) {
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte_id = types.bits(BitsWidth::B8);
        let list_id = types.array(byte_id);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let list = MirType::semantic(list_id);
        let element = MirType::semantic(if optional {
            types.option(byte_id)
        } else {
            byte_id
        });
        let boolean = MirType::semantic(types.primitive(Primitive::Bool));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let mut statements = vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list,
                    fields: MirAggregateFields::Ordered(
                        [1, 2, 3]
                            .into_iter()
                            .map(|n| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                            })
                            .collect(),
                    ),
                },
            }),
            assign(1, 0, place(0), reference),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                    args: vec![place(1), MirOperand::Constant(MirConstant::Int(index))],
                    return_ty: element,
                },
            }),
        ];
        if optional {
            statements.push(stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Option(MirOptionOp::IsNil(place(2))),
                    ty: boolean,
                    span: Span::default(),
                },
            }));
        }
        let terminator = if optional {
            MirTerminatorKind::Branch {
                condition: place(3),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            }
        } else {
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0))))
        };
        let entry = function(
            0,
            vec![],
            vec![
                local(0, list),
                local(1, reference),
                local(2, element),
                local(3, boolean),
            ],
            vec![
                block(0, statements, terminator),
                block(
                    1,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
                ),
                block(
                    2,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
                ),
            ],
            number,
        );
        (
            MirProgram {
                functions: vec![entry],
            },
            types,
        )
    }

    #[test]
    fn byte_list_carrier_text_decode_materializes_before_list_decode() {
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let text_ty = MirType::semantic(types.primitive(Primitive::String));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let mut interner = Interner::new();
        let text = interner.intern("hello");
        let entry = function(
            0,
            vec![],
            vec![local(0, reference), local(1, text_ty)],
            vec![block(
                0,
                vec![
                    assign(
                        0,
                        0,
                        MirOperand::Constant(MirConstant::String(text)),
                        reference,
                    ),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: reference,
                                target_ty: text_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![place(0)],
                            return_ty: text_ty,
                        },
                    }),
                ],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
            )],
            number,
        );
        TEXT_HELPERS.with(|seen| seen.set(0));
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry]
                },
                &types,
                &interner
            ),
            0
        );
        TEXT_HELPERS.with(|seen| assert_eq!(seen.get(), 3072));
    }

    #[test]
    fn byte_list_carrier_does_not_change_owned_formal_abi() {
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let list = MirType::semantic(list_id);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let mut interner = Interner::new();
        let text = interner.intern("hello");
        let callee = function(
            1,
            vec![param(0, list, MirParamMode::Owned)],
            vec![local(0, list)],
            vec![block(
                0,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
            )],
            number,
        );
        let entry = function(
            0,
            vec![],
            vec![local(0, reference), local(1, number)],
            vec![block(
                0,
                vec![
                    assign(
                        0,
                        0,
                        MirOperand::Constant(MirConstant::String(text)),
                        reference,
                    ),
                    call(1, 1, vec![place(0)]),
                ],
                MirTerminatorKind::Return(Some(place(1))),
            )],
            number,
        );
        let program = MirProgram {
            functions: vec![entry, callee],
        };
        let structs = StructMeta::default();
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let error = match lower_program_jit(&input, &[]) {
            Ok(_) => panic!("borrow silently crossed owned ABI"),
            Err(error) => error,
        };
        assert!(format!("{error:?}").contains("byte-list carrier in scalar operand"));
    }

    #[test]
    fn byte_list_carrier_generator_call_keeps_trailing_argument() {
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let list = MirType::semantic(list_id);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let unit = MirType::semantic(types.primitive(Primitive::Void));
        let element = MirType::semantic(byte);
        let mut generator = function(
            1,
            vec![
                param(0, list, MirParamMode::Ref),
                param(1, number, MirParamMode::Owned),
            ],
            vec![local(0, list), local(1, number), local(2, element)],
            vec![block(
                0,
                vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                        args: vec![place(0), place(1)],
                        return_ty: element,
                    },
                })],
                MirTerminatorKind::Return(None),
            )],
            unit,
        );
        generator.is_generator = true;
        generator.source = Some(radix_hir::DefId(1));
        let mut interner = Interner::new();
        let text = interner.intern("hello");
        let entry = function(
            0,
            vec![],
            vec![local(0, reference), local(1, list)],
            vec![block(
                0,
                vec![
                    assign(
                        0,
                        0,
                        MirOperand::Constant(MirConstant::String(text)),
                        reference,
                    ),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                                callee: radix_hir::DefId(1),
                                stepped: false,
                            }),
                            args: vec![place(0), MirOperand::Constant(MirConstant::Int(1))],
                            return_ty: list,
                        },
                    }),
                ],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
            )],
            number,
        );
        TEXT_GET_CALLED.with(|called| called.set(false));
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry, generator]
                },
                &types,
                &interner
            ),
            0
        );
        TEXT_GET_CALLED.with(|called| assert!(called.get()));
    }

    #[test]
    fn byte_list_carrier_text_collection_helpers() {
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let list = MirType::semantic(list_id);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let boolean = MirType::semantic(types.primitive(Primitive::Bool));
        let optional = MirType::semantic(types.option(byte));
        let mut interner = Interner::new();
        let text = interner.intern("hello");
        let item = || MirOperand::Constant(MirConstant::Int(i64::from(b'e')));
        let count = |n| MirOperand::Constant(MirConstant::Int(n));
        let mut statements = vec![assign(
            0,
            0,
            MirOperand::Constant(MirConstant::String(text)),
            reference,
        )];
        for (destination, op, args, ty) in [
            (
                1,
                MirCollectionOp::Contains,
                vec![place(0), item()],
                boolean,
            ),
            (
                2,
                MirCollectionOp::Compare,
                vec![place(0), place(0)],
                number,
            ),
            (
                3,
                MirCollectionOp::Slice,
                vec![place(0), count(1), count(4)],
                list,
            ),
            (3, MirCollectionOp::Take, vec![place(0), count(2)], list),
            (3, MirCollectionOp::TakeLast, vec![place(0), count(2)], list),
            (
                3,
                MirCollectionOp::DropFirst,
                vec![place(0), count(2)],
                list,
            ),
            (3, MirCollectionOp::Sort, vec![place(0)], list),
            (3, MirCollectionOp::Reverse, vec![place(0)], list),
            (
                4,
                MirCollectionOp::Index,
                vec![place(0), count(99)],
                optional,
            ),
            (
                3,
                MirCollectionOp::AppendImmutable,
                vec![place(0), item()],
                list,
            ),
        ] {
            statements.push(stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(destination))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args,
                    return_ty: ty,
                },
            }));
        }
        let entry = function(
            0,
            vec![],
            vec![
                local(0, reference),
                local(1, boolean),
                local(2, number),
                local(3, list),
                local(4, optional),
            ],
            vec![block(
                0,
                statements,
                MirTerminatorKind::Return(Some(count(0))),
            )],
            number,
        );
        TEXT_HELPERS.with(|seen| seen.set(0));
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry]
                },
                &types,
                &interner
            ),
            0
        );
        TEXT_HELPERS.with(|seen| assert_eq!(seen.get(), 1023));
    }

    #[test]
    fn byte_list_carrier_rejects_view_and_range_index() {
        for range in [false, true] {
            let (mut program, mut types) = indexed_program(0, false);
            let int = types.primitive(Primitive::Int);
            let tuple = MirType::semantic(types.tuple(vec![int, int]));
            program.functions[0].locals.push(local(4, tuple));
            let number = MirType::semantic(int);
            let (op, args) = if range {
                (MirCollectionOp::Index, vec![place(1), place(4)])
            } else {
                (
                    MirCollectionOp::ByteView,
                    vec![place(1), MirOperand::Constant(MirConstant::Int(0))],
                )
            };
            program.functions[0].blocks[0].statements[2] = stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args,
                    return_ty: number,
                },
            });
            let structs = StructMeta::default();
            let interner = Interner::new();
            let input = ProgramInput {
                structs: &structs,
                program: &program,
                types: &types,
                interner: &interner,
                entry: Some(MirFunctionId(0)),
                tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
                cli_help: None,
                device: None,
            };
            let error = match lower_program_jit(&input, &[]) {
                Ok(_) => panic!("unsupported carrier operation lowered"),
                Err(error) => format!("{error:?}"),
            };
            assert!(
                error.contains(if range {
                    "byte-list carrier range index"
                } else {
                    "byte-list carrier collection operation"
                }),
                "{error}"
            );
        }
    }

    #[test]
    fn byte_list_carrier_text_backed_index_uses_byte_helper() {
        let (mut program, types) = indexed_program(1, false);
        let mut interner = Interner::new();
        let text = interner.intern("hello");
        let reference = program.functions[0].locals[1].ty;
        program.functions[0].blocks[0].statements[1] = assign(
            1,
            0,
            MirOperand::Constant(MirConstant::String(text)),
            reference,
        );
        TEXT_GET_CALLED.with(|called| called.set(false));
        assert_eq!(run(&program, &types, &interner), 0);
        TEXT_GET_CALLED.with(|called| assert!(called.get()));
    }

    #[test]
    fn byte_list_carrier_optional_out_of_bounds_is_none() {
        for index in [-1, 3] {
            let (program, types) = indexed_program(index, true);
            assert_eq!(run(&program, &types, &Interner::new()), 1);
        }
    }

    #[test]
    fn byte_list_carrier_trapping_invalid_indices() {
        if let Ok(value) = std::env::var("BYTE_CARRIER_TRAP_INDEX") {
            let (program, types) = indexed_program(value.parse().unwrap(), false);
            let _ = run(&program, &types, &Interner::new());
            panic!("trapping runtime helper returned");
        }
        for index in [-1, 3] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact").arg("lower::byte_list_carrier_test::execution::byte_list_carrier_trapping_invalid_indices")
                .env("BYTE_CARRIER_TRAP_INDEX", index.to_string()).status().unwrap();
            assert_eq!(status.code(), Some(91));
        }
    }

    #[test]
    fn byte_list_carrier_materialization_and_backing_survive_overwrite() {
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let list = MirType::semantic(list_id);
        let cell = MirType::semantic(byte);
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let mut interner = Interner::new();
        let text = interner.intern("new");
        let mut statements = vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list,
                    fields: MirAggregateFields::Ordered(
                        [1, 2, 3]
                            .into_iter()
                            .map(|n| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                            })
                            .collect(),
                    ),
                },
            }),
            assign(1, 0, place(0), reference),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Reverse),
                    args: vec![place(1)],
                    return_ty: list,
                },
            }),
            assign(
                1,
                1,
                MirOperand::Constant(MirConstant::String(text)),
                reference,
            ),
            assign(3, 2, place(2), reference),
            stmt(MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
                    args: vec![place(1)],
                    return_ty: MirType::semantic(types.primitive(Primitive::Void)),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(4))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                    args: vec![place(3), MirOperand::Constant(MirConstant::Int(0))],
                    return_ty: cell,
                },
            }),
            assign(1, 3, place(0), reference),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(5))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                    args: vec![place(1), MirOperand::Constant(MirConstant::Int(0))],
                    return_ty: cell,
                },
            }),
        ];
        let boolean = MirType::semantic(types.primitive(Primitive::Bool));
        statements.push(stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(6)),
            value: MirValue {
                id: MirValueId(4),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: place(4),
                    rhs: place(5),
                },
                ty: boolean,
                span: Span::default(),
            },
        }));
        let entry = function(
            0,
            vec![],
            vec![
                local(0, list),
                local(1, reference),
                local(2, list),
                local(3, reference),
                local(4, cell),
                local(5, cell),
                local(6, boolean),
            ],
            vec![
                block(
                    0,
                    statements,
                    MirTerminatorKind::Branch {
                        condition: place(6),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                ),
                block(
                    1,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
                ),
                block(
                    2,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
                ),
            ],
            number,
        );
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry]
                },
                &types,
                &interner
            ),
            1
        );
    }

    #[test]
    fn byte_list_carrier_borrowed_print() {
        if std::env::var_os("BYTE_CARRIER_TEXT_PRINT").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg("lower::byte_list_carrier_test::execution::byte_list_carrier_borrowed_print")
                .env("BYTE_CARRIER_TEXT_PRINT", "1")
                .status()
                .unwrap();
            assert_eq!(status.code(), Some(92));
        }
        let text_backed = std::env::var_os("BYTE_CARRIER_TEXT_PRINT").is_some();
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let list = MirType::semantic(list_id);
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let unit = MirType::semantic(types.primitive(Primitive::Void));
        let text_ty = MirType::semantic(types.primitive(Primitive::String));
        let view =
            MirType::semantic(types.intern(radix_types::Type::Struct(radix_hir::DefId(902))));
        let mut interner = Interner::new();
        let text = interner.intern("hello");
        let template = interner.intern("§");
        let route = interner.intern("consolum:dic");
        let source = if text_backed {
            MirOperand::Constant(MirConstant::String(text))
        } else {
            place(0)
        };
        let entry = function(
            0,
            vec![],
            vec![
                local(0, list),
                local(1, reference),
                local(2, view),
                local(3, text_ty),
                local(4, view),
            ],
            vec![block(
                0,
                vec![
                    stmt(MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list,
                            fields: MirAggregateFields::Ordered(
                                [1, 2, 3]
                                    .into_iter()
                                    .map(|n| {
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Int(n),
                                        ))
                                    })
                                    .collect(),
                            ),
                        },
                    }),
                    assign(1, 0, source, reference),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelOpen,
                            args: vec![MirOperand::Constant(MirConstant::String(route))],
                            return_ty: view,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(MirSermoOp::SendView),
                            args: vec![place(4)],
                            return_ty: view,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatString { template },
                            args: vec![place(1)],
                            return_ty: text_ty,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(MirSermoOp::Send),
                            args: vec![place(2), place(3)],
                            return_ty: unit,
                        },
                    }),
                ],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
            )],
            number,
        );
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry]
                },
                &types,
                &interner
            ),
            0
        );
    }

    #[test]
    fn byte_list_carrier_borrowed_bytes_to_u64() {
        if std::env::var_os("BYTE_CARRIER_WRONG_LENGTH").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact").arg("lower::byte_list_carrier_test::execution::byte_list_carrier_borrowed_bytes_to_u64")
                .env("BYTE_CARRIER_WRONG_LENGTH", "1").status().unwrap();
            assert_eq!(status.code(), Some(92));
        }
        let wrong_length = std::env::var_os("BYTE_CARRIER_WRONG_LENGTH").is_some();
        use radix_types::{NumericWidth, SemanticMutability};
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let list = MirType::semantic(list_id);
        let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
        let mut interner = Interner::new();
        let le = interner.intern("le");
        let mut entry = function(
            0,
            vec![],
            vec![local(0, list), local(1, reference)],
            vec![block(
                0,
                vec![
                    stmt(MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list,
                            fields: MirAggregateFields::Ordered(
                                [7, 0, 0, 0, 0, 0, 0, 0]
                                    .into_iter()
                                    .map(|n| {
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Int(n),
                                        ))
                                    })
                                    .collect(),
                            ),
                        },
                    }),
                    assign(1, 0, place(0), reference),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: reference,
                                target_ty: u64_ty,
                                params: vec![le],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![place(1)],
                            return_ty: u64_ty,
                        },
                    }),
                ],
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
            )],
            u64_ty,
        );
        entry.temps.push(MirTemp {
            id: MirTempId(0),
            ty: u64_ty,
            span: Span::default(),
        });
        if wrong_length {
            let MirStatementKind::Construct { aggregate, .. } =
                &mut entry.blocks[0].statements[0].kind
            else {
                panic!("fixture construct")
            };
            let MirAggregateFields::Ordered(fields) = &mut aggregate.fields else {
                panic!("fixture fields")
            };
            fields.pop();
        }
        let text = interner.intern("\x07\0\0\0\0\0\0\0");
        let mut text_entry = entry.clone();
        text_entry.blocks[0].statements[1] = assign(
            1,
            0,
            MirOperand::Constant(MirConstant::String(text)),
            reference,
        );
        for entry in [entry, text_entry] {
            assert_eq!(
                run(
                    &MirProgram {
                        functions: vec![entry]
                    },
                    &types,
                    &interner
                ),
                7
            );
        }
    }

    #[test]
    fn byte_list_carrier_owned_receiver_borrowed_sort_keys() {
        if std::env::var_os("BYTE_CARRIER_TEXT_KEYS").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact").arg("lower::byte_list_carrier_test::execution::byte_list_carrier_owned_receiver_borrowed_sort_keys")
                .env("BYTE_CARRIER_TEXT_KEYS", "1").status().unwrap();
            assert_eq!(status.code(), Some(92));
        }
        let text_keys = std::env::var_os("BYTE_CARRIER_TEXT_KEYS").is_some();
        use radix_types::SemanticMutability;
        let mut types = TypeTable::new();
        let byte = types.bits(BitsWidth::B8);
        let list_id = types.array(byte);
        let reference = MirType::semantic(types.reference(SemanticMutability::Immutable, list_id));
        let list = MirType::semantic(list_id);
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let aggregate = || MirAggregate {
            kind: MirAggregateKind::Array,
            ty: list,
            fields: MirAggregateFields::Ordered(
                [1, 2, 3]
                    .into_iter()
                    .map(|n| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n))))
                    .collect(),
            ),
        };
        let mut interner = Interner::new();
        let text = interner.intern("abc");
        let keys = if text_keys {
            MirOperand::Constant(MirConstant::String(text))
        } else {
            place(1)
        };
        let entry = function(
            0,
            vec![],
            vec![
                local(0, list),
                local(1, list),
                local(2, reference),
                local(3, list),
                local(4, reference),
                local(5, number),
            ],
            vec![block(
                0,
                vec![
                    stmt(MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: aggregate(),
                    }),
                    stmt(MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: aggregate(),
                    }),
                    assign(2, 0, keys, reference),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::SortByKeys),
                            args: vec![place(0), place(2)],
                            return_ty: list,
                        },
                    }),
                    assign(4, 1, place(3), reference),
                    len(5, place(4), number),
                ],
                MirTerminatorKind::Return(Some(place(5))),
            )],
            number,
        );
        assert_eq!(
            run(
                &MirProgram {
                    functions: vec![entry]
                },
                &types,
                &interner
            ),
            3
        );
    }
}

#[test]
fn byte_list_carrier_scalar_payload_sinks_decline() {
    use super::*;
    use cranelift_codegen::settings;
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::default_libcall_names;
    let isa = cranelift_native::builder()
        .unwrap()
        .finish(settings::Flags::new(settings::builder()))
        .unwrap();
    let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
    let types = TypeTable::new();
    let interner = Interner::new();
    let program = MirProgram { functions: vec![] };
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let pointer = module.isa().pointer_type();
    let mut state = ModuleState {
        module: &mut module,
        input: &input,
        pointer,
        inline_call_depth: false,
        functions: Default::default(),
        function_index: program.function_index(),
        pending: vec![],
        runtime: Default::default(),
        strings: Default::default(),
        texts: Default::default(),
        shims: Default::default(),
        pending_shims: vec![],
        producer_bodies: Default::default(),
        pending_producers: vec![],
        resume_bodies: Default::default(),
        pending_resumes: vec![],
        runtime_addresses: Default::default(),
        sermo_handles: Default::default(),
        patterns: PatternFacts::of_program(&types, &program),
        opaque_maps_safe: false,
        existing_type_index: std::cell::OnceCell::new(),
    };
    let mut context = state.module.make_context();
    let mut builder_context = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
    let block = builder.create_block();
    builder.switch_to_block(block);
    let word = builder.ins().iconst(types::I64, 0);
    let abi = FunctionAbi::new(
        word,
        BodyMode::Ordinary,
        Rep::Unit,
        ReturnRounding::Preserve,
        ErrorExit::Infallible,
    );
    let mut lower = FunctionLower {
        builder,
        state: &mut state,
        abi,
        return_ty: MirType::semantic(types.primitive(Primitive::Int)),
        error_ty: None,
        arena_prev: None,
        cfg: FunctionCfg::default(),
        slots: SlotStorage::default(),
        int_carriers: IntCarrierState::new(Default::default()),
        inf_tracked: FxHashSet::default(),
        inf_owned_temps: FxHashSet::default(),
        optional_reads: OptionalReadState::default(),
        device: DeviceLowerState::default(),
        call_refs: CallRefCache::default(),
        protocol: ProtocolState::default(),
        wide_stack_slots: Default::default(),
        scalar_pairs: Default::default(),
        point_scalars: Default::default(),
        tensor_coordinate_words: Default::default(),
        resume: None,
    };
    assert_eq!(
        lower.element_bits(word, Rep::ByteRef).unwrap_err().shape,
        "byte-list carrier scalar payload"
    );
    assert_eq!(
        lower
            .element_bits_unpinned(word, Rep::ByteRef)
            .unwrap_err()
            .shape,
        "byte-list carrier scalar payload"
    );
    assert!(lower.element_bits(word, Rep::List).is_ok());
    assert!(lower.element_bits_unpinned(word, Rep::List).is_ok());
    lower.builder.ins().return_(&[]);
    lower.builder.seal_all_blocks();
    let config = lower.state.module.isa().frontend_config();
    lower.builder.finalize(config);
}
