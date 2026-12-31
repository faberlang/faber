use super::convert::{Seq, sequence_conversion};
use super::convert_bytes::{
    BytesTensor, TensorBytes, bytes_tensor_conversion, tensor_bytes_conversion,
};
use crate::abi;
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn half_scalar_byte_plans_cover_both_half_widths_and_views() {
    let mut table = TypeTable::new();
    let b8 = table.intern(Type::Bits(BitsWidth::B8));
    let bytes = table.intern(Type::Array(b8));
    let two = table.intern_index(IndexExpr::Literal(2));
    let oct2 = table.intern(Type::BoundedBytes { capacity: two });
    let three = table.intern_index(IndexExpr::Literal(3));
    let oct3 = table.intern(Type::BoundedBytes { capacity: three });
    let view2 = table.intern(Type::Ref(radix_types::SemanticMutability::Immutable, oct2));
    let f16_ty = table.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_ty = table.sized_numeric(Primitive::Float, NumericWidth::BF16);

    assert_eq!(
        sequence_conversion(&table, bytes, f16_ty),
        Some(Seq::ReadHalf { bf16: false })
    );
    assert_eq!(
        sequence_conversion(&table, bytes, bf16_ty),
        Some(Seq::ReadHalf { bf16: true })
    );
    assert_eq!(
        sequence_conversion(&table, view2, f16_ty),
        Some(Seq::ViewReadHalf { bf16: false })
    );
    assert_eq!(
        sequence_conversion(&table, view2, bf16_ty),
        Some(Seq::ViewReadHalf { bf16: true })
    );
    assert_eq!(
        sequence_conversion(&table, f16_ty, oct2),
        Some(Seq::WriteHalf { bf16: false })
    );
    assert_eq!(
        sequence_conversion(&table, bf16_ty, oct2),
        Some(Seq::WriteHalf { bf16: true })
    );
    assert_eq!(sequence_conversion(&table, f16_ty, oct3), None);
}

#[test]
fn vector_byte_window_plans_cover_full_fixed_width_set() {
    let mut table = TypeTable::new();
    let b8 = table.intern(Type::Bits(BitsWidth::B8));
    let bytes = table.intern(Type::Array(b8));
    let lanes = table.intern_index(IndexExpr::Literal(4));

    let cases = [
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I8),
            1,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U8),
            1,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I16),
            2,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U16),
            2,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I32),
            4,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U32),
            4,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I64),
            8,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U64),
            8,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::F16),
            2,
            3,
            true,
            false,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::BF16),
            2,
            3,
            true,
            true,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::F32),
            4,
            3,
            true,
            false,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::F64),
            8,
            3,
            true,
            false,
        ),
        (table.intern(Type::Bits(BitsWidth::B8)), 1, 0, false, false),
        (table.intern(Type::Bits(BitsWidth::B16)), 2, 0, false, false),
        (table.intern(Type::Bits(BitsWidth::B32)), 4, 0, false, false),
        (table.intern(Type::Bits(BitsWidth::B64)), 8, 0, false, false),
    ];

    for (elem, byte_width, kind, float, bf16) in cases {
        let vec_ty = table.intern(Type::Vector(elem, lanes));
        let oct_cap = table.intern_index(IndexExpr::Literal(u64::from(byte_width) * 4));
        let oct_ty = table.intern(Type::BoundedBytes { capacity: oct_cap });
        assert_eq!(
            sequence_conversion(&table, oct_ty, vec_ty),
            Some(Seq::DecodeVector {
                bytes: byte_width,
                kind,
                bf16,
                lanes: 4,
            })
        );
        assert_eq!(
            sequence_conversion(&table, vec_ty, oct_ty),
            Some(Seq::EncodeVector {
                bytes: byte_width,
                float,
                bf16,
            })
        );
        assert_eq!(
            sequence_conversion(&table, vec_ty, bytes),
            Some(Seq::EncodeVector {
                bytes: byte_width,
                float,
                bf16,
            })
        );
    }

    let i4 = table.sized_numeric(Primitive::Int, NumericWidth::signed_int(4).unwrap());
    let packed_vec = table.intern(Type::Vector(i4, lanes));
    assert_eq!(sequence_conversion(&table, bytes, packed_vec), None);
    assert_eq!(sequence_conversion(&table, packed_vec, bytes), None);
}

#[test]
fn half_and_bits_tensor_byte_plans_align_with_runtime_kinds() {
    let mut table = TypeTable::new();
    let b8 = table.intern(Type::Bits(BitsWidth::B8));
    let bytes = table.intern(Type::Array(b8));
    let two = table.intern_index(IndexExpr::Literal(2));
    let shape = table.intern_index(IndexExpr::Tuple(vec![two, two]));

    let f16_ty = table.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_ty = table.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let b16_ty = table.intern(Type::Bits(BitsWidth::B16));

    let f16_tensor = table.intern(Type::Tensor(f16_ty, shape));
    let bf16_tensor = table.intern(Type::Tensor(bf16_ty, shape));
    let b16_tensor = table.intern(Type::Tensor(b16_ty, shape));

    assert_eq!(
        bytes_tensor_conversion(&table, bytes, f16_tensor),
        Some(BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_F16,
            wide: true,
        })
    );
    assert_eq!(
        bytes_tensor_conversion(&table, bytes, bf16_tensor),
        Some(BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_BF16,
            wide: true,
        })
    );
    assert_eq!(
        bytes_tensor_conversion(&table, bytes, b16_tensor),
        Some(BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_U16,
            wide: true,
        })
    );
    assert_eq!(
        tensor_bytes_conversion(&table, f16_tensor, bytes),
        Some(TensorBytes::Dense {
            element: f16_ty,
            bytes: 2,
            float: true,
            wide: true,
        })
    );
    assert_eq!(
        tensor_bytes_conversion(&table, bf16_tensor, bytes),
        Some(TensorBytes::Dense {
            element: bf16_ty,
            bytes: 2,
            float: true,
            wide: true,
        })
    );
    assert_eq!(
        tensor_bytes_conversion(&table, b16_tensor, bytes),
        Some(TensorBytes::Dense {
            element: b16_ty,
            bytes: 2,
            float: false,
            wide: true,
        })
    );
}

mod open_data_packed_bytes {
    use crate::abi;
    use crate::lower::{ProgramInput, lower_program_jit_value};
    use radix_hir::DefId;
    use radix_lexer::{Interner, Span};
    use radix_mir::*;
    use radix_runtime_contract::clif_shapes::{FaberClifRecordField, FaberClifRecordHeader};
    use radix_types::{BitsWidth, Primitive, Type, TypeTable};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::c_void;

    #[repr(C)]
    struct Boxed {
        tag: i32,
        _pad: i32,
        bits: i64,
    }

    #[repr(C)]
    struct StubPacked {
        items: *mut u8,
        len: usize,
        cap: usize,
    }

    impl StubPacked {
        unsafe fn bytes(&self) -> Vec<u8> {
            if self.len == 0 {
                return Vec::new();
            }
            // SAFETY: `items` points into a live `Probe::packed_bufs` allocation of at least `cap` bytes.
            unsafe { std::slice::from_raw_parts(self.items, self.len) }.to_vec()
        }
    }

    fn alloc_packed(probe: &mut Probe, bytes: &[u8]) -> i64 {
        let cap = bytes.len().max(8);
        let mut backing = vec![0_u8; cap].into_boxed_slice();
        backing[..bytes.len()].copy_from_slice(bytes);
        let items = backing.as_mut_ptr();
        probe.packed_bufs.push(backing);
        let mut p = Box::new(StubPacked {
            items,
            len: bytes.len(),
            cap,
        });
        let ptr = (&mut *p as *mut StubPacked) as i64;
        probe.packed.push(p);
        ptr
    }

    #[repr(C)]
    struct StubRecord {
        header: FaberClifRecordHeader,
        name: String,
    }

    #[derive(Default)]
    struct Probe {
        maps: Vec<Box<HashMap<String, Box<Boxed>>>>,
        boxes: Vec<Box<Boxed>>,
        packed: Vec<Box<StubPacked>>,
        packed_bufs: Vec<Box<[u8]>>,
        records: Vec<Box<StubRecord>>,
        record_bufs: Vec<Box<[FaberClifRecordField]>>,
        seed_map: Vec<(String, i32, Vec<u8>, i64)>,
        dyn_packed_calls: usize,
        packed_new_calls: usize,
        trap_calls: usize,
        last_xs_tag: Option<i32>,
        last_xs_bytes: Option<Vec<u8>>,
        last_is_record_hit: bool,
    }

    thread_local! {
        static SEED_TAG_LIST: RefCell<Vec<Box<Vec<i64>>>> = const { RefCell::new(Vec::new()) };
    }

    unsafe fn arena_mut<'a>(arena: *const c_void) -> &'a mut Probe {
        // SAFETY: the test passes `&mut Probe` as the JIT arena pointer for the call duration.
        unsafe { &mut *(arena as *mut Probe) }
    }

    unsafe fn read_text(ptr: i64) -> String {
        if ptr == 0 {
            return String::new();
        }
        // SAFETY: `text_literal` emits `[len: i64][utf8 bytes]` with `abi::TEXT_HEADER` bytes of header.
        let base = ptr as *const u8;
        let len = unsafe { (base as *const i64).read_unaligned() };
        let len = usize::try_from(len).unwrap_or(0);
        let bytes = unsafe { std::slice::from_raw_parts(base.add(abi::TEXT_HEADER), len) };
        String::from_utf8_lossy(bytes).into_owned()
    }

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
    unsafe extern "C" fn trap(arena: *const c_void, _: *const u8, _: i64) {
        let probe = unsafe { arena_mut(arena) };
        probe.trap_calls += 1;
    }
    unsafe extern "C" fn trap_conversion_text(arena: *const c_void, _: *const u8) {
        let probe = unsafe { arena_mut(arena) };
        probe.trap_calls += 1;
    }
    unsafe extern "C" fn trap_conversion_fault(
        arena: *const c_void,
        _: *const u8,
        _: *const u8,
        _: i8,
    ) {
        let probe = unsafe { arena_mut(arena) };
        probe.trap_calls += 1;
    }

    unsafe extern "C" fn map_new(arena: *const c_void, _flag: i32) -> i64 {
        let probe = unsafe { arena_mut(arena) };
        let mut map = Box::new(HashMap::new());
        for (key, tag, bytes, raw) in std::mem::take(&mut probe.seed_map) {
            let bits = match tag {
                t if i64::from(t) == abi::TAG_PACKED_BYTES => alloc_packed(probe, &bytes),
                t if i64::from(t) == abi::TAG_LIST => {
                    let vals: Vec<i64> = bytes.into_iter().map(i64::from).collect();
                    let mut list = Box::new(vals);
                    let ptr = (&mut *list as *mut Vec<i64>) as i64;
                    SEED_TAG_LIST.with(|lists| lists.borrow_mut().push(list));
                    ptr
                }
                _ => raw,
            };
            map.insert(key, Box::new(Boxed { tag, _pad: 0, bits }));
        }
        let ptr = (&mut *map as *mut HashMap<String, Box<Boxed>>) as i64;
        probe.maps.push(map);
        ptr
    }

    unsafe extern "C" fn map_has(arena: *const c_void, map: i64, _kt: i32, key: i64) -> i8 {
        let _ = arena;
        let map = unsafe { &*(map as *const HashMap<String, Box<Boxed>>) };
        let k = unsafe { read_text(key) };
        i8::from(map.contains_key(&k))
    }

    unsafe extern "C" fn map_get_open(_: *const c_void, map: i64, _kt: i32, key: i64) -> i64 {
        let map = unsafe { &*(map as *const HashMap<String, Box<Boxed>>) };
        let k = unsafe { read_text(key) };
        map.get(&k).map_or(0, |b| (&**b as *const Boxed) as i64)
    }

    unsafe extern "C" fn dyn_box(arena: *const c_void, tag: i32, bits: i64) -> i64 {
        let probe = unsafe { arena_mut(arena) };
        probe.boxes.push(Box::new(Boxed { tag, _pad: 0, bits }));
        probe.boxes.last().unwrap().as_ref() as *const Boxed as i64
    }

    unsafe extern "C" fn dyn_json(_: *const c_void, _: i64) -> i32 {
        1
    }

    unsafe extern "C" fn opt_some(arena: *const c_void, tag: i32, bits: i64) -> i64 {
        unsafe { dyn_box(arena, tag, bits) }
    }

    unsafe extern "C" fn opt_bits_or(_: *const c_void, opt: i64, default: i64) -> i64 {
        if opt == 0 {
            default
        } else {
            unsafe { (*(opt as *const Boxed)).bits }
        }
    }

    unsafe extern "C" fn union_has_tag(_: *const c_void, opt: i64, tag: i32) -> i8 {
        if opt == 0 {
            0
        } else {
            i8::from(unsafe { (*(opt as *const Boxed)).tag } == tag)
        }
    }

    unsafe extern "C" fn union_is_struct(arena: *const c_void, opt: i64, name: i64) -> i8 {
        if opt == 0 {
            return 0;
        }
        let b = unsafe { &*(opt as *const Boxed) };
        if i64::from(b.tag) != abi::TAG_STRUCT {
            return 0;
        }
        let rec = unsafe { &*(b.bits as *const StubRecord) };
        let expected = unsafe { read_text(name) };
        let matched = rec.name == expected;
        if matched {
            unsafe { arena_mut(arena) }.last_is_record_hit = true;
        }
        i8::from(matched)
    }

    unsafe extern "C" fn packed_new(arena: *const c_void) -> i64 {
        let probe = unsafe { arena_mut(arena) };
        probe.packed_new_calls += 1;
        alloc_packed(probe, &[])
    }

    unsafe extern "C" fn packed_with_cap(arena: *const c_void, cap: i64) -> i64 {
        let probe = unsafe { arena_mut(arena) };
        let cap = usize::try_from(cap).unwrap_or(0).max(8);
        let mut backing = vec![0_u8; cap].into_boxed_slice();
        let items = backing.as_mut_ptr();
        probe.packed_bufs.push(backing);
        let mut p = Box::new(StubPacked { items, len: 0, cap });
        let ptr = (&mut *p as *mut StubPacked) as i64;
        probe.packed.push(p);
        ptr
    }

    unsafe extern "C" fn packed_push(arena: *const c_void, list: i64, byte: i8) {
        let probe = unsafe { arena_mut(arena) };
        let p = unsafe { &mut *(list as *mut StubPacked) };
        if p.len == p.cap {
            let new_cap = p.cap.max(8) * 2;
            let mut backing = vec![0_u8; new_cap].into_boxed_slice();
            let old = unsafe { std::slice::from_raw_parts(p.items, p.len) };
            backing[..p.len].copy_from_slice(old);
            p.items = backing.as_mut_ptr();
            p.cap = new_cap;
            probe.packed_bufs.push(backing);
        }
        unsafe { p.items.add(p.len).write(byte.cast_unsigned()) };
        p.len += 1;
    }

    unsafe extern "C" fn packed_len(_: *const c_void, list: i64) -> i64 {
        let p = unsafe { &*(list as *const StubPacked) };
        i64::try_from(p.len).unwrap_or(0)
    }

    unsafe extern "C" fn dyn_packed_bytes(arena: *const c_void, handle: i64) -> i64 {
        let probe = unsafe { arena_mut(arena) };
        probe.dyn_packed_calls += 1;
        if handle == 0 {
            return 0;
        }
        let b = unsafe { &*(handle as *const Boxed) };
        let bytes = if i64::from(b.tag) == abi::TAG_PACKED_BYTES {
            unsafe { (*(b.bits as *const StubPacked)).bytes() }
        } else if i64::from(b.tag) == abi::TAG_LIST {
            let list = unsafe { &*(b.bits as *const Vec<i64>) };
            let mut out = Vec::with_capacity(list.len());
            for &v in list {
                let Ok(byte) = u8::try_from(v) else {
                    return 0;
                };
                out.push(byte);
            }
            out
        } else {
            return 0;
        };
        alloc_packed(probe, &bytes)
    }

    unsafe extern "C" fn record_new_wide(
        arena: *const c_void,
        name: i64,
        variant: i32,
        _slots: i64,
        _bytes: i64,
    ) -> i64 {
        unsafe { record_new(arena, name, variant) }
    }

    unsafe extern "C" fn record_new(arena: *const c_void, name: i64, _variant: i32) -> i64 {
        let probe = unsafe { arena_mut(arena) };
        let empty = FaberClifRecordField {
            name: std::ptr::null(),
            tag: 0,
            initialized: 0,
            bits: 0,
        };
        let mut buf = vec![empty; 4].into_boxed_slice();
        let fields = buf.as_mut_ptr();
        probe.record_bufs.push(buf);
        let mut rec = Box::new(StubRecord {
            header: FaberClifRecordHeader {
                fields,
                len: 0,
                capacity: 4,
            },
            name: unsafe { read_text(name) },
        });
        let ptr = (&mut *rec as *mut StubRecord) as i64;
        probe.records.push(rec);
        ptr
    }

    unsafe extern "C" fn record_set(
        arena: *const c_void,
        rec: i64,
        pos: i64,
        name: i64,
        tag: i32,
        bits: i64,
    ) {
        let probe = unsafe { arena_mut(arena) };
        let r = unsafe { &mut *(rec as *mut StubRecord) };
        let fname = unsafe { read_text(name) };
        let idx = usize::try_from(pos).unwrap_or(0);
        assert!(idx < r.header.capacity);
        if r.header.len <= idx {
            r.header.len = idx + 1;
        }
        unsafe {
            r.header.fields.add(idx).write(FaberClifRecordField {
                name: name as *const u8,
                tag,
                initialized: 1,
                bits,
            });
        }
        if fname == "xs" {
            probe.last_xs_tag = Some(tag);
            if i64::from(tag) == abi::TAG_PACKED_BYTES {
                let p = unsafe { &*(bits as *const StubPacked) };
                probe.last_xs_bytes = Some(unsafe { p.bytes() });
            } else {
                probe.last_xs_bytes = None;
            }
        }
    }

    unsafe extern "C" fn record_get(_: *const c_void, rec: i64, pos: i64) -> i64 {
        let r = unsafe { &*(rec as *const StubRecord) };
        let idx = usize::try_from(pos).unwrap_or(0);
        if idx < r.header.len {
            unsafe { (*r.header.fields.add(idx)).bits }
        } else {
            0
        }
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

    fn conv_stmt(
        dest: u32,
        src: u32,
        source_ty: MirType,
        target_ty: MirType,
        recovery: Option<MirOperand>,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(dest))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty,
                        params: Vec::new(),
                        recovery,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(src)))],
                    return_ty: target_ty,
                },
            },
            span: Span::default(),
        }
    }

    fn run_program(
        program: MirProgram,
        types: &TypeTable,
        interner: &Interner,
        structs: &crate::StructMeta,
        probe: &mut Probe,
    ) -> i64 {
        let input = ProgramInput {
            structs,
            program: &program,
            types,
            interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        // Intentionally omit `abi::DYN_BYTES` and `abi::LIST_NEW` so lowering proves neither
        // is emitted for `list<b8>` fields on open-data struct decoding paths.
        let symbols = [
            (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
            (abi::CALL_ENTER.name, boundary as *const u8),
            (abi::CALL_LEAVE.name, boundary as *const u8),
            (abi::TRAP.name, trap as *const u8),
            (
                abi::TRAP_CONVERSION_TEXT.name,
                trap_conversion_text as *const u8,
            ),
            (
                abi::TRAP_CONVERSION_FAULT.name,
                trap_conversion_fault as *const u8,
            ),
            (abi::MAP_NEW.name, map_new as *const u8),
            (abi::MAP_HAS.name, map_has as *const u8),
            (abi::MAP_GET_OPEN.name, map_get_open as *const u8),
            (abi::DYN_BOX.name, dyn_box as *const u8),
            (abi::DYN_JSON.name, dyn_json as *const u8),
            (abi::OPT_SOME.name, opt_some as *const u8),
            (abi::OPT_BITS_OR.name, opt_bits_or as *const u8),
            (abi::UNION_HAS_TAG.name, union_has_tag as *const u8),
            (abi::UNION_IS_STRUCT.name, union_is_struct as *const u8),
            (abi::PACKED_BYTE_LIST_NEW.name, packed_new as *const u8),
            (
                abi::PACKED_BYTE_LIST_WITH_CAPACITY.name,
                packed_with_cap as *const u8,
            ),
            (abi::PACKED_BYTE_LIST_PUSH.name, packed_push as *const u8),
            (abi::PACKED_BYTE_LIST_LEN.name, packed_len as *const u8),
            (abi::DYN_PACKED_BYTES.name, dyn_packed_bytes as *const u8),
            (abi::RECORD_NEW.name, record_new as *const u8),
            (abi::RECORD_NEW_WIDE.name, record_new_wide as *const u8),
            (abi::RECORD_SET.name, record_set as *const u8),
            (abi::RECORD_GET.name, record_get as *const u8),
        ];
        let jit = lower_program_jit_value(&input, &symbols).expect(
            "open-data struct packed byte list conversion lowers without DYN_BYTES/LIST_NEW",
        );
        let mut cell = [0_i64; 2];
        // SAFETY: `probe` stays live for the duration of the JIT call.
        let status =
            unsafe { (jit.value_entry())((probe as *mut Probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(i64::from(cell[0]), abi::TAG_INT);
        cell[1]
    }

    #[test]
    fn open_data_struct_packed_byte_list_round_trip() {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let span = Span::default();
        let b8_id = types.bits(BitsWidth::B8);
        let b8_ty = MirType::semantic(b8_id);
        let bytes_id = types.array(b8_id);
        let bytes_ty = MirType::semantic(bytes_id);
        let i64_id = types.primitive(Primitive::Int);
        let i64_ty = MirType::semantic(i64_id);
        let str_id = types.primitive(Primitive::String);
        let map_ty = MirType::semantic(types.map(str_id, bytes_id));
        let valor_ty = MirType::semantic(types.primitive(Primitive::Value));
        let json_ty = MirType::semantic(types.primitive(Primitive::Json));

        let packet_def = DefId(91);
        let mixed_def = DefId(92);
        let xs_sym = interner.intern("xs");
        let tag_sym = interner.intern("tag");
        let packet_ty = MirType::semantic(types.intern(Type::Struct(packet_def)));
        let mixed_ty = MirType::semantic(types.intern(Type::Struct(mixed_def)));

        let mut structs = crate::StructMeta::default();
        structs.names.insert(packet_def, "Packet".to_owned());
        structs.order.insert(packet_def, vec![xs_sym]);
        structs
            .fields
            .insert(packet_def, [(xs_sym, bytes_ty)].into_iter().collect());
        structs.names.insert(mixed_def, "MixedPacket".to_owned());
        structs.order.insert(mixed_def, vec![tag_sym, xs_sym]);
        structs.fields.insert(
            mixed_def,
            [(tag_sym, i64_ty), (xs_sym, bytes_ty)]
                .into_iter()
                .collect(),
        );

        let main_sym = interner.intern("main");
        let build_map_decode = |open_ty: MirType, target_ty: MirType, is_mixed: bool| {
            let (def, fields) = if is_mixed {
                (
                    mixed_def,
                    vec![
                        MirNamedOperand {
                            name: tag_sym,
                            value: MirOperand::Constant(MirConstant::Int(-1)),
                        },
                        MirNamedOperand {
                            name: xs_sym,
                            value: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        },
                    ],
                )
            } else {
                (
                    packet_def,
                    vec![MirNamedOperand {
                        name: xs_sym,
                        value: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    }],
                )
            };
            MirProgram {
                functions: vec![MirFunction {
                    id: MirFunctionId(0),
                    source: None,
                    name: Some(main_sym),
                    params: Vec::new(),
                    locals: vec![
                        local(0, map_ty),
                        local(1, open_ty),
                        local(2, target_ty),
                        local(3, bytes_ty),
                        local(4, target_ty),
                        local(5, i64_ty),
                    ],
                    temps: Vec::new(),
                    return_ty: i64_ty,
                    error_ty: None,
                    blocks: vec![MirBlock {
                        id: MirBlockId(0),
                        statements: vec![
                            MirStatement {
                                kind: MirStatementKind::Construct {
                                    destination: MirPlace::local(MirLocalId(3)),
                                    aggregate: MirAggregate {
                                        kind: MirAggregateKind::Array,
                                        ty: bytes_ty,
                                        fields: MirAggregateFields::Ordered(
                                            [0xA1, 0xA2, 0xA3, 0xA4, 0xA5]
                                                .into_iter()
                                                .map(|n| {
                                                    MirAggregateItem::Operand(MirOperand::Constant(
                                                        MirConstant::UInt(n),
                                                    ))
                                                })
                                                .collect(),
                                        ),
                                    },
                                },
                                span,
                            },
                            MirStatement {
                                kind: MirStatementKind::Construct {
                                    destination: MirPlace::local(MirLocalId(4)),
                                    aggregate: MirAggregate {
                                        kind: MirAggregateKind::Struct(def),
                                        ty: target_ty,
                                        fields: MirAggregateFields::Named(fields),
                                    },
                                },
                                span,
                            },
                            MirStatement {
                                kind: MirStatementKind::Construct {
                                    destination: MirPlace::local(MirLocalId(0)),
                                    aggregate: MirAggregate {
                                        kind: MirAggregateKind::Map,
                                        ty: map_ty,
                                        fields: MirAggregateFields::Keyed(Vec::new()),
                                    },
                                },
                                span,
                            },
                            conv_stmt(1, 0, map_ty, open_ty, None),
                            conv_stmt(
                                2,
                                1,
                                open_ty,
                                target_ty,
                                Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
                            ),
                            MirStatement {
                                kind: MirStatementKind::RuntimeCall {
                                    destination: Some(MirPlace::local(MirLocalId(5))),
                                    call: MirRuntimeCall {
                                        intrinsic: MirIntrinsic::Collection(
                                            MirCollectionOp::Length,
                                        ),
                                        args: vec![MirOperand::Place(MirPlace {
                                            base: MirPlaceBase::Local(MirLocalId(2)),
                                            projections: vec![MirProjection::Field(xs_sym)],
                                        })],
                                        return_ty: i64_ty,
                                    },
                                },
                                span,
                            },
                        ],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Place(
                                MirPlace::local(MirLocalId(5)),
                            ))),
                            span,
                        },
                        span,
                    }],
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span,
                }],
            }
        };

        // 1. Direct record round-trip: `Packet { xs: [10, 20, 30] } -> valor -> Packet`.
        let record_rt = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: Some(interner.intern("main")),
                params: Vec::new(),
                locals: vec![
                    local(0, bytes_ty),
                    local(1, packet_ty),
                    local(2, valor_ty),
                    local(3, packet_ty),
                    local(4, i64_ty),
                ],
                temps: Vec::new(),
                return_ty: i64_ty,
                error_ty: None,
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(0)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Array,
                                    ty: bytes_ty,
                                    fields: MirAggregateFields::Ordered(
                                        [10, 20, 30]
                                            .into_iter()
                                            .map(|n| {
                                                MirAggregateItem::Operand(MirOperand::Constant(
                                                    MirConstant::UInt(n),
                                                ))
                                            })
                                            .collect(),
                                    ),
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(1)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Struct(packet_def),
                                    ty: packet_ty,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: xs_sym,
                                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    }]),
                                },
                            },
                            span,
                        },
                        conv_stmt(2, 1, packet_ty, valor_ty, None),
                        conv_stmt(3, 2, valor_ty, packet_ty, None),
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(4))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                                    args: vec![MirOperand::Place(MirPlace {
                                        base: MirPlaceBase::Local(MirLocalId(3)),
                                        projections: vec![MirProjection::Field(xs_sym)],
                                    })],
                                    return_ty: i64_ty,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(4),
                        )))),
                        span,
                    },
                    span,
                }],
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            }],
        };
        let _ = b8_ty;
        let mut probe = Probe::default();
        assert_eq!(
            run_program(record_rt, &types, &interner, &structs, &mut probe),
            3
        );
        assert!(probe.last_is_record_hit);
        assert_eq!(
            probe.last_xs_tag,
            Some(i32::try_from(abi::TAG_PACKED_BYTES).unwrap())
        );
        // `valor_struct_convert` initializes a fallback record with an empty packed byte list
        // before selecting `source_record` on `is_record`; inspect the original record's field.
        let orig_field = unsafe { *probe.records[0].header.fields };
        assert_eq!(
            orig_field.tag,
            i32::try_from(abi::TAG_PACKED_BYTES).unwrap()
        );
        let orig_bytes = unsafe { (*(orig_field.bits as *const StubPacked)).bytes() };
        assert_eq!(orig_bytes, vec![10, 20, 30]);
        assert_eq!(probe.last_xs_bytes.as_deref(), Some(&[][..]));

        // 2. valor -> Packet with populated TAG_PACKED_BYTES entry.
        let mut probe = Probe::default();
        probe.seed_map.push((
            "xs".to_owned(),
            abi::TAG_PACKED_BYTES as i32,
            vec![1, 2, 3],
            0,
        ));
        assert_eq!(
            run_program(
                build_map_decode(valor_ty, packet_ty, false),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            3
        );
        assert_eq!(probe.dyn_packed_calls, 1);
        assert_eq!(probe.last_xs_tag, Some(abi::TAG_PACKED_BYTES as i32));
        assert_eq!(probe.last_xs_bytes.as_deref(), Some(&[1, 2, 3][..]));

        // 3. valor -> Packet with populated TAG_LIST of valid bytes.
        let mut probe = Probe::default();
        probe
            .seed_map
            .push(("xs".to_owned(), abi::TAG_LIST as i32, vec![7, 8], 0));
        assert_eq!(
            run_program(
                build_map_decode(valor_ty, packet_ty, false),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            2
        );
        assert_eq!(probe.dyn_packed_calls, 1);
        assert_eq!(probe.last_xs_tag, Some(abi::TAG_PACKED_BYTES as i32));
        assert_eq!(probe.last_xs_bytes.as_deref(), Some(&[7, 8][..]));

        // 4. valor -> Packet with missing field defaults to empty packed byte list.
        let mut probe = Probe::default();
        assert_eq!(
            run_program(
                build_map_decode(valor_ty, packet_ty, false),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            0
        );
        assert_eq!(probe.packed_new_calls, 1);
        assert_eq!(probe.last_xs_tag, Some(abi::TAG_PACKED_BYTES as i32));
        assert_eq!(probe.last_xs_bytes.as_deref(), Some(&[][..]));

        // 5. valor -> Packet with wrong tag recovers to the sentinel record (length 5).
        let mut probe = Probe::default();
        probe
            .seed_map
            .push(("xs".to_owned(), abi::TAG_INT as i32, Vec::new(), 99));
        assert_eq!(
            run_program(
                build_map_decode(valor_ty, packet_ty, false),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            5
        );
        assert_eq!(probe.dyn_packed_calls, 1);

        // 6. json -> MixedPacket (`struct_decode_field`) with populated byte list.
        let mut probe = Probe::default();
        probe
            .seed_map
            .push(("tag".to_owned(), abi::TAG_INT as i32, Vec::new(), 5));
        probe.seed_map.push((
            "xs".to_owned(),
            abi::TAG_PACKED_BYTES as i32,
            vec![42, 99],
            0,
        ));
        assert_eq!(
            run_program(
                build_map_decode(json_ty, mixed_ty, true),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            2
        );
        assert_eq!(probe.dyn_packed_calls, 1);
        assert_eq!(probe.last_xs_tag, Some(abi::TAG_PACKED_BYTES as i32));
        assert_eq!(probe.last_xs_bytes.as_deref(), Some(&[42, 99][..]));

        // 7. valor -> MixedPacket (`struct_decode_field`) with missing `xs` defaults empty packed.
        let mut probe = Probe::default();
        probe
            .seed_map
            .push(("tag".to_owned(), abi::TAG_INT as i32, Vec::new(), 5));
        assert_eq!(
            run_program(
                build_map_decode(valor_ty, mixed_ty, true),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            0
        );
        assert_eq!(probe.packed_new_calls, 1);
        assert_eq!(probe.last_xs_tag, Some(abi::TAG_PACKED_BYTES as i32));
        assert_eq!(probe.last_xs_bytes.as_deref(), Some(&[][..]));

        // 8. json -> MixedPacket with missing required `xs` recovers to sentinel (length 5).
        let mut probe = Probe::default();
        probe
            .seed_map
            .push(("tag".to_owned(), abi::TAG_INT as i32, Vec::new(), 5));
        assert_eq!(
            run_program(
                build_map_decode(json_ty, mixed_ty, true),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            5
        );

        // 9. json -> MixedPacket with wrong tag for `xs` recovers to sentinel (length 5).
        let mut probe = Probe::default();
        probe
            .seed_map
            .push(("tag".to_owned(), abi::TAG_INT as i32, Vec::new(), 5));
        probe
            .seed_map
            .push(("xs".to_owned(), abi::TAG_INT as i32, Vec::new(), 99));
        assert_eq!(
            run_program(
                build_map_decode(json_ty, mixed_ty, true),
                &types,
                &interner,
                &structs,
                &mut probe,
            ),
            5
        );
        assert_eq!(probe.dyn_packed_calls, 1);
    }
}
