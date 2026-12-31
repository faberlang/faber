//! CLIF IR and JIT tests for host proven-index bounds-check elision on lists and tensors.
//!
//! Verifies that MIR `ProvenIndex` projections elide runtime bounds checks (and unnecessary
//! type-tag checks) when the container layout is statically known, while unproven `Index`
//! projections and unknown or unsupported layouts preserve checked behavior.

use std::ffi::c_void;

use radix_runtime_contract::clif_shapes::{FaberClifListCell, FaberClifListHeader};

use super::*;
use crate::abi;
use crate::lower::lower_program_jit_value;

/// Build a single-function program that reads `local 0[proj]` into `local 1` and optionally
/// writes `local 1` back into `local 0[proj]`.
fn sequence_access_program(
    types: &TypeTable,
    container: MirType,
    element: MirType,
    projection: &MirProjection,
    include_write: bool,
) -> MirProgram {
    let place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![projection.clone()],
    };
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(place.clone())),
                ty: element,
                span: sample_span(),
            },
        },
        span: sample_span(),
    }];
    if include_write {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    ty: element,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        });
    }
    single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, container), local(1, element)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    })
}

/// Exact symbol match in an object file's string table (Mach-O or ELF): matches `symbol`
/// followed immediately by a NUL terminator so prefixes like `tensor_index` do not match
/// `tensor_index_unchecked`.
fn exact_symbol(object: &[u8], symbol: &str) -> bool {
    let bytes = symbol.as_bytes();
    object
        .windows(bytes.len() + 1)
        .any(|window| window[..bytes.len()] == *bytes && window[bytes.len()] == 0)
}

fn lower_sequence_with_ir(
    types: &TypeTable,
    container: MirType,
    element: MirType,
    projection: &MirProjection,
    include_write: bool,
) -> (Vec<u8>, Vec<String>) {
    let program = sequence_access_program(types, container, element, projection, include_write);
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let (bytes, ir) = with_captured_ir(|| lower_program(&input).expect("sequence lowers"));
    (bytes, ir)
}

fn lower_tensor_access_with_ir(
    types: &TypeTable,
    tensor: MirType,
    element: MirType,
    projection: &MirProjection,
    write: bool,
) -> (Vec<u8>, Vec<String>) {
    let place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![projection.clone()],
    };
    let statement = if write {
        MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    ty: element,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }
    } else {
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(place)),
                    ty: element,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }
    };
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, element)],
        temps: Vec::new(),
        statements: vec![statement],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let (bytes, ir) = with_captured_ir(|| lower_program(&input).expect("tensor access lowers"));
    (bytes, ir)
}

#[test]
fn proven_flat_f64_list_accesses_elide_bounds_and_tag_checks() {
    let mut types = TypeTable::new();
    let element = ty(&types, Primitive::Float);
    let list = MirType::semantic(types.array(element.semantic_id()));
    let (object, ir) = with_captured_ir(|| {
        emit_list_access(
            &types,
            list,
            element,
            &MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(0))),
        )
    });
    assert!(!names(&object, "__faber_clif_v1_list_f64_cell"));
    assert!(!names(&object, "__faber_clif_v1_list_get"));
    assert!(!names(&object, "__faber_clif_v1_list_set"));
    assert!(
        ir.iter().all(|func| !func.contains("icmp ult")),
        "proven f64 list access must not emit a bounds check:\n{}",
        ir.join("\n")
    );
}

#[test]
fn proven_flat_i64_list_accesses_elide_bounds_checks() {
    let mut types = TypeTable::new();
    let integer = ty(&types, Primitive::Int);
    let explicit =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64));
    for element in [integer, explicit] {
        let list = MirType::semantic(types.array(element.semantic_id()));
        let (object, ir) = with_captured_ir(|| {
            emit_list_access(
                &types,
                list,
                element,
                &MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(0))),
            )
        });
        assert!(!names(&object, "__faber_clif_v1_list_get"));
        assert!(!names(&object, "__faber_clif_v1_list_set"));
        assert!(!names(&object, "__faber_clif_v1_list_i64_cell"));
        assert!(
            ir.iter().all(|func| !func.contains("icmp ult")),
            "proven i64 list access must not emit a bounds check:\n{}",
            ir.join("\n")
        );
    }
}

#[test]
fn unproven_flat_scalar_list_accesses_keep_checked_get_and_set() {
    let mut types = TypeTable::new();
    let f64 = ty(&types, Primitive::Float);
    let integer = ty(&types, Primitive::Int);
    let boolean = ty(&types, Primitive::Bool);
    let flat = MirType::semantic(types.array(f64.semantic_id()));
    let integers = MirType::semantic(types.array(integer.semantic_id()));
    let bools = MirType::semantic(types.array(boolean.semantic_id()));
    let index = || MirOperand::Constant(MirConstant::Int(0));
    for (list, element) in [(flat, f64), (integers, integer), (bools, boolean)] {
        let (object, ir) = with_captured_ir(|| {
            emit_list_access(&types, list, element, &MirProjection::Index(index()))
        });
        assert!(names(&object, "__faber_clif_v1_list_get"));
        assert!(names(&object, "__faber_clif_v1_list_set"));
        assert!(!names(&object, "__faber_clif_v1_list_f64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_i64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_bool_cell"));
        assert!(
            ir.iter().any(|func| func.contains("icmp ult")),
            "unproven scalar list access must retain its bounds check"
        );
    }
    let (proven_bool, ir) = with_captured_ir(|| {
        emit_list_access(&types, bools, boolean, &MirProjection::ProvenIndex(index()))
    });
    assert!(!names(&proven_bool, "__faber_clif_v1_list_get"));
    assert!(!names(&proven_bool, "__faber_clif_v1_list_set"));
    assert!(!names(&proven_bool, "__faber_clif_v1_list_bool_cell"));
    assert!(ir.iter().all(|func| !func.contains("icmp ult")));
}

#[test]
fn proven_known_layout_list_variants_elide_bounds_checks() {
    let mut types = TypeTable::new();
    let f64 = ty(&types, Primitive::Float);
    let f32 =
        MirType::semantic(types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32));
    let i32 =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32));
    let u64 =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U64));
    let narrow = MirType::semantic(types.array(f32.semantic_id()));
    let i32s = MirType::semantic(types.array(i32.semantic_id()));
    let u64s = MirType::semantic(types.array(u64.semantic_id()));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let vector = MirType::semantic(types.intern(Type::Vector(f64.semantic_id(), extent)));
    let bounded = MirType::semantic(types.bounded_array(f64.semantic_id(), extent));
    let ranged = MirType::semantic(types.ranged_array(f64.semantic_id(), 1, Some(4)));
    let index = || MirOperand::Constant(MirConstant::Int(0));
    for (list, element, projection) in [
        (narrow, f32, MirProjection::ProvenIndex(index())),
        (i32s, i32, MirProjection::ProvenIndex(index())),
        (u64s, u64, MirProjection::ProvenIndex(index())),
        (vector, f64, MirProjection::ProvenIndex(index())),
        (bounded, f64, MirProjection::ProvenIndex(index())),
        (ranged, f64, MirProjection::ProvenIndex(index())),
    ] {
        let (object, ir) =
            with_captured_ir(|| emit_list_access(&types, list, element, &projection));
        assert!(!names(&object, "__faber_clif_v1_list_f64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_i64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_bool_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_get"));
        assert!(!names(&object, "__faber_clif_v1_list_set"));
        assert!(
            ir.iter().all(|func| !func.contains("icmp ult")),
            "proven known-layout list access must elide bounds checks:\n{}",
            ir.join("\n")
        );
    }
}

#[test]
fn proven_known_layout_list_reads_and_writes_elide_bounds_checks_in_clif_ir() {
    let mut types = TypeTable::new();
    let f64_ty = ty(&types, Primitive::Float);
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = ty(&types, Primitive::Int);
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let u8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let bool_ty = ty(&types, Primitive::Bool);
    let b8_ty = MirType::semantic(types.bits(BitsWidth::B8));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let int_array = types.array(int_ty.semantic_id());
    let mut_ref_ints =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Mutable, int_array));
    let cases = [
        (
            "list<f64>",
            MirType::semantic(types.array(f64_ty.semantic_id())),
            f64_ty,
        ),
        (
            "list<f32>",
            MirType::semantic(types.array(f32_ty.semantic_id())),
            f32_ty,
        ),
        (
            "list<signed>",
            MirType::semantic(types.array(int_ty.semantic_id())),
            int_ty,
        ),
        (
            "list<i32>",
            MirType::semantic(types.array(i32_ty.semantic_id())),
            i32_ty,
        ),
        (
            "list<u8>",
            MirType::semantic(types.array(u8_ty.semantic_id())),
            u8_ty,
        ),
        (
            "list<u64>",
            MirType::semantic(types.array(u64_ty.semantic_id())),
            u64_ty,
        ),
        (
            "list<bool>",
            MirType::semantic(types.array(bool_ty.semantic_id())),
            bool_ty,
        ),
        (
            "bounded_array<signed>",
            MirType::semantic(types.bounded_array(int_ty.semantic_id(), extent)),
            int_ty,
        ),
        (
            "ranged_array<f64>",
            MirType::semantic(types.ranged_array(f64_ty.semantic_id(), 1, Some(4))),
            f64_ty,
        ),
        (
            "vector<f64, 4>",
            MirType::semantic(types.intern(Type::Vector(f64_ty.semantic_id(), extent))),
            f64_ty,
        ),
        ("ref mut list<signed>", mut_ref_ints, int_ty),
    ];

    let idx = MirOperand::Constant(MirConstant::Int(1));
    for (label, list, element) in cases {
        let (proven_bytes, proven_ir) = lower_sequence_with_ir(
            &types,
            list,
            element,
            &MirProjection::ProvenIndex(idx.clone()),
            true,
        );
        let proven_joined = proven_ir.join("\n");
        assert!(
            !names(&proven_bytes, abi::LIST_GET.name),
            "{label}: proven read must not import list_get"
        );
        assert!(
            !names(&proven_bytes, abi::LIST_SET.name),
            "{label}: proven write must not import list_set"
        );
        assert!(
            !names(&proven_bytes, abi::LIST_F64_CELL.name),
            "{label}: proven access must not import list_f64_cell"
        );
        assert!(
            !proven_joined.contains("icmp ult"),
            "{label}: proven access must elide unsigned bounds compare:\n{proven_joined}"
        );
        assert_eq!(
            proven_joined.matches("brif ").count(),
            1,
            "{label}: proven access must only keep the prologue call-depth branch:\n{proven_joined}"
        );

        let (unproven_bytes, unproven_ir) = lower_sequence_with_ir(
            &types,
            list,
            element,
            &MirProjection::Index(idx.clone()),
            true,
        );
        let unproven_joined = unproven_ir.join("\n");
        assert!(
            names(&unproven_bytes, abi::LIST_GET.name),
            "{label}: unproven read must retain list_get fallback"
        );
        assert!(
            names(&unproven_bytes, abi::LIST_SET.name),
            "{label}: unproven write must retain list_set fallback"
        );
        assert_eq!(
            unproven_joined.matches("icmp ult").count(),
            2,
            "{label}: unproven read and write must retain both unsigned bounds compares:\n{unproven_joined}"
        );
        assert_eq!(
            unproven_joined.matches("brif ").count(),
            3,
            "{label}: unproven read and write must emit both bounds branches:\n{unproven_joined}"
        );
    }

    let packed_cases = [
        (
            "list<b8>",
            MirType::semantic(types.array(b8_ty.semantic_id())),
            b8_ty,
        ),
        ("bytes", ty(&types, Primitive::Bytes), b8_ty),
        (
            "bounded_bytes",
            MirType::semantic(types.intern(Type::BoundedBytes { capacity: extent })),
            b8_ty,
        ),
    ];
    for (label, list, element) in packed_cases {
        let (proven_bytes, proven_ir) = lower_sequence_with_ir(
            &types,
            list,
            element,
            &MirProjection::ProvenIndex(idx.clone()),
            true,
        );
        let proven_joined = proven_ir.join("\n");
        assert!(
            !names(&proven_bytes, abi::PACKED_BYTE_LIST_GET.name)
                && !names(&proven_bytes, abi::LIST_GET.name),
            "{label}: proven read must not import packed_byte_list_get or list_get"
        );
        assert!(
            !names(&proven_bytes, abi::PACKED_BYTE_LIST_SET.name)
                && !names(&proven_bytes, abi::LIST_SET.name),
            "{label}: proven write must not import packed_byte_list_set or list_set"
        );
        assert!(
            proven_joined.contains("uload8.i64"),
            "{label}: proven read must emit 1 B/byte uload8.i64:\n{proven_joined}"
        );
        assert!(
            !proven_joined.contains("ishl_imm"),
            "{label}: proven packed byte access must index with stride 1 (no shift):\n{proven_joined}"
        );
        assert!(
            !proven_joined.contains("icmp ult"),
            "{label}: proven access must elide unsigned bounds compare:\n{proven_joined}"
        );
        assert_eq!(
            proven_joined.matches("brif ").count(),
            1,
            "{label}: proven access must only keep the prologue call-depth branch:\n{proven_joined}"
        );

        let (unproven_bytes, unproven_ir) = lower_sequence_with_ir(
            &types,
            list,
            element,
            &MirProjection::Index(idx.clone()),
            true,
        );
        let unproven_joined = unproven_ir.join("\n");
        assert!(
            names(&unproven_bytes, abi::PACKED_BYTE_LIST_GET.name),
            "{label}: unproven read must retain packed_byte_list_get fallback"
        );
        assert!(
            names(&unproven_bytes, abi::PACKED_BYTE_LIST_SET.name),
            "{label}: unproven write must retain packed_byte_list_set fallback"
        );
        assert_eq!(
            unproven_joined.matches("icmp ult").count(),
            2,
            "{label}: unproven read and write must retain both unsigned bounds compares:\n{unproven_joined}"
        );
        assert_eq!(
            unproven_joined.matches("brif ").count(),
            3,
            "{label}: unproven read and write must emit both bounds branches:\n{unproven_joined}"
        );
    }
}

#[test]
fn proven_unknown_or_unsupported_list_layouts_retain_checked_fallback() {
    let mut types = TypeTable::new();
    let int_id = types.primitive(Primitive::Int);
    let text_id = types.primitive(Primitive::String);
    let value_ty = ty(&types, Primitive::Value);
    let json_ty = ty(&types, Primitive::Json);
    let unknown_ty = ty(&types, Primitive::Unknown);
    let opt_int = MirType::semantic(types.option(int_id));
    let union_ty = MirType::semantic(types.intern(Type::Union(vec![int_id, text_id])));
    let wide_i128 =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let tuple_ty = MirType::semantic(types.tuple(vec![int_id, int_id]));
    let idx = MirOperand::Constant(MirConstant::Int(0));

    let checked_read_write = [
        (
            "list<value>",
            MirType::semantic(types.array(value_ty.semantic_id())),
            value_ty,
        ),
        (
            "list<json>",
            MirType::semantic(types.array(json_ty.semantic_id())),
            json_ty,
        ),
        (
            "list<unknown>",
            MirType::semantic(types.array(unknown_ty.semantic_id())),
            unknown_ty,
        ),
        (
            "list<int?>",
            MirType::semantic(types.array(opt_int.semantic_id())),
            opt_int,
        ),
        (
            "list<int | text>",
            MirType::semantic(types.array(union_ty.semantic_id())),
            union_ty,
        ),
    ];
    for (label, list, element) in checked_read_write {
        let (bytes, ir) = lower_sequence_with_ir(
            &types,
            list,
            element,
            &MirProjection::ProvenIndex(idx.clone()),
            true,
        );
        let joined = ir.join("\n");
        assert!(
            names(&bytes, abi::LIST_GET.name) && names(&bytes, abi::LIST_SET.name),
            "{label}: dynamic/sum layout must keep checked list_get and list_set"
        );
        assert!(
            joined.contains("icmp ult"),
            "{label}: dynamic/sum layout must retain bounds check:\n{joined}"
        );
    }

    // Wide elements (`i128`) use indirect `wide_storage` and keep checked read + `LIST_SET_WIDE`.
    let wide_list = MirType::semantic(types.array(wide_i128.semantic_id()));
    let (wide_bytes, wide_ir) = lower_sequence_with_ir(
        &types,
        wide_list,
        wide_i128,
        &MirProjection::ProvenIndex(idx.clone()),
        true,
    );
    assert!(names(&wide_bytes, abi::LIST_GET.name));
    assert!(names(&wide_bytes, abi::LIST_SET_WIDE.name));
    assert!(wide_ir.join("\n").contains("icmp ult"));

    // Tuple reads are heterogeneous and keep checked `list_get`.
    let (tuple_bytes, tuple_ir) = lower_sequence_with_ir(
        &types,
        tuple_ty,
        MirType::semantic(int_id),
        &MirProjection::ProvenIndex(idx),
        false,
    );
    assert!(names(&tuple_bytes, abi::LIST_GET.name));
    assert!(tuple_ir.join("\n").contains("icmp ult"));
}

#[test]
fn proven_dense_tensor_reads_and_writes_elide_bounds_checks_and_coordinate_lists() {
    let mut types = TypeTable::new();
    let d4 = types.intern_index(IndexExpr::Literal(4));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let rank1 = types.intern_index(IndexExpr::Tuple(vec![d4]));
    let rank2 = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let elements = [
        (
            "f64",
            types.sized_numeric(Primitive::Float, NumericWidth::F64),
            rank1,
        ),
        (
            "f32",
            types.sized_numeric(Primitive::Float, NumericWidth::F32),
            rank1,
        ),
        (
            "i64",
            types.sized_numeric(Primitive::Int, NumericWidth::I64),
            rank1,
        ),
        (
            "i32",
            types.sized_numeric(Primitive::Int, NumericWidth::I32),
            rank1,
        ),
        (
            "u8",
            types.sized_numeric(Primitive::Int, NumericWidth::U8),
            rank1,
        ),
        (
            "u32",
            types.sized_numeric(Primitive::Int, NumericWidth::U32),
            rank1,
        ),
        (
            "u64",
            types.sized_numeric(Primitive::Int, NumericWidth::U64),
            rank1,
        ),
        ("bool", types.primitive(Primitive::Bool), rank1),
        (
            "rank2_f64",
            types.sized_numeric(Primitive::Float, NumericWidth::F64),
            rank2,
        ),
    ];
    let idx = MirOperand::Constant(MirConstant::Int(1));

    for (label, element_id, shape) in elements {
        let tensor = MirType::semantic(types.intern(Type::Tensor(element_id, shape)));
        let element = MirType::semantic(element_id);

        // Proven read uses `TENSOR_INDEX_UNCHECKED` only.
        let (proven_read, _) = lower_tensor_access_with_ir(
            &types,
            tensor,
            element,
            &MirProjection::ProvenIndex(idx.clone()),
            false,
        );
        assert!(
            exact_symbol(&proven_read, abi::device::TENSOR_INDEX_UNCHECKED.name),
            "{label}: proven tensor read must call tensor_index_unchecked"
        );
        assert!(
            !exact_symbol(&proven_read, abi::device::TENSOR_INDEX.name),
            "{label}: proven tensor read must not call checked tensor_index"
        );

        // Unproven read stays on checked `TENSOR_INDEX`.
        let (unproven_read, _) = lower_tensor_access_with_ir(
            &types,
            tensor,
            element,
            &MirProjection::Index(idx.clone()),
            false,
        );
        assert!(
            exact_symbol(&unproven_read, abi::device::TENSOR_INDEX.name),
            "{label}: unproven tensor read must keep checked tensor_index"
        );
        assert!(
            !exact_symbol(&unproven_read, abi::device::TENSOR_INDEX_UNCHECKED.name),
            "{label}: unproven tensor read must not use tensor_index_unchecked"
        );

        // Proven write uses `TENSOR_SET_INDEX_UNCHECKED` with no coordinate list or extent calls.
        let (proven_write, _) = lower_tensor_access_with_ir(
            &types,
            tensor,
            element,
            &MirProjection::ProvenIndex(idx.clone()),
            true,
        );
        assert!(
            exact_symbol(&proven_write, abi::device::TENSOR_SET_INDEX_UNCHECKED.name),
            "{label}: proven tensor write must call tensor_set_index_unchecked"
        );
        assert!(!exact_symbol(&proven_write, abi::device::TENSOR_SET.name));
        assert!(!exact_symbol(
            &proven_write,
            abi::device::TENSOR_EXTENT.name
        ));
        assert!(!exact_symbol(&proven_write, abi::LIST_NEW.name));
        assert!(!exact_symbol(&proven_write, abi::LIST_PUSH.name));

        // Unproven write stays on checked `TENSOR_SET` with coordinate list construction.
        let (unproven_write, _) = lower_tensor_access_with_ir(
            &types,
            tensor,
            element,
            &MirProjection::Index(idx.clone()),
            true,
        );
        assert!(
            exact_symbol(&unproven_write, abi::device::TENSOR_SET.name),
            "{label}: unproven tensor write must keep checked tensor_set"
        );
        assert!(!exact_symbol(
            &unproven_write,
            abi::device::TENSOR_SET_INDEX_UNCHECKED.name
        ));
    }
}

#[test]
fn proven_non_dense_tensor_layouts_keep_checked_bridge_helpers() {
    let mut types = TypeTable::new();
    let d4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d4]));
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let lane_width = types.intern_index(IndexExpr::Literal(2));
    let vec2_f32 = types.intern(Type::Vector(f32_id, lane_width));
    let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let cf32_id = types.complex(f32_id);
    let packed_u4 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let f16_id = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_id = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let text_id = types.primitive(Primitive::String);
    let idx = MirOperand::Constant(MirConstant::Int(1));

    for (label, element_id, test_write) in [
        ("d64", d64_id, true),
        ("cf32", cf32_id, true),
        ("vec2<f32>", vec2_f32, true),
        ("packed u4", packed_u4, true),
        ("f16", f16_id, true),
        ("bf16", bf16_id, true),
        ("string", text_id, true),
    ] {
        let tensor = MirType::semantic(types.intern(Type::Tensor(element_id, shape)));
        let element = MirType::semantic(element_id);

        let (read_bytes, _) = lower_tensor_access_with_ir(
            &types,
            tensor,
            element,
            &MirProjection::ProvenIndex(idx.clone()),
            false,
        );
        assert!(
            exact_symbol(&read_bytes, abi::device::TENSOR_INDEX.name),
            "{label}: non-dense tensor read must fall back to checked tensor_index"
        );
        assert!(
            !exact_symbol(&read_bytes, abi::device::TENSOR_INDEX_UNCHECKED.name),
            "{label}: non-dense tensor read must not use tensor_index_unchecked"
        );

        if test_write {
            let (write_bytes, _) = lower_tensor_access_with_ir(
                &types,
                tensor,
                element,
                &MirProjection::ProvenIndex(idx.clone()),
                true,
            );
            assert!(
                exact_symbol(&write_bytes, abi::device::TENSOR_SET.name),
                "{label}: non-dense tensor write must fall back to checked tensor_set"
            );
            assert!(
                !exact_symbol(&write_bytes, abi::device::TENSOR_SET_INDEX_UNCHECKED.name),
                "{label}: non-dense tensor write must not use tensor_set_index_unchecked"
            );
        }
    }
}

/// Shared JIT test list using the exact `FaberClifListHeader` prefix read by inline CLIF code.
#[repr(C)]
struct JitList {
    header: FaberClifListHeader,
    backing: Vec<FaberClifListCell>,
}

impl JitList {
    fn new_boxed() -> *mut Self {
        let mut list = Box::new(Self {
            header: FaberClifListHeader {
                items: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
                wide_storage: std::ptr::null_mut(),
                wide_len: 0,
                wide_capacity: 0,
            },
            backing: Vec::new(),
        });
        list.sync();
        Box::into_raw(list)
    }

    fn sync(&mut self) {
        self.header.items = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
    }

    fn push(&mut self, tag: i32, bits: i64) {
        self.backing.push(FaberClifListCell { tag, _pad: 0, bits });
        self.sync();
    }
}

#[repr(C)]
#[derive(Default)]
struct JitProbeArena {
    /// Leading call-depth slot at `ARENA_CALL_DEPTH_OFFSET` (0) updated by generated function entries.
    call_depth: i64,
    roots: [i64; 16],
    checked_list_gets: usize,
    checked_list_sets: usize,
    checked_tensor_reads: usize,
    unchecked_tensor_reads: usize,
    checked_tensor_writes: usize,
    unchecked_tensor_writes: usize,
    tensor_cells: Vec<i64>,
    lists: Vec<*mut JitList>,
}

impl Drop for JitProbeArena {
    fn drop(&mut self) {
        for ptr in self.lists.drain(..) {
            // SAFETY: every pointer came from `JitList::new_boxed` in this probe.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

unsafe extern "C" fn stub_display_tokens(
    _arena: *const c_void,
    _t: *const u8,
    _tl: i64,
    _f: *const u8,
    _fl: i64,
    _n: *const u8,
    _nl: i64,
    _u: *const u8,
    _ul: i64,
) {
}
unsafe extern "C" fn stub_boundary(_arena: *const c_void) {}
unsafe extern "C" fn stub_frame_enter(arena: *mut c_void, _slots: i64) -> *mut i64 {
    unsafe { &mut *arena.cast::<JitProbeArena>() }
        .roots
        .as_mut_ptr()
}
unsafe extern "C" fn stub_frame_leave(_arena: *const c_void, _base: *mut i64) {}
unsafe extern "C" fn stub_trap(_arena: *const c_void, _ptr: *const u8, _len: i64) {
    std::process::abort();
}
unsafe extern "C" fn stub_unexpected_call() -> i64 {
    std::process::abort();
}
unsafe extern "C" fn stub_list_new(arena: *mut c_void) -> *mut c_void {
    let ptr = JitList::new_boxed();
    unsafe { &mut *arena.cast::<JitProbeArena>() }
        .lists
        .push(ptr);
    ptr.cast()
}
unsafe extern "C" fn stub_list_push(_arena: *mut c_void, list: *mut c_void, tag: i32, bits: i64) {
    unsafe { &mut *list.cast::<JitList>() }.push(tag, bits);
}
unsafe extern "C" fn stub_counting_list_get(
    arena: *mut c_void,
    list: *const c_void,
    index: i64,
) -> i64 {
    unsafe { &mut *arena.cast::<JitProbeArena>() }.checked_list_gets += 1;
    let list = unsafe { &*list.cast::<JitList>() };
    usize::try_from(index)
        .ok()
        .and_then(|i| list.backing.get(i))
        .map_or(-999, |cell| cell.bits)
}
unsafe extern "C" fn stub_counting_list_set(
    arena: *mut c_void,
    list: *mut c_void,
    index: i64,
    tag: i32,
    bits: i64,
) {
    unsafe { &mut *arena.cast::<JitProbeArena>() }.checked_list_sets += 1;
    let list = unsafe { &mut *list.cast::<JitList>() };
    if let Some(cell) = usize::try_from(index)
        .ok()
        .and_then(|i| list.backing.get_mut(i))
    {
        *cell = FaberClifListCell { tag, _pad: 0, bits };
    }
}
unsafe extern "C" fn stub_tensor_empty(_arena: *mut c_void) -> i64 {
    1
}
unsafe extern "C" fn stub_tensor_create(
    arena: *mut c_void,
    _tag: i32,
    fill_bits: i64,
    _shape: *mut c_void,
    _kind: i64,
) -> i64 {
    let probe = unsafe { &mut *arena.cast::<JitProbeArena>() };
    probe.tensor_cells = vec![fill_bits; 4];
    1
}
unsafe extern "C" fn stub_tensor_extent(_arena: *mut c_void, _handle: i64, _axis: i32) -> i64 {
    4
}
unsafe extern "C" fn stub_tensor_index(arena: *mut c_void, _handle: i64, index: i64) -> i64 {
    let probe = unsafe { &mut *arena.cast::<JitProbeArena>() };
    probe.checked_tensor_reads += 1;
    probe.tensor_cells[usize::try_from(index).expect("valid index")]
}
unsafe extern "C" fn stub_tensor_index_unchecked(
    arena: *mut c_void,
    _handle: i64,
    index: i64,
) -> i64 {
    let probe = unsafe { &mut *arena.cast::<JitProbeArena>() };
    probe.unchecked_tensor_reads += 1;
    probe.tensor_cells[usize::try_from(index).expect("valid index")]
}
unsafe extern "C" fn stub_tensor_set(
    arena: *mut c_void,
    _handle: i64,
    coords: *mut c_void,
    _tag: i32,
    bits: i64,
) {
    let probe = unsafe { &mut *arena.cast::<JitProbeArena>() };
    probe.checked_tensor_writes += 1;
    let coords = unsafe { &*coords.cast::<JitList>() };
    let index = usize::try_from(coords.backing[0].bits).expect("valid coordinate");
    probe.tensor_cells[index] = bits;
}
unsafe extern "C" fn stub_tensor_set_index_unchecked(
    arena: *mut c_void,
    _handle: i64,
    index: i64,
    bits: i64,
) {
    let probe = unsafe { &mut *arena.cast::<JitProbeArena>() };
    probe.unchecked_tensor_writes += 1;
    probe.tensor_cells[usize::try_from(index).expect("valid index")] = bits;
}

#[test]
fn jit_proven_list_reads_and_writes_execute_inline_without_runtime_calls() {
    for (label, element_ty, init_a, init_b, write_val, expected_bits, expected_tag) in [
        (
            "f64",
            None::<NumericWidth>,
            MirConstant::Float(1.25),
            MirConstant::Float(3.5),
            MirConstant::Float(9.75),
            9.75_f64.to_bits().cast_signed(),
            abi::TAG_FLOAT,
        ),
        (
            "i64",
            Some(NumericWidth::I64),
            MirConstant::Int(10),
            MirConstant::Int(-20),
            MirConstant::Int(77),
            77_i64,
            abi::TAG_INT,
        ),
        (
            "u64",
            Some(NumericWidth::U64),
            MirConstant::UInt(5),
            MirConstant::UInt(9),
            MirConstant::UInt(42),
            42_i64,
            abi::TAG_U64,
        ),
    ] {
        let mut types = TypeTable::new();
        let element = match element_ty {
            None => ty(&types, Primitive::Float),
            Some(width) => MirType::semantic(types.sized_numeric(Primitive::Int, width)),
        };
        let list_ty = MirType::semantic(types.array(element.semantic_id()));
        let proven_1 = MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(1)));
        let cell = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![proven_1],
        };
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, list_ty), local(1, element)],
            temps: Vec::new(),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(init_a)),
                                MirAggregateItem::Operand(MirOperand::Constant(init_b)),
                            ]),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: cell.clone(),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(write_val)),
                            ty: element,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(cell)),
                            ty: element,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
            ],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))),
            return_ty: element,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        // Notice: `LIST_GET`, `LIST_SET`, and `LIST_F64_CELL` are wired to aborting stubs
        // (and aren't even imported!) proving zero runtime calls occur at proven sites.
        let runtime = [
            (
                abi::SET_DISPLAY_TOKENS.name,
                stub_display_tokens as *const u8,
            ),
            (abi::CALL_ENTER.name, stub_boundary as *const u8),
            (abi::CALL_LEAVE.name, stub_boundary as *const u8),
            (abi::TRAP.name, stub_trap as *const u8),
            (abi::LIST_NEW.name, stub_list_new as *const u8),
            (abi::LIST_PUSH.name, stub_list_push as *const u8),
            (abi::LIST_GET.name, stub_unexpected_call as *const u8),
            (abi::LIST_SET.name, stub_unexpected_call as *const u8),
            (abi::LIST_F64_CELL.name, stub_unexpected_call as *const u8),
        ];
        let image = lower_program_jit_value(&input, &runtime).expect("proven list JIT lowers");
        let mut arena = JitProbeArena::default();
        let mut out = [0_i64; 2];
        let status = unsafe {
            (image.value_entry())(std::ptr::from_mut(&mut arena).cast(), out.as_mut_ptr())
        };
        assert_eq!(status, 0, "{label}: JIT returned nonzero status");
        assert_eq!(
            out[1], expected_bits,
            "{label}: read-after-write payload mismatch"
        );
        assert_eq!(arena.lists.len(), 1);
        let stored_cell = unsafe { &*arena.lists[0] }.backing[1];
        assert_eq!(
            stored_cell.tag, expected_tag as i32,
            "{label}: stored tag mismatch"
        );
        assert_eq!(
            stored_cell.bits, expected_bits,
            "{label}: stored bits mismatch"
        );
    }
}

#[test]
fn jit_unproven_out_of_bounds_list_accesses_still_invoke_checked_runtime_fallback() {
    for bad_index in [-1_i64, 2_i64] {
        let mut types = TypeTable::new();
        let int_ty = ty(&types, Primitive::Int);
        let list_ty = MirType::semantic(types.array(int_ty.semantic_id()));
        let bad_cell = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(bad_index),
            ))],
        };
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, list_ty), local(1, int_ty)],
            temps: Vec::new(),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    3,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    4,
                                ))),
                            ]),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: bad_cell.clone(),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                            ty: int_ty,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(bad_cell)),
                            ty: int_ty,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
            ],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))),
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let runtime = [
            (
                abi::SET_DISPLAY_TOKENS.name,
                stub_display_tokens as *const u8,
            ),
            (abi::CALL_ENTER.name, stub_boundary as *const u8),
            (abi::CALL_LEAVE.name, stub_boundary as *const u8),
            (abi::TRAP.name, stub_trap as *const u8),
            (abi::LIST_NEW.name, stub_list_new as *const u8),
            (abi::LIST_PUSH.name, stub_list_push as *const u8),
            (abi::LIST_GET.name, stub_counting_list_get as *const u8),
            (abi::LIST_SET.name, stub_counting_list_set as *const u8),
        ];
        let image = lower_program_jit_value(&input, &runtime).expect("unproven list JIT lowers");
        let mut arena = JitProbeArena::default();
        let mut out = [0_i64; 2];
        let status = unsafe {
            (image.value_entry())(std::ptr::from_mut(&mut arena).cast(), out.as_mut_ptr())
        };
        assert_eq!(status, 0);
        assert_eq!(
            arena.checked_list_sets, 1,
            "index {bad_index} must fall back to list_set"
        );
        assert_eq!(
            arena.checked_list_gets, 1,
            "index {bad_index} must fall back to list_get"
        );
        assert_eq!(out[1], -999);
    }
}

#[test]
fn jit_proven_vs_unproven_dense_tensor_reads_and_writes_dispatch_expected_helpers() {
    for proven in [true, false] {
        let mut types = TypeTable::new();
        let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let d4 = types.intern_index(IndexExpr::Literal(4));
        let shape = types.intern_index(IndexExpr::Tuple(vec![d4]));
        let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f64_id, shape)));
        let element_ty = MirType::semantic(f64_id);
        let index_op = MirOperand::Constant(MirConstant::Int(2));
        let projection = if proven {
            MirProjection::ProvenIndex(index_op)
        } else {
            MirProjection::Index(index_op)
        };
        let cell = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![projection],
        };
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor_ty), local(1, element_ty)],
            temps: Vec::new(),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tensor_ty,
                            fields: MirAggregateFields::Ordered(Vec::new()),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: cell.clone(),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(
                                6.5,
                            ))),
                            ty: element_ty,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(cell)),
                            ty: element_ty,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
            ],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))),
            return_ty: element_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let runtime = [
            (
                abi::SET_DISPLAY_TOKENS.name,
                stub_display_tokens as *const u8,
            ),
            (abi::CALL_ENTER.name, stub_boundary as *const u8),
            (abi::CALL_LEAVE.name, stub_boundary as *const u8),
            (abi::TRAP.name, stub_trap as *const u8),
            (abi::LIST_NEW.name, stub_list_new as *const u8),
            (abi::LIST_PUSH.name, stub_list_push as *const u8),
            (abi::device::FRAME_ENTER.name, stub_frame_enter as *const u8),
            (abi::device::FRAME_LEAVE.name, stub_frame_leave as *const u8),
            (abi::device::DEVICE_FINISH.name, stub_boundary as *const u8),
            (
                abi::device::TENSOR_EMPTY.name,
                stub_tensor_empty as *const u8,
            ),
            (
                abi::device::TENSOR_CREATE.name,
                stub_tensor_create as *const u8,
            ),
            (
                abi::device::TENSOR_EXTENT.name,
                stub_tensor_extent as *const u8,
            ),
            (
                abi::device::TENSOR_INDEX.name,
                stub_tensor_index as *const u8,
            ),
            (
                abi::device::TENSOR_INDEX_UNCHECKED.name,
                stub_tensor_index_unchecked as *const u8,
            ),
            (abi::device::TENSOR_SET.name, stub_tensor_set as *const u8),
            (
                abi::device::TENSOR_SET_INDEX_UNCHECKED.name,
                stub_tensor_set_index_unchecked as *const u8,
            ),
        ];
        let image = lower_program_jit_value(&input, &runtime).expect("tensor JIT lowers");
        let mut arena = JitProbeArena::default();
        arena.tensor_cells = vec![0; 4];
        let mut out = [0_i64; 2];
        let status = unsafe {
            (image.value_entry())(std::ptr::from_mut(&mut arena).cast(), out.as_mut_ptr())
        };
        assert_eq!(status, 0);
        assert_eq!(out[1], 6.5_f64.to_bits().cast_signed());
        if proven {
            assert_eq!(arena.unchecked_tensor_writes, 1);
            assert_eq!(arena.unchecked_tensor_reads, 1);
            assert_eq!(arena.checked_tensor_writes, 0);
            assert_eq!(arena.checked_tensor_reads, 0);
            assert_eq!(
                arena.lists.len(),
                0,
                "proven dense tensor write must not allocate a coordinate list"
            );
        } else {
            assert_eq!(arena.checked_tensor_writes, 1);
            assert_eq!(arena.checked_tensor_reads, 1);
            assert_eq!(arena.unchecked_tensor_writes, 0);
            assert_eq!(arena.unchecked_tensor_reads, 0);
            assert_eq!(arena.lists.len(), 1);
        }
    }
}
