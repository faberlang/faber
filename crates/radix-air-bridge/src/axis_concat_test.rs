//! `axis_concat`: AIR concat, its slice-based reverse companion, and the executable MIR.

use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::transform_reverse_ad;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
    AirParam, AirProgram, AirTensorOp, AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirCallee,
    MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirPlace, MirProjection, MirRuntimeCall, MirSermoOp, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_mir_clif::abi;
use radix_types::{IndexExpr, Primitive, Type, TypeTable};
use std::ffi::c_void;

fn concat_primal(repeat_first: bool, types: &mut TypeTable) -> AirFunction {
    fn shape(types: &mut TypeTable, dims: &[u64]) -> radix_types::IndexId {
        let dims = dims
            .iter()
            .map(|n| types.intern_index(IndexExpr::Literal(*n)))
            .collect();
        types.intern_index(IndexExpr::Tuple(dims))
    }
    let elem = types.primitive(Primitive::Float);
    let a_shape = shape(types, &[2, 2]);
    let b_shape = shape(types, &[2, 3]);
    let out_shape = shape(types, &[2, if repeat_first { 4 } else { 5 }]);
    let a_ty = types.tensor_with_shape(elem, a_shape);
    let b_ty = types.tensor_with_shape(elem, b_shape);
    let out_ty = types.tensor_with_shape(elem, out_shape);
    types.unit();
    types.tuple(vec![a_ty, b_ty]);
    types.tuple(vec![a_ty, a_ty]);
    let span = Span::default();
    let param = |value: AirValueId, ty, name: Symbol| AirParam {
        value,
        source: DefId(42),
        name: Some(name),
        ty,
        mode: HirParamMode::Owned,
        span,
    };
    AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![
            param(AirValueId(0), a_ty, Symbol(0)),
            param(AirValueId(1), b_ty, Symbol(1)),
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Concat { axis: 1 },
                    args: if repeat_first {
                        vec![AirValueId(0), AirValueId(0)]
                    } else {
                        vec![AirValueId(0), AirValueId(1)]
                    },
                },
                ty: out_ty,
                span,
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            span,
        ),
        return_ty: out_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn companion_of(primal: &AirFunction, types: &TypeTable) -> AirFunction {
    transform_reverse_ad(
        primal,
        &mut AirNameAllocator::new(),
        types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(1),
        &FxHashMap::default(),
    )
    .unwrap()
}

/// Row-major concat along axis 1 of two `[2, w]` peers.
fn concat(a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..2)
        .flat_map(|r| {
            a[2 * r..2 * r + 2]
                .iter()
                .chain(&b[3 * r..3 * r + 3])
                .copied()
        })
        .collect()
}

#[derive(Clone)]
struct JitTensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

fn companion_tensor(data: &[f64], shape: &[usize]) -> JitTensor {
    assert_eq!(data.len(), shape.iter().product::<usize>());
    JitTensor {
        shape: shape.to_vec(),
        data: data.to_vec(),
    }
}

#[repr(C)]
struct JitListCell {
    tag: i32,
    _pad: i32,
    bits: i64,
}

#[repr(C)]
struct JitList {
    items: *mut JitListCell,
    len: usize,
    capacity: usize,
    wide_storage: *mut u64,
    wide_len: usize,
    wide_capacity: usize,
    backing: Vec<JitListCell>,
}

impl JitList {
    fn new_boxed() -> Box<Self> {
        let mut list = Box::new(Self {
            items: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            wide_storage: std::ptr::null_mut(),
            wide_len: 0,
            wide_capacity: 0,
            backing: Vec::new(),
        });
        list.sync();
        list
    }

    fn sync(&mut self) {
        self.items = self.backing.as_mut_ptr();
        self.len = self.backing.len();
        self.capacity = self.backing.capacity();
    }
}

struct AxisConcatJitHost {
    seed_inputs: Vec<JitTensor>,
    seed_cursor: usize,
    tensors: Vec<JitTensor>,
    lists: Vec<Box<JitList>>,
    frames: Vec<Vec<i64>>,
    printed_gradients: Vec<Vec<f64>>,
    texts: Vec<Box<[u8]>>,
}

impl AxisConcatJitHost {
    fn new(inputs: &[JitTensor]) -> Self {
        Self {
            seed_inputs: inputs.to_vec(),
            seed_cursor: 0,
            tensors: Vec::new(),
            lists: Vec::new(),
            frames: Vec::new(),
            printed_gradients: Vec::new(),
            texts: Vec::new(),
        }
    }

    fn alloc_tensor(&mut self, tensor: JitTensor) -> i64 {
        self.tensors.push(tensor);
        i64::try_from(self.tensors.len()).expect("tensor handle fits i64")
    }

    fn tensor(&self, handle: i64) -> &JitTensor {
        let index = usize::try_from(handle)
            .ok()
            .and_then(|h| h.checked_sub(1))
            .expect("valid one-based tensor handle");
        &self.tensors[index]
    }
}

extern "C" fn set_display_tokens(
    _: *mut AxisConcatJitHost,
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

extern "C" fn call_boundary(_: *mut AxisConcatJitHost) {}

extern "C" fn tensor_pin(_: *mut AxisConcatJitHost, _: i64) {}

unsafe extern "C" fn frame_enter(host: *mut AxisConcatJitHost, words: i64) -> *mut c_void {
    // SAFETY: JIT passes a live `&mut AxisConcatJitHost` as arena.
    let host = unsafe { &mut *host };
    let count = usize::try_from(words).expect("non-negative frame words");
    host.frames.push(vec![0i64; count.max(1)]);
    host.frames
        .last_mut()
        .expect("frame pushed")
        .as_mut_ptr()
        .cast()
}

unsafe extern "C" fn frame_leave(host: *mut AxisConcatJitHost, _base: *mut c_void) {
    // SAFETY: JIT passes a live `&mut AxisConcatJitHost` as arena.
    let host = unsafe { &mut *host };
    let _ = host.frames.pop();
}

unsafe extern "C" fn list_new(host: *mut AxisConcatJitHost) -> *mut c_void {
    // SAFETY: JIT passes a live `&mut AxisConcatJitHost` as arena.
    let host = unsafe { &mut *host };
    let mut list = JitList::new_boxed();
    let ptr: *mut JitList = &raw mut *list;
    host.lists.push(list);
    ptr.cast()
}

unsafe extern "C" fn list_push(
    _host: *mut AxisConcatJitHost,
    list: *mut c_void,
    tag: i32,
    bits: i64,
) {
    // SAFETY: JIT passes a live `JitList` pointer returned by `list_new`.
    let list = unsafe { &mut *list.cast::<JitList>() };
    list.backing.push(JitListCell { tag, _pad: 0, bits });
    list.sync();
}

unsafe extern "C" fn tensor_empty(host: *mut AxisConcatJitHost) -> i64 {
    // SAFETY: JIT passes a live `&mut AxisConcatJitHost` as arena.
    let host = unsafe { &mut *host };
    let tensor = host.seed_inputs[host.seed_cursor].clone();
    host.seed_cursor += 1;
    host.alloc_tensor(tensor)
}

unsafe extern "C" fn tensor_concat(
    host: *mut AxisConcatJitHost,
    axis: i64,
    peers_ptr: *const i64,
    peer_count: i64,
) -> i64 {
    // SAFETY: JIT passes a live host and stack-allocated array of `peer_count` tensor handles.
    let host = unsafe { &mut *host };
    let axis = usize::try_from(axis).expect("non-negative concat axis");
    let count = usize::try_from(peer_count).expect("non-negative peer count");
    let handles = unsafe { std::slice::from_raw_parts(peers_ptr, count) };
    let peers: Vec<JitTensor> = handles.iter().map(|&h| host.tensor(h).clone()).collect();
    assert!(!peers.is_empty());
    let mut out_shape = peers[0].shape.clone();
    out_shape[axis] = peers.iter().map(|p| p.shape[axis]).sum();
    let outer: usize = out_shape[..axis].iter().product();
    let inner: usize = out_shape[axis + 1..].iter().product();
    let mut data = Vec::with_capacity(out_shape.iter().product());
    for o in 0..outer {
        for peer in &peers {
            let chunk = peer.shape[axis] * inner;
            let start = o * chunk;
            data.extend_from_slice(&peer.data[start..start + chunk]);
        }
    }
    host.alloc_tensor(JitTensor {
        shape: out_shape,
        data,
    })
}

unsafe extern "C" fn tensor_slice_axis(
    host: *mut AxisConcatJitHost,
    axis: i64,
    index: i64,
    source_handle: i64,
    witnesses_ptr: *const i64,
    witness_count: i64,
) -> i64 {
    // SAFETY: JIT passes a live host and stack-allocated array of `witness_count` handles.
    let host = unsafe { &mut *host };
    let axis = usize::try_from(axis).expect("non-negative slice axis");
    let index = usize::try_from(index).expect("non-negative slice index");
    let count = usize::try_from(witness_count).expect("non-negative witness count");
    let handles = unsafe { std::slice::from_raw_parts(witnesses_ptr, count) };
    let source = host.tensor(source_handle).clone();
    let witness_extents: Vec<usize> = handles
        .iter()
        .map(|&h| host.tensor(h).shape[axis])
        .collect();
    let offset: usize = witness_extents[..index].iter().sum();
    let width = witness_extents[index];
    let mut out_shape = source.shape.clone();
    out_shape[axis] = width;
    let outer: usize = source.shape[..axis].iter().product();
    let inner: usize = source.shape[axis + 1..].iter().product();
    let src_stride = source.shape[axis] * inner;
    let mut data = Vec::with_capacity(out_shape.iter().product());
    for o in 0..outer {
        let start = o * src_stride + offset * inner;
        data.extend_from_slice(&source.data[start..start + width * inner]);
    }
    host.alloc_tensor(JitTensor {
        shape: out_shape,
        data,
    })
}

unsafe extern "C" fn tensor_fill(
    host: *mut AxisConcatJitHost,
    handle: i64,
    tag: i32,
    bits: i64,
    _copy: i32,
) -> i64 {
    // SAFETY: JIT passes a live host and tensor handle.
    let host = unsafe { &mut *host };
    let shape = host.tensor(handle).shape.clone();
    let value = if i64::from(tag) == abi::TAG_FLOAT {
        f64::from_bits(bits.cast_unsigned())
    } else {
        #[expect(clippy::cast_precision_loss)]
        {
            bits as f64
        }
    };
    let len = shape.iter().product();
    host.alloc_tensor(JitTensor {
        shape,
        data: vec![value; len],
    })
}

unsafe extern "C" fn tensor_method(
    host: *mut AxisConcatJitHost,
    op: i64,
    _lhs_tag: i32,
    lhs_bits: i64,
    _rhs_tag: i32,
    rhs_bits: i64,
    _kind: i64,
) -> i64 {
    // SAFETY: JIT passes a live host and two tensor handles for elementwise addition.
    let host = unsafe { &mut *host };
    assert_eq!(op, 0, "expected TensorAdd op code 0, got {op}");
    let lhs = host.tensor(lhs_bits).clone();
    let rhs = host.tensor(rhs_bits).clone();
    assert_eq!(lhs.shape, rhs.shape);
    let data = lhs.data.iter().zip(&rhs.data).map(|(a, b)| a + b).collect();
    host.alloc_tensor(JitTensor {
        shape: lhs.shape,
        data,
    })
}

unsafe extern "C" fn list_get(_host: *mut AxisConcatJitHost, list: *mut c_void, index: i64) -> i64 {
    // SAFETY: JIT passes a live `JitList` pointer returned by `list_new`.
    let list = unsafe { &*list.cast::<JitList>() };
    let elem_idx = usize::try_from(index).expect("non-negative list index");
    list.backing[elem_idx].bits
}

unsafe extern "C" fn tensor_flatten(host: *mut AxisConcatJitHost, handle: i64) -> *mut c_void {
    // SAFETY: JIT passes a live host and tensor handle.
    let host = unsafe { &mut *host };
    let mut list = JitList::new_boxed();
    for &v in &host.tensor(handle).data {
        list.backing.push(JitListCell {
            tag: i32::try_from(abi::TAG_FLOAT).expect("TAG_FLOAT fits i32"),
            _pad: 0,
            bits: v.to_bits().cast_signed(),
        });
    }
    list.sync();
    let ptr: *mut JitList = &raw mut *list;
    host.lists.push(list);
    ptr.cast()
}

unsafe extern "C" fn console_open(
    _host: *mut AxisConcatJitHost,
    route: *const u8,
    len: i64,
) -> i64 {
    // SAFETY: the JIT passes the route bytes and their length.
    let route = unsafe { std::slice::from_raw_parts(route, usize::try_from(len).unwrap()) };
    assert_eq!(route, b"consolum:dic");
    1
}

unsafe extern "C" fn list_text(
    host: *mut AxisConcatJitHost,
    list: *mut c_void,
    _dynamic: i32,
) -> *const u8 {
    // SAFETY: the JIT passes a flattened list and live host.
    let host = unsafe { &mut *host };
    let list = unsafe { &*list.cast::<JitList>() };
    let values = list
        .backing
        .iter()
        .map(|cell| f64::from_bits(cell.bits.cast_unsigned()))
        .collect::<Vec<_>>();
    let text = format!("{values:?}");
    let mut bytes = Vec::from(i64::try_from(text.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
    let bytes = bytes.into_boxed_slice();
    let ptr = bytes.as_ptr();
    host.texts.push(bytes);
    ptr
}

unsafe extern "C" fn console_send(
    host: *mut AxisConcatJitHost,
    handle: i64,
    tag: i32,
    bits: i64,
) -> i8 {
    assert_eq!(handle, 1);
    assert_eq!(i64::from(tag), abi::TAG_TEXT);
    // SAFETY: list_text returned this live, length-prefixed text.
    let ptr = bits as *const u8;
    let len = unsafe { std::ptr::read_unaligned(ptr.cast::<i64>()) };
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(8), usize::try_from(len).unwrap()) };
    let text = std::str::from_utf8(bytes).unwrap();
    let values = text.strip_prefix('[').unwrap().strip_suffix(']').unwrap();
    let row = if values.is_empty() {
        Vec::new()
    } else {
        values.split(", ").map(|v| v.parse().unwrap()).collect()
    };
    unsafe { &mut *host }.printed_gradients.push(row);
    1
}

unsafe extern "C" fn trap(_: *mut AxisConcatJitHost, ptr: *const u8, len: i64) {
    // SAFETY: trap passes a valid UTF-8 message from static rodata.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap_or(0)) };
    panic!(
        "unexpected CLIF JIT trap: {}",
        String::from_utf8_lossy(bytes)
    );
}

/// Execute a lowered companion via CLIF JIT with the given primal and
/// cotangent arguments and return each gradient-tuple element as a flat row.
fn executed_companion_gradients(
    companion: &AirFunction,
    types: &mut TypeTable,
    args: &[JitTensor],
) -> Vec<Vec<f64>> {
    let mut mir = to_mir_program(
        &AirProgram {
            functions: vec![companion.clone()],
        },
        &AirToMirContext::new(),
    )
    .unwrap();
    let span = Span::default();
    let mut interner = Interner::new();
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let handle_ty = MirType::semantic(types.intern(Type::Struct(DefId(900))));
    let base = types.intern(Type::Struct(DefId(901)));
    let view_ty = MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text_ty.semantic_id())],
    )));
    let float_ty = types.primitive(Primitive::Float);
    let flat_list_ty = MirType::semantic(types.array(float_ty));
    let comp_fn = &mir.functions[0];
    let param_tys: Vec<MirType> = comp_fn.params.iter().map(|p| p.ty).collect();
    let grad_ty = comp_fn.return_ty;
    let Type::Tuple(grad_part_ids) = types.get(grad_ty.semantic_id()).clone() else {
        panic!("companion must return a tuple of gradient tensors");
    };
    let mut locals = Vec::new();
    let mut statements = Vec::new();
    let mut call_args = Vec::new();
    let mut tensor_param_count = 0usize;
    for ty in param_tys {
        match types.get(ty.semantic_id()) {
            Type::Primitive(Primitive::None) => {
                call_args.push(MirOperand::Constant(MirConstant::Nil));
                continue;
            }
            Type::Primitive(Primitive::Void) => {
                call_args.push(MirOperand::Constant(MirConstant::Unit));
                continue;
            }
            Type::Tuple(parts) if parts.is_empty() => {
                call_args.push(MirOperand::Constant(MirConstant::Unit));
                continue;
            }
            _ => {}
        }
        let local_id = MirLocalId(u32::try_from(locals.len()).unwrap());
        locals.push(MirLocal {
            id: local_id,
            name: None,
            ty,
            mutable: false,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(local_id),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tensor,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                    ty,
                },
            },
            span,
        });
        call_args.push(MirOperand::Place(MirPlace::local(local_id)));
        tensor_param_count += 1;
    }
    assert_eq!(tensor_param_count, args.len());
    let result_local = MirLocalId(u32::try_from(locals.len()).unwrap());
    locals.push(MirLocal {
        id: result_local,
        name: None,
        ty: grad_ty,
        mutable: false,
        span,
    });
    statements.push(MirStatement {
        kind: MirStatementKind::Call {
            destination: Some(MirPlace::local(result_local)),
            callee: MirCallee::Function(MirFunctionId(0)),
            args: call_args,
        },
        span,
    });
    let handle = MirLocalId(u32::try_from(locals.len()).unwrap());
    locals.push(MirLocal {
        id: handle,
        name: None,
        ty: handle_ty,
        mutable: true,
        span,
    });
    let view = MirLocalId(u32::try_from(locals.len()).unwrap());
    locals.push(MirLocal {
        id: view,
        name: None,
        ty: view_ty,
        mutable: true,
        span,
    });
    let text = MirLocalId(u32::try_from(locals.len()).unwrap());
    locals.push(MirLocal {
        id: text,
        name: None,
        ty: text_ty,
        mutable: true,
        span,
    });
    let runtime = |destination, intrinsic, args, return_ty| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span,
    };
    statements.push(runtime(
        Some(MirPlace::local(handle)),
        MirIntrinsic::ChannelOpen,
        vec![MirOperand::Constant(MirConstant::String(route))],
        handle_ty,
    ));
    statements.push(runtime(
        Some(MirPlace::local(view)),
        MirIntrinsic::Channel(MirSermoOp::SendView),
        vec![MirOperand::Place(MirPlace::local(handle))],
        view_ty,
    ));
    for (tuple_idx, part_ty_id) in grad_part_ids.into_iter().enumerate() {
        let part_ty = MirType::semantic(part_ty_id);
        let grad_local = MirLocalId(u32::try_from(locals.len()).unwrap());
        locals.push(MirLocal {
            id: grad_local,
            name: None,
            ty: part_ty,
            mutable: false,
            span,
        });
        let mut tuple_place = MirPlace::local(result_local);
        tuple_place
            .projections
            .push(MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(i64::try_from(tuple_idx).unwrap()),
            )));
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(grad_local),
                value: MirValue {
                    id: MirValueId(u32::try_from(tuple_idx).unwrap()),
                    kind: MirValueKind::Operand(MirOperand::Place(tuple_place)),
                    ty: part_ty,
                    span,
                },
            },
            span,
        });
        let flat_local = MirLocalId(u32::try_from(locals.len()).unwrap());
        locals.push(MirLocal {
            id: flat_local,
            name: None,
            ty: flat_list_ty,
            mutable: false,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(flat_local)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                    args: vec![MirOperand::Place(MirPlace::local(grad_local))],
                    return_ty: flat_list_ty,
                },
            },
            span,
        });
        statements.push(runtime(
            Some(MirPlace::local(text)),
            MirIntrinsic::FormatString { template },
            vec![MirOperand::Place(MirPlace::local(flat_local))],
            text_ty,
        ));
        statements.push(runtime(
            None,
            MirIntrinsic::Channel(MirSermoOp::Send),
            vec![
                MirOperand::Place(MirPlace::local(view)),
                MirOperand::Place(MirPlace::local(text)),
            ],
            void_ty,
        ));
    }
    let entry_id = MirFunctionId(1);
    mir.functions.push(MirFunction {
        id: entry_id,
        source: None,
        name: None,
        params: Vec::new(),
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    });

    let mut context = MirValidationContext::new(types);
    context.interner = MirInterner::Borrowed(&interner);
    context.sermo_def = Some(DefId(900));
    context.meus_def = Some(DefId(901));
    let validated =
        ValidatedMir::new(mir, context).expect("concat companion MIR validates for execution");
    let symbols: Vec<(&str, *const u8)> = vec![
        (
            abi::SET_DISPLAY_TOKENS.name,
            set_display_tokens as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary as *const u8),
        (abi::CALL_LEAVE.name, call_boundary as *const u8),
        (abi::device::FRAME_ENTER.name, frame_enter as *const u8),
        (abi::device::FRAME_LEAVE.name, frame_leave as *const u8),
        (abi::LIST_NEW.name, list_new as *const u8),
        (abi::LIST_PUSH.name, list_push as *const u8),
        (abi::LIST_GET.name, list_get as *const u8),
        (abi::device::TENSOR_EMPTY.name, tensor_empty as *const u8),
        (abi::device::TENSOR_CONCAT.name, tensor_concat as *const u8),
        (
            abi::device::TENSOR_SLICE_AXIS.name,
            tensor_slice_axis as *const u8,
        ),
        (abi::device::TENSOR_FILL.name, tensor_fill as *const u8),
        (abi::device::TENSOR_METHOD.name, tensor_method as *const u8),
        (abi::device::TENSOR_LIFT.name, tensor_method as *const u8),
        (
            abi::device::TENSOR_FLATTEN.name,
            tensor_flatten as *const u8,
        ),
        (abi::device::TENSOR_PIN.name, tensor_pin as *const u8),
        (abi::device::DEVICE_FLUSH.name, call_boundary as *const u8),
        (abi::device::DEVICE_FINISH.name, call_boundary as *const u8),
        (abi::TEXT_FROM_LIST.name, list_text as *const u8),
        (abi::SERMO_OPEN.name, console_open as *const u8),
        (abi::SERMO_SEND.name, console_send as *const u8),
        (abi::TRAP.name, trap as *const u8),
    ];
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let image =
        radix_mir_clif::emit_jit_function(&validated, &interner, &symbols, Some(&route), entry_id)
            .expect("companion MIR compiles to CLIF JIT");
    let mut host = AxisConcatJitHost::new(args);
    // SAFETY: entry takes `&mut AxisConcatJitHost` as its hidden arena pointer and returns i32.
    let status = unsafe { (image.incipit())((&raw mut host).cast()) };
    assert_eq!(status, 0, "companion CLIF JIT exited non-zero");
    host.printed_gradients
}

fn assert_close(got: &[f64], want: &[f64], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: element count");
    for (i, (got, want)) in got.iter().zip(want).enumerate() {
        assert!((got - want).abs() < 1e-9, "{label}[{i}]: {got} != {want}");
    }
}

#[test]
fn axis_concat_companion_slices_and_lowers_to_executable_mir() {
    let mut types = TypeTable::new();
    let primal = concat_primal(false, &mut types);
    let companion = companion_of(&primal, &types);
    let slices: Vec<(usize, Vec<AirValueId>)> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::SliceAxis { axis, index },
                args,
            } => Some((*axis, *index, args.clone())).map(|(axis, index, args)| {
                assert_eq!(axis, 1);
                (index, args)
            }),
            _ => None,
        })
        .collect();
    // One slice per input, each reading [dy, p0, p1] with the replayed peers as witnesses.
    assert_eq!(slices.len(), 2);
    let upstream = slices[0].1[0];
    assert_eq!(
        slices,
        vec![
            (0, vec![upstream, AirValueId(0), AirValueId(1)]),
            (1, vec![upstream, AirValueId(0), AirValueId(1)]),
        ]
    );
    radix_air::validate_program(&AirProgram {
        functions: vec![companion.clone()],
    })
    .unwrap();
    let mir = to_mir_program(
        &AirProgram {
            functions: vec![companion],
        },
        &AirToMirContext::new(),
    )
    .unwrap();
    let calls: Vec<(radix_mir::MirCollectionOp, Vec<i64>, usize)> = mir.functions[0]
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| match &stmt.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                radix_mir::MirIntrinsic::Collection(op) => Some((
                    *op,
                    call.args
                        .iter()
                        .take_while(|arg| matches!(arg, radix_mir::MirOperand::Constant(_)))
                        .filter_map(|arg| match arg {
                            radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(v)) => {
                                Some(*v)
                            }
                            _ => None,
                        })
                        .collect(),
                    call.args.len(),
                )),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        calls,
        vec![
            (radix_mir::MirCollectionOp::TensorConcat, vec![1], 3),
            (radix_mir::MirCollectionOp::TensorSliceAxis, vec![1, 0], 5),
            (radix_mir::MirCollectionOp::TensorSliceAxis, vec![1, 1], 5),
        ]
    );
    radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types))
        .expect("concat replay and slice companion have valid MIR shapes");
}

#[test]
fn axis_concat_gradients_match_central_differences_and_accumulate_repeats() {
    let mut types = TypeTable::new();
    let primal = concat_primal(false, &mut types);
    let companion = companion_of(&primal, &types);
    let a: Vec<f64> = (0..4).map(|i| f64::from(i) * 0.37 - 0.2).collect();
    let b: Vec<f64> = (0..6).map(|i| f64::from(i) * 0.11 + 0.05).collect();
    // Nonuniform weights: a uniform seed cannot tell the two slices apart.
    let weights: Vec<f64> = (0..10).map(|i| f64::from(i * i + 1) * 0.07).collect();
    let objective = |a: &[f64], b: &[f64]| {
        concat(a, b)
            .iter()
            .zip(&weights)
            .map(|(x, w)| x * w)
            .sum::<f64>()
    };
    // Expected gradients for dy = weights: each slice takes its window.
    let grad_a: Vec<f64> = (0..2)
        .flat_map(|r| weights[5 * r..5 * r + 2].to_vec())
        .collect();
    let grad_b: Vec<f64> = (0..2)
        .flat_map(|r| weights[5 * r + 2..5 * r + 5].to_vec())
        .collect();
    for (input, grad) in [(&a, &grad_a), (&b, &grad_b)] {
        for i in 0..input.len() {
            let mut plus = input.clone();
            let mut minus = input.clone();
            plus[i] += 1e-5;
            minus[i] -= 1e-5;
            let fd = if std::ptr::eq(input, &a) {
                (objective(&plus, &b) - objective(&minus, &b)) / 2e-5
            } else {
                (objective(&a, &plus) - objective(&a, &minus)) / 2e-5
            };
            assert!((grad[i] - fd).abs() < 1e-9, "lane {i}: {} != {fd}", grad[i]);
        }
    }
    assert!(companion.body.bindings.iter().any(|b| matches!(
        b.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::SliceAxis { .. },
            ..
        }
    )));

    // Execute the production companion MIR via CLIF JIT with dy = weights:
    // the VJP output itself must reproduce the FD-matching slices above, not
    // merely a hand-written model of them.
    let gradients = executed_companion_gradients(
        &companion,
        &mut types,
        &[
            companion_tensor(&a, &[2, 2]),
            companion_tensor(&b, &[2, 3]),
            companion_tensor(&weights, &[2, 5]),
        ],
    );
    assert_eq!(gradients.len(), 2, "one gradient slot per primal parameter");
    assert_close(&gradients[0], &grad_a, "grad_a");
    assert_close(&gradients[1], &grad_b, "grad_b");

    // The same input twice: two slice contributions accumulate into one gradient.
    let repeated = concat_primal(true, &mut types);
    let repeated_companion = companion_of(&repeated, &types);
    let slices = repeated_companion
        .body
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::SliceAxis { .. },
                    ..
                }
            )
        })
        .count();
    assert_eq!(slices, 2);
    // A fresh nonuniform cotangent so the two slice windows differ: overwriting
    // one contribution with the other, or dropping either, cannot pass for the
    // accumulated sum (for a uniform seed that sum is exactly 2x one slice).
    let repeated_dy: Vec<f64> = (0..8).map(|i| f64::from(i * i + 7) * 0.13).collect();
    let accumulated: Vec<f64> = (0..2usize)
        .flat_map(|r| {
            let row = &repeated_dy[4 * r..4 * r + 4];
            (0..2usize).map(move |c| row[c] + row[c + 2])
        })
        .collect();
    let repeated_gradients = executed_companion_gradients(
        &repeated_companion,
        &mut types,
        &[
            companion_tensor(&a, &[2, 2]),
            companion_tensor(&b, &[2, 3]),
            companion_tensor(&repeated_dy, &[2, 4]),
        ],
    );
    assert_eq!(repeated_gradients.len(), 2);
    assert_close(&repeated_gradients[0], &accumulated, "accumulated grad_a");
    assert!(
        repeated_gradients[1].iter().all(|g| g.abs() < 1e-12),
        "the unused peer keeps a zero gradient, found {:?}",
        repeated_gradients[1]
    );
}
