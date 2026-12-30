//! Decoded-LIR oracle tests for core CPU tensor lowering (`HandleKind::Tensor` over `rt_v1_tensor`).

use super::*;
use crate::{LowerConfig, lower_program_with_config, sexp, validate};
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
    SYMBOL_TENSOR_ARITHMETIC, SYMBOL_TENSOR_CREATE, SYMBOL_TENSOR_DUPLICATE, SYMBOL_TENSOR_EMPTY,
    SYMBOL_TENSOR_EXTENT, SYMBOL_TENSOR_FILL, SYMBOL_TENSOR_FLAT_FAILURE, SYMBOL_TENSOR_FLATTEN,
    SYMBOL_TENSOR_FORMAT, SYMBOL_TENSOR_FROM_FLAT_CELLS, SYMBOL_TENSOR_GET, SYMBOL_TENSOR_INDEX,
    SYMBOL_TENSOR_LENGTH, SYMBOL_TENSOR_LIFT, SYMBOL_TENSOR_LIMES_BUILTIN, SYMBOL_TENSOR_MAP,
    SYMBOL_TENSOR_MATMUL, SYMBOL_TENSOR_MEAN, SYMBOL_TENSOR_NARROW_CHECKED,
    SYMBOL_TENSOR_NARROW_FAILURE, SYMBOL_TENSOR_RANK, SYMBOL_TENSOR_RESHAPE, SYMBOL_TENSOR_SET,
    SYMBOL_TENSOR_SET_INDEX_UNCHECKED, SYMBOL_TENSOR_SHAPE, SYMBOL_TENSOR_SHAPE_CHECK,
    SYMBOL_TENSOR_SHAPE_SIZE, SYMBOL_TENSOR_SHAPED_COMPARE, SYMBOL_TENSOR_SLICE, SYMBOL_TENSOR_SUM,
    SYMBOL_TENSOR_TRANSPOSE, SYMBOL_TENSOR_WHOLE_EQ, SYMBOL_TRAP, SYMBOL_VALOR_TENSOR,
};
use radix_lexer::Span;
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, Program, TrapKind};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirBuiltinEdgePolicy, MirCollectionOp, MirConstant, MirConversion,
    MirConversionFlavor, MirEdgePolicy, MirFunction, MirFunctionId, MirIntrinsic, MirLiftOp,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirRuntimeCall, MirShapeCheck, MirShapeExpr, MirShapeRelation, MirShapedCompare, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::HashMap;

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn loc(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn blk(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn simple_fn(
    id: u32,
    locals: Vec<MirLocal>,
    return_ty: MirType,
    blocks: Vec<MirBlock>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![],
        locals,
        temps: vec![],
        return_ty,
        error_ty: None,
        blocks,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

fn assign_val(dst: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(dst)),
            value: MirValue {
                id: MirValueId(dst + 100),
                ty,
                kind,
                span: span(),
            },
        },
        span: span(),
    }
}

fn rt_call(
    dst: Option<u32>,
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: dst.map(|d| MirPlace::local(MirLocalId(d))),
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: span(),
    }
}

fn make_array(dst: u32, arr_ty: MirType, vals: &[i64]) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(dst)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: arr_ty,
                fields: MirAggregateFields::Ordered(
                    vals.iter()
                        .map(|&n| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                        })
                        .collect(),
                ),
            },
        },
        span: span(),
    }
}

fn lower_and_roundtrip(functions: Vec<MirFunction>, types: TypeTable) -> Program {
    let program = MirProgram { functions };
    let ctx = MirValidationContext::new(&types);
    let validated = ValidatedMir::new(program, ctx).expect("MIR validation should succeed");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect("lowering should succeed");
    validate(&lir).expect("LIR validation should succeed");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("sexp decode should succeed");
    validate(&decoded).expect("decoded LIR validation should succeed");
    decoded
}

fn run_with_host(program: &Program, host: &mut TensorMockHost) -> Outcome {
    let checked = validate(program).expect("LIR validation should succeed");
    run(&checked, FuncId(0), &[Scalar::Ptr(0x1000)], host).expect("oracle run should succeed")
}

fn checked_tensor_flat_index(shape: &[i64], coords: &[i64]) -> Result<usize, TrapKind> {
    if coords.len() != shape.len() {
        return Err(TrapKind::ProgramLogic);
    }
    let mut flat = 0usize;
    for (&coord, &extent) in coords.iter().zip(shape.iter()) {
        if coord < 0 || coord >= extent {
            return Err(TrapKind::ProgramLogic);
        }
        let dim = usize::try_from(extent).map_err(|_| TrapKind::ProgramLogic)?;
        let c = usize::try_from(coord).map_err(|_| TrapKind::ProgramLogic)?;
        flat = flat
            .checked_mul(dim)
            .and_then(|base| base.checked_add(c))
            .ok_or(TrapKind::ProgramLogic)?;
    }
    Ok(flat)
}

#[derive(Default)]
struct TensorMockHost {
    next_handle: i64,
    next_arr: u64,
    tensors: HashMap<i64, (i64, Vec<i64>, Vec<i64>)>,
    arrays: HashMap<u64, Vec<i64>>,
    calls: Vec<String>,
    created_calls: Vec<(i32, i64, Vec<i64>, i64)>,
    fail_next_from_flat: bool,
    fail_next_narrow: bool,
}

impl TensorMockHost {
    fn new_tensor(&mut self, kind: i64, shape: Vec<i64>, data: Vec<i64>) -> i64 {
        self.next_handle += 1;
        let h = self.next_handle;
        self.tensors.insert(h, (kind, shape, data));
        h
    }

    fn new_arr(&mut self, data: Vec<i64>) -> u64 {
        self.next_arr += 1;
        let id = 0x10000 + self.next_arr * 16;
        self.arrays.insert(id, data);
        id
    }
}

impl RuntimeHost for TensorMockHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let name = import.name.as_str();
        self.calls.push(name.to_owned());
        let i64_at = |i: usize| match args[i] {
            Scalar::I64(v) => v,
            Scalar::I32(v) => i64::from(v),
            Scalar::I8(v) => i64::from(v),
            Scalar::Ptr(p) => i64::from_ne_bytes(p.to_ne_bytes()),
            Scalar::F64(f) => i64::from_ne_bytes(f.to_bits().to_ne_bytes()),
            _ => 0,
        };
        let ptr_at = |i: usize| match args[i] {
            Scalar::Ptr(p) => p,
            _ => 0,
        };
        let i32_at = |i: usize| match args[i] {
            Scalar::I32(v) => v,
            Scalar::I64(v) => v as i32,
            _ => 0,
        };
        match name {
            SYMBOL_ARENA_ALLOC => {
                let size = usize::try_from(i64_at(1)).unwrap_or(8);
                let align = usize::try_from(i64_at(2)).unwrap_or(8).max(1);
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(size, align))))
            }
            SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(self.new_arr(vec![])))),
            SYMBOL_ARRAY_PUSH => {
                let id = ptr_at(1);
                self.arrays.entry(id).or_default().push(i64_at(2));
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARRAY_GET => {
                let idx = usize::try_from(i64_at(2)).unwrap_or(0);
                let v = self
                    .arrays
                    .get(&ptr_at(1))
                    .and_then(|a| a.get(idx))
                    .copied()
                    .unwrap_or(0);
                Ok(Some(Scalar::I64(v)))
            }
            SYMBOL_TENSOR_EMPTY => Ok(Some(Scalar::I64(self.new_tensor(
                DENSE_KIND_I64,
                vec![],
                vec![],
            )))),
            SYMBOL_TENSOR_CREATE => {
                let fill_tag = i32_at(1);
                let fill_bits = i64_at(2);
                let shape = self.arrays.get(&ptr_at(3)).cloned().unwrap_or_default();
                let kind = i64_at(4);
                self.created_calls
                    .push((fill_tag, fill_bits, shape.clone(), kind));
                let count = shape.iter().try_fold(1usize, |acc, &d| {
                    let dim = usize::try_from(d).ok()?;
                    acc.checked_mul(dim)
                });
                let Some(count) = count else {
                    return Err(TrapKind::ConversionFailed);
                };
                Ok(Some(Scalar::I64(self.new_tensor(
                    kind,
                    shape,
                    vec![fill_bits; count],
                ))))
            }
            SYMBOL_TENSOR_FROM_FLAT_CELLS => {
                if self.fail_next_from_flat {
                    self.fail_next_from_flat = false;
                    return Ok(Some(Scalar::I64(0)));
                }
                let flat = self.arrays.get(&ptr_at(1)).cloned().unwrap_or_default();
                let shape = self.arrays.get(&ptr_at(2)).cloned().unwrap_or_default();
                let expected: i64 = shape.iter().product();
                if i64::try_from(flat.len()).unwrap_or(-1) != expected {
                    return Ok(Some(Scalar::I64(0)));
                }
                Ok(Some(Scalar::I64(self.new_tensor(i64_at(3), shape, flat))))
            }
            SYMBOL_TENSOR_LENGTH => Ok(Some(Scalar::I64(
                self.tensors
                    .get(&i64_at(1))
                    .map_or(0, |(_, _, d)| i64::try_from(d.len()).unwrap_or(0)),
            ))),
            SYMBOL_TENSOR_RANK => Ok(Some(Scalar::I64(
                self.tensors
                    .get(&i64_at(1))
                    .map_or(0, |(_, s, _)| i64::try_from(s.len()).unwrap_or(0)),
            ))),
            SYMBOL_TENSOR_SHAPE => {
                let shape = self
                    .tensors
                    .get(&i64_at(1))
                    .map(|(_, s, _)| s.clone())
                    .unwrap_or_default();
                Ok(Some(Scalar::Ptr(self.new_arr(shape))))
            }
            SYMBOL_TENSOR_EXTENT => {
                let axis = usize::try_from(i32_at(2)).unwrap_or(0);
                Ok(Some(Scalar::I64(
                    self.tensors
                        .get(&i64_at(1))
                        .and_then(|(_, s, _)| s.get(axis).copied())
                        .unwrap_or(0),
                )))
            }
            SYMBOL_TENSOR_INDEX => {
                let idx = usize::try_from(i64_at(2)).unwrap_or(0);
                Ok(Some(Scalar::I64(
                    self.tensors
                        .get(&i64_at(1))
                        .and_then(|(_, _, d)| d.get(idx).copied())
                        .unwrap_or(0),
                )))
            }
            SYMBOL_TENSOR_SET_INDEX_UNCHECKED => {
                let idx = usize::try_from(i64_at(2)).unwrap_or(0);
                if let Some((_, _, d)) = self.tensors.get_mut(&i64_at(1))
                    && idx < d.len()
                {
                    d[idx] = i64_at(3);
                }
                Ok(None)
            }
            SYMBOL_TENSOR_GET => {
                let coords = self.arrays.get(&ptr_at(2)).cloned().unwrap_or_default();
                let (_, shape, data) = self
                    .tensors
                    .get(&i64_at(1))
                    .cloned()
                    .ok_or(TrapKind::ProgramLogic)?;
                let flat = checked_tensor_flat_index(&shape, &coords)?;
                Ok(Some(Scalar::I64(data[flat])))
            }
            SYMBOL_TENSOR_SET => {
                let coords = self.arrays.get(&ptr_at(2)).cloned().unwrap_or_default();
                let v = i64_at(4);
                let Some((_, shape, data)) = self.tensors.get_mut(&i64_at(1)) else {
                    return Err(TrapKind::ProgramLogic);
                };
                let flat = checked_tensor_flat_index(shape, &coords)?;
                data[flat] = v;
                Ok(None)
            }
            SYMBOL_TENSOR_LIFT | SYMBOL_TENSOR_ARITHMETIC => {
                assert_eq!(i32_at(2), TAG_TENSOR);
                let op = i64_at(1);
                let (_, shape, ld) = self.tensors.get(&i64_at(3)).cloned().unwrap();
                let rd = if i32_at(4) == TAG_TENSOR {
                    self.tensors.get(&i64_at(5)).unwrap().2.clone()
                } else {
                    vec![i64_at(5); ld.len()]
                };
                let out = ld
                    .iter()
                    .zip(rd.iter())
                    .map(|(a, b)| match op {
                        0 => a + b,
                        2 => a * b,
                        3 => a / b,
                        _ => a - b,
                    })
                    .collect();
                Ok(Some(Scalar::I64(self.new_tensor(i64_at(6), shape, out))))
            }
            SYMBOL_TENSOR_SHAPED_COMPARE => {
                assert_eq!(i32_at(2), TAG_TENSOR);
                Ok(Some(Scalar::I8(1)))
            }
            SYMBOL_TENSOR_SUM => Ok(Some(Scalar::I64(
                self.tensors
                    .get(&i64_at(1))
                    .map_or(0, |(_, _, d)| d.iter().sum()),
            ))),
            SYMBOL_TENSOR_MEAN => Ok(Some(Scalar::F64(
                self.tensors.get(&i64_at(1)).map_or(0.0, |(_, _, d)| {
                    d.iter().sum::<i64>() as f64 / d.len() as f64
                }),
            ))),
            SYMBOL_TENSOR_MATMUL
            | SYMBOL_TENSOR_RESHAPE
            | SYMBOL_TENSOR_TRANSPOSE
            | SYMBOL_TENSOR_SLICE
            | SYMBOL_TENSOR_DUPLICATE
            | SYMBOL_TENSOR_LIMES_BUILTIN => {
                let (kind, shape, data) = self.tensors.get(&i64_at(1)).cloned().unwrap();
                Ok(Some(Scalar::I64(self.new_tensor(kind, shape, data))))
            }
            SYMBOL_TENSOR_FILL => {
                let handle = i64_at(1);
                let bits = i64_at(3);
                let copy = i32_at(4);
                let (kind, shape, len) = {
                    let (k, s, d) = self.tensors.get(&handle).unwrap();
                    (*k, s.clone(), d.len())
                };
                if copy != 0 {
                    Ok(Some(Scalar::I64(self.new_tensor(
                        kind,
                        shape,
                        vec![bits; len],
                    ))))
                } else {
                    if let Some((_, _, d)) = self.tensors.get_mut(&handle) {
                        d.fill(bits);
                    }
                    Ok(Some(Scalar::I64(handle)))
                }
            }
            SYMBOL_TENSOR_WHOLE_EQ => Ok(Some(Scalar::I8(i8::from(
                self.tensors.get(&i64_at(1)) == self.tensors.get(&i64_at(2)),
            )))),
            SYMBOL_TENSOR_FORMAT | SYMBOL_VALOR_TENSOR => {
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(16, 8))))
            }
            SYMBOL_TENSOR_FLATTEN => {
                let data = self
                    .tensors
                    .get(&i64_at(1))
                    .map(|(_, _, d)| d.clone())
                    .unwrap_or_default();
                Ok(Some(Scalar::Ptr(self.new_arr(data))))
            }
            SYMBOL_TENSOR_MAP => {
                assert_eq!(i64_at(2), 102);
                let (_, shape, data) = self.tensors.get(&i64_at(1)).cloned().unwrap();
                Ok(Some(Scalar::I64(self.new_tensor(i64_at(3), shape, data))))
            }
            SYMBOL_TENSOR_NARROW_CHECKED => {
                if self.fail_next_narrow {
                    self.fail_next_narrow = false;
                    return Ok(Some(Scalar::I64(0)));
                }
                let (_, shape, data) = self.tensors.get(&i64_at(1)).cloned().unwrap();
                Ok(Some(Scalar::I64(self.new_tensor(i64_at(2), shape, data))))
            }
            SYMBOL_TENSOR_SHAPE_CHECK => {
                // Verify raw unprefixed descriptor: [relations=1u32, bindings=0u32, op=2u8 (TensorAxis), ...]
                let desc = mem
                    .read(ptr_at(1), usize::try_from(i64_at(2)).unwrap())
                    .unwrap();
                assert_eq!(&desc[0..4], &1u32.to_le_bytes());
                assert_eq!(&desc[4..8], &0u32.to_le_bytes());
                assert_eq!(desc[8], 2);
                let arr = self.arrays.get(&ptr_at(3)).cloned().unwrap_or_default();
                assert_eq!(arr.len(), 1);
                let pres_ptr = u64::from_ne_bytes(arr[0].to_ne_bytes());
                let tag = i32::from_le_bytes(mem.read(pres_ptr, 4).unwrap().try_into().unwrap());
                assert_eq!(tag, TAG_TENSOR);
                Ok(Some(Scalar::I64(0)))
            }
            SYMBOL_TENSOR_SHAPE_SIZE => Ok(Some(Scalar::I64(4))),
            SYMBOL_TENSOR_FLAT_FAILURE | SYMBOL_TENSOR_NARROW_FAILURE => {
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(16, 8))))
            }
            SYMBOL_TRAP => Err(TrapKind::ConversionFailed),
            other => panic!("unexpected runtime import: {other}"),
        }
    }
}

#[test]
fn kind_tag_and_op_code_tables_match_clif_contract() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let bool_ty = types.primitive(Primitive::Bool);
    let text_ty = types.primitive(Primitive::String);
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    assert_eq!(dense_kind_code(&types, f32_ty), Some(0));
    assert_eq!(dense_kind_code(&types, f64_ty), Some(1));
    assert_eq!(dense_kind_code(&types, i64_ty), Some(3));
    assert_eq!(dense_kind_code(&types, u64_ty), Some(6));
    assert_eq!(dense_kind_code(&types, bool_ty), Some(7));
    assert_eq!(tensor_kind_code(&types, text_ty), Some(9));
    assert_eq!(tensor_elem_tag(&types, i64_ty), TAG_INT);
    assert_eq!(tensor_elem_tag(&types, f64_ty), TAG_FLOAT);
    assert_eq!(tensor_elem_tag(&types, f32_ty), TAG_FLOAT32);
    assert_eq!(tensor_elem_tag(&types, bool_ty), TAG_BOOL);
    assert_eq!(tensor_elem_tag(&types, text_ty), TAG_TEXT);
    assert_eq!(tensor_elem_tag(&types, u64_ty), TAG_U64);
    assert_eq!(TAG_TENSOR, 19);
    assert_eq!(
        crate::tensor_ops::tensor_lift_op_code(MirLiftOp::Add),
        Some(0)
    );
    assert_eq!(
        crate::tensor_ops::tensor_lift_op_code(MirLiftOp::Mul),
        Some(2)
    );
    assert_eq!(
        crate::tensor_ops::tensor_lift_op_code(MirLiftOp::Div),
        Some(3)
    );
    assert_eq!(
        crate::tensor_ops::tensor_lift_op_code(MirLiftOp::Eq),
        Some(11)
    );
    assert_eq!(
        crate::tensor_ops::tensor_row_op_code(MirCollectionOp::TensorSoftmax, 1),
        Some(0)
    );
    assert_eq!(
        crate::tensor_ops::tensor_row_op_code(MirCollectionOp::TensorSumAxis, 2),
        Some(9)
    );
}

#[test]
fn construct_metadata_and_1d_2d_indexing_roundtrip_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let t_ty = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape_2x2)));
    let i_ty = MirType::semantic(i64_ty);
    let arr_ty = MirType::semantic(types.intern(Type::Array(i64_ty)));

    let f = simple_fn(
        0,
        vec![
            local(0, t_ty),
            local(1, i_ty),
            local(2, i_ty),
            local(3, i_ty),
            local(4, arr_ty),
            local(5, i_ty),
            local(6, arr_ty),
            local(7, i_ty),
            local(8, i_ty),
        ],
        i_ty,
        vec![blk(
            0,
            vec![
                make_array(4, arr_ty, &[10, 20, 30, 40]),
                make_array(6, arr_ty, &[2, 2]),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: t_ty,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                rt_call(
                    Some(0),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    vec![loc(0), loc(4), loc(6)],
                    t_ty,
                ),
                rt_call(
                    Some(1),
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![loc(0)],
                    i_ty,
                ),
                rt_call(
                    Some(2),
                    MirIntrinsic::Collection(MirCollectionOp::TensorRank),
                    vec![loc(0)],
                    i_ty,
                ),
                assign_val(
                    3,
                    i_ty,
                    MirValueKind::TensorExtent {
                        tensor: loc(0),
                        axis: 1,
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Index(MirOperand::Constant(
                                MirConstant::Int(1),
                            ))],
                        },
                        value: MirValue {
                            id: MirValueId(201),
                            ty: i_ty,
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(25))),
                            span: span(),
                        },
                    },
                    span: span(),
                },
                make_array(4, arr_ty, &[1, 0]),
                rt_call(
                    Some(5),
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![loc(0), loc(4)],
                    i_ty,
                ),
                assign_val(
                    7,
                    i_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: loc(1),
                        rhs: loc(2),
                    },
                ),
                assign_val(
                    8,
                    i_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: loc(7),
                        rhs: loc(3),
                    },
                ),
                assign_val(
                    5,
                    i_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: loc(8),
                        rhs: loc(5),
                    },
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(5))),
                span: span(),
            },
        )],
    );
    let lir = lower_and_roundtrip(vec![f], types);
    let mut host = TensorMockHost::default();
    let outcome = run_with_host(&lir, &mut host);
    // len(4) + rank(2) + extent1(2) + t[1,0](30) = 38
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(38)]));
    for sym in [
        SYMBOL_TENSOR_FROM_FLAT_CELLS,
        SYMBOL_TENSOR_LENGTH,
        SYMBOL_TENSOR_RANK,
        SYMBOL_TENSOR_EXTENT,
        SYMBOL_TENSOR_SET_INDEX_UNCHECKED,
        SYMBOL_TENSOR_GET,
    ] {
        assert!(host.calls.iter().any(|c| c == sym), "missing {sym}");
    }
}

#[test]
fn arithmetic_lift_compare_reductions_views_eq_dup_format_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let f64_ty = types.primitive(Primitive::Float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let t_ty = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape)));
    let list_ty = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let i_ty = MirType::semantic(i64_ty);
    let b_ty = MirType::semantic(bool_ty);
    let f_ty = MirType::semantic(f64_ty);
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));

    let f = simple_fn(
        0,
        vec![
            local(0, t_ty),
            local(1, t_ty),
            local(2, t_ty),
            local(3, t_ty),
            local(4, b_ty),
            local(5, i_ty),
            local(6, f_ty),
            local(7, t_ty),
            local(8, b_ty),
            local(9, text_ty),
            local(10, val_ty),
            local(11, list_ty),
        ],
        i_ty,
        vec![blk(
            0,
            vec![
                make_array(11, list_ty, &[2, 4]),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: t_ty,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                rt_call(
                    Some(0),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    vec![loc(0), loc(11), loc(11)],
                    t_ty,
                ),
                make_array(11, list_ty, &[3, 5]),
                rt_call(
                    Some(1),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    vec![loc(0), loc(11), loc(11)],
                    t_ty,
                ),
                rt_call(
                    Some(2),
                    MirIntrinsic::TensorLift(MirLiftOp::Add),
                    vec![loc(0), loc(1)],
                    t_ty,
                ),
                rt_call(
                    Some(3),
                    MirIntrinsic::TensorLift(MirLiftOp::Mul),
                    vec![loc(2), loc(1)],
                    t_ty,
                ),
                rt_call(
                    Some(4),
                    MirIntrinsic::ShapedCompare(MirShapedCompare {
                        family: ShapedFamily::Tensor,
                        op: ShapedCompareOp::Above,
                        broadcast: ShapedCompareBroadcast::Shapes,
                        element: i_ty,
                        shape,
                    }),
                    vec![loc(3), loc(0)],
                    b_ty,
                ),
                rt_call(
                    Some(5),
                    MirIntrinsic::Collection(MirCollectionOp::Sum),
                    vec![loc(3)],
                    i_ty,
                ),
                rt_call(
                    Some(6),
                    MirIntrinsic::Collection(MirCollectionOp::TensorMean),
                    vec![loc(3)],
                    f_ty,
                ),
                rt_call(
                    Some(7),
                    MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                    vec![loc(0), loc(1)],
                    t_ty,
                ),
                rt_call(
                    Some(7),
                    MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                    vec![loc(7)],
                    t_ty,
                ),
                rt_call(
                    Some(7),
                    MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
                    vec![
                        loc(7),
                        MirOperand::Constant(MirConstant::Int(0)),
                        MirOperand::Constant(MirConstant::Int(2)),
                    ],
                    t_ty,
                ),
                rt_call(
                    Some(7),
                    MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(
                        MirBuiltinEdgePolicy::Clamp,
                    )),
                    vec![loc(7)],
                    t_ty,
                ),
                rt_call(Some(7), MirIntrinsic::Duplicate, vec![loc(0)], t_ty),
                rt_call(
                    Some(8),
                    MirIntrinsic::TensorLift(MirLiftOp::WholeEq),
                    vec![loc(7), loc(0)],
                    b_ty,
                ),
                rt_call(
                    Some(9),
                    MirIntrinsic::Convert(MirConversion {
                        source_ty: t_ty,
                        target_ty: text_ty,
                        params: vec![],
                        flavor: MirConversionFlavor::Cast,
                        recovery: None,
                        recovery_block: None,
                        store: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(0)],
                    text_ty,
                ),
                rt_call(
                    Some(10),
                    MirIntrinsic::Convert(MirConversion {
                        source_ty: t_ty,
                        target_ty: val_ty,
                        params: vec![],
                        flavor: MirConversionFlavor::Cast,
                        recovery: None,
                        recovery_block: None,
                        store: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(0)],
                    val_ty,
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(5))),
                span: span(),
            },
        )],
    );
    let lir = lower_and_roundtrip(vec![f], types);
    let mut host = TensorMockHost::default();
    let outcome = run_with_host(&lir, &mut host);
    // ([2,4]+[3,5])*[3,5] = [5,9]*[3,5] = [15,45], sum = 60
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(60)]));
    for sym in [
        SYMBOL_TENSOR_LIFT,
        SYMBOL_TENSOR_SHAPED_COMPARE,
        SYMBOL_TENSOR_SUM,
        SYMBOL_TENSOR_MEAN,
        SYMBOL_TENSOR_MATMUL,
        SYMBOL_TENSOR_TRANSPOSE,
        SYMBOL_TENSOR_SLICE,
        SYMBOL_TENSOR_LIMES_BUILTIN,
        SYMBOL_TENSOR_DUPLICATE,
        SYMBOL_TENSOR_WHOLE_EQ,
        SYMBOL_TENSOR_FORMAT,
        SYMBOL_VALOR_TENSOR,
    ] {
        assert!(host.calls.iter().any(|c| c == sym), "missing {sym}");
    }
}

#[test]
fn conversions_recovery_and_shape_checks_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let ti_ty = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape)));
    let tf_ty = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape)));
    let list_ty = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let i_ty = MirType::semantic(i64_ty);

    let f = simple_fn(
        0,
        vec![
            local(0, list_ty),
            local(1, ti_ty),
            local(2, ti_ty),
            local(3, tf_ty),
            local(4, list_ty),
            local(5, i_ty),
        ],
        i_ty,
        vec![blk(
            0,
            vec![
                make_array(0, list_ty, &[7, 9]),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: ti_ty,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                rt_call(
                    Some(2),
                    MirIntrinsic::Convert(MirConversion {
                        source_ty: list_ty,
                        target_ty: ti_ty,
                        params: vec![],
                        flavor: MirConversionFlavor::Runtime,
                        recovery: Some(loc(1)),
                        recovery_block: None,
                        store: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(0)],
                    ti_ty,
                ),
                rt_call(
                    None,
                    MirIntrinsic::TensorShapeCheck(MirShapeCheck {
                        relations: vec![MirShapeRelation {
                            left: MirShapeExpr::TensorAxis {
                                argument: 0,
                                axis: 0,
                            },
                            right: MirShapeExpr::Literal(2),
                        }],
                        size_bindings: vec![],
                    }),
                    vec![loc(2)],
                    MirType::semantic(types.primitive(Primitive::Void)),
                ),
                rt_call(
                    Some(5),
                    MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis {
                        argument: 0,
                        axis: 0,
                    }),
                    vec![loc(2)],
                    i_ty,
                ),
                rt_call(
                    Some(3),
                    MirIntrinsic::Convert(MirConversion {
                        source_ty: ti_ty,
                        target_ty: tf_ty,
                        params: vec![],
                        flavor: MirConversionFlavor::Runtime,
                        recovery: None,
                        recovery_block: None,
                        store: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(2)],
                    tf_ty,
                ),
                rt_call(
                    Some(2),
                    MirIntrinsic::Convert(MirConversion {
                        source_ty: tf_ty,
                        target_ty: ti_ty,
                        params: vec![],
                        flavor: MirConversionFlavor::Runtime,
                        recovery: None,
                        recovery_block: None,
                        store: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(3)],
                    ti_ty,
                ),
                rt_call(
                    Some(4),
                    MirIntrinsic::Convert(MirConversion {
                        source_ty: tf_ty,
                        target_ty: list_ty,
                        params: vec![],
                        flavor: MirConversionFlavor::Cast,
                        recovery: None,
                        recovery_block: None,
                        store: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(3)],
                    list_ty,
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(5))),
                span: span(),
            },
        )],
    );
    let lir = lower_and_roundtrip(vec![f], types);
    let mut host = TensorMockHost::default();
    host.fail_next_from_flat = true;
    assert_eq!(
        run_with_host(&lir, &mut host),
        Outcome::Returned(vec![Scalar::I64(4)])
    );
    for sym in [
        SYMBOL_TENSOR_EMPTY,
        SYMBOL_TENSOR_SHAPE_CHECK,
        SYMBOL_TENSOR_SHAPE_SIZE,
        SYMBOL_TENSOR_MAP,
        SYMBOL_TENSOR_NARROW_CHECKED,
        SYMBOL_TENSOR_FLATTEN,
    ] {
        assert!(host.calls.iter().any(|c| c == sym), "missing {sym}");
    }

    let mut host2 = TensorMockHost::default();
    host2.fail_next_narrow = true;
    assert!(matches!(
        run_with_host(&lir, &mut host2),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert!(
        host2
            .calls
            .iter()
            .any(|c| c == SYMBOL_TENSOR_NARROW_FAILURE)
    );
}

#[test]
fn f32_flat_and_flatten_convert_between_f32_and_f64_bits() {
    let mut types = TypeTable::new();
    let f32_id = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let tf32 = MirType::semantic(types.intern(Type::Tensor(f32_id, shape)));
    let lf32 = MirType::semantic(types.intern(Type::Array(f32_id)));
    let i_ty = MirType::semantic(types.primitive(Primitive::Int));
    let f = simple_fn(
        0,
        vec![
            local(0, lf32),
            local(1, tf32),
            local(2, lf32),
            local(3, i_ty),
        ],
        i_ty,
        vec![blk(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: lf32,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tf32,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                rt_call(
                    Some(1),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    vec![loc(1), loc(0), loc(0)],
                    tf32,
                ),
                rt_call(
                    Some(2),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                    vec![loc(1)],
                    lf32,
                ),
                assign_val(
                    3,
                    i_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(3))),
                span: span(),
            },
        )],
    );
    let lir = lower_and_roundtrip(vec![f], types);
    let encoded = sexp::encode(&lir).to_string_pretty();
    assert!(
        encoded.contains("fpromote"),
        "expected FloatPromote before tensor_from_flat_cells"
    );
    assert!(
        encoded.contains("fdemote"),
        "expected FloatDemote after tensor_flatten"
    );
    assert!(encoded.contains(SYMBOL_ARRAY_LENGTH));
    assert!(encoded.contains(SYMBOL_TENSOR_FROM_FLAT_CELLS));
    assert!(encoded.contains(SYMBOL_TENSOR_FLATTEN));
}

#[test]
fn index_write_emits_bounds_check_before_unchecked_store() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let ti = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape)));
    let i_ty = MirType::semantic(i64_ty);
    let f = simple_fn(
        0,
        vec![local(0, ti), local(1, i_ty)],
        i_ty,
        vec![blk(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: ti,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Index(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))],
                        },
                        value: MirValue {
                            id: MirValueId(300),
                            ty: i_ty,
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(42))),
                            span: span(),
                        },
                    },
                    span: span(),
                },
                assign_val(
                    1,
                    i_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(1))),
                span: span(),
            },
        )],
    );
    let lir = lower_and_roundtrip(vec![f], types);
    let has_uge = lir.functions[0].blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst.op,
                radix_lir::Op::Cmp {
                    op: radix_lir::CmpOp::UGe,
                    ..
                }
            )
        })
    });
    assert!(
        has_uge,
        "expected CmpOp::UGe bounds check before tensor_set_index_unchecked"
    );
    assert!(lir.imports.iter().any(|i| i.name == SYMBOL_TENSOR_LENGTH));
    assert!(lir.imports.iter().any(|i| i.name == SYMBOL_TENSOR_SET));
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == SYMBOL_TENSOR_SET_INDEX_UNCHECKED)
    );
}

#[test]
fn tensor_float_conversions_emit_tensor_map_102() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let f32_id = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let ti = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape)));
    let tf32 = MirType::semantic(types.intern(Type::Tensor(f32_id, shape)));
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape)));
    let i_ty = MirType::semantic(i64_ty);
    let conv_to_f64 = |dst: u32, src: u32, src_ty: MirType| {
        rt_call(
            Some(dst),
            MirIntrinsic::Convert(MirConversion {
                source_ty: src_ty,
                target_ty: tf64,
                params: vec![],
                flavor: MirConversionFlavor::Cast,
                recovery: None,
                recovery_block: None,
                store: None,
                struct_defaults: vec![],
            }),
            vec![loc(src)],
            tf64,
        )
    };
    let f = simple_fn(
        0,
        vec![local(0, ti), local(1, tf32), local(2, tf64), local(3, i_ty)],
        i_ty,
        vec![blk(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: ti,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tf32,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                conv_to_f64(2, 0, ti),
                conv_to_f64(2, 1, tf32),
                assign_val(
                    3,
                    i_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(3))),
                span: span(),
            },
        )],
    );
    let lir = lower_and_roundtrip(vec![f], types);
    assert!(lir.imports.iter().any(|i| i.name == SYMBOL_TENSOR_MAP));
    assert!(
        !lir.imports
            .iter()
            .any(|i| i.name == SYMBOL_TENSOR_NARROW_CHECKED)
    );
    let map_102_count = lir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, radix_lir::Op::Const(radix_lir::Constant::I64(102))))
        .count();
    assert_eq!(map_102_count, 2);
}

#[test]
fn tensor_helper_function_receives_threaded_arena_param() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let ti = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape)));
    let helper = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: ti,
            mode: radix_mir::MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, ti)],
        temps: vec![],
        return_ty: ti,
        error_ty: None,
        blocks: vec![blk(
            0,
            vec![rt_call(Some(0), MirIntrinsic::Duplicate, vec![loc(0)], ti)],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(0))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir = lower_and_roundtrip(vec![helper], types);
    assert_eq!(
        lir.functions[0].sig.params,
        vec![radix_lir::Ty::Ptr, radix_lir::Ty::Ptr],
        "expected (arena: Ptr, t: Ptr)"
    );
    assert_eq!(lir.functions[0].sig.rets, vec![radix_lir::Ty::Ptr]);
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == SYMBOL_TENSOR_DUPLICATE)
    );
}

#[test]
fn tensor_fill_distinguishes_dropped_temp_mutation_from_bound_copy() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![four]));
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape)));
    let list_f64 = MirType::semantic(types.intern(Type::Array(f64_ty)));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64_ty)));

    let temp_bound = radix_mir::MirTempId(0);
    let temp_dropped = radix_mir::MirTempId(1);
    let fill_call = |dst: Option<MirPlace>, recv: u32, val: f64| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: dst,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                args: vec![loc(recv), MirOperand::Constant(MirConstant::Float(val))],
                return_ty: tf64,
            },
        },
        span: span(),
    };
    let f = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, list_f64),
            local(1, list_i64),
            local(2, tf64),
            local(3, tf64),
        ],
        temps: vec![
            radix_mir::MirTemp {
                id: temp_bound,
                ty: tf64,
                span: span(),
            },
            radix_mir::MirTemp {
                id: temp_dropped,
                ty: tf64,
                span: span(),
            },
        ],
        return_ty: tf64,
        error_ty: None,
        blocks: vec![blk(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list_f64,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Float(1.0),
                                )),
                                MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Float(2.0),
                                )),
                                MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Float(3.0),
                                )),
                                MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Float(4.0),
                                )),
                            ]),
                        },
                    },
                    span: span(),
                },
                make_array(1, list_i64, &[4]),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(2)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tf64,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                rt_call(
                    Some(2),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    vec![loc(2), loc(0), loc(1)],
                    tf64,
                ),
                // Bound fill: temp_bound is read into local 3 -> copy must be 1.
                fill_call(Some(MirPlace::temp(temp_bound)), 2, -2.5),
                assign_val(
                    3,
                    tf64,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::temp(temp_bound))),
                ),
                // Statement fill: temp_dropped is never read -> copy must be 0.
                fill_call(Some(MirPlace::temp(temp_dropped)), 2, 3.5),
                // Explicit destinationless fill -> copy must be 0.
                fill_call(None, 2, 7.0),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(3))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let lir = lower_and_roundtrip(vec![f], types);
    let fill_imp = lir
        .imports
        .iter()
        .position(|i| i.name == SYMBOL_TENSOR_FILL)
        .expect("expected tensor_fill import");
    let fill_imp_id = radix_lir::ImportId(u32::try_from(fill_imp).unwrap());

    let mut const_i32 = HashMap::new();
    let mut copy_flags = Vec::new();
    for inst in lir.functions[0].blocks.iter().flat_map(|b| &b.insts) {
        if let radix_lir::Op::Const(radix_lir::Constant::I32(v)) = inst.op
            && let [(val, _)] = inst.results.as_slice()
        {
            const_i32.insert(*val, v);
        }
        if let radix_lir::Op::CallImport { import, args } = &inst.op
            && *import == fill_imp_id
        {
            let copy_val = args[4];
            copy_flags.push(const_i32[&copy_val]);
        }
    }
    assert_eq!(
        copy_flags,
        vec![1, 0, 0],
        "expected bound temp -> copy=1, dropped temp -> copy=0, destinationless -> copy=0"
    );

    let mut host = TensorMockHost::default();
    let _out = run_with_host(&lir, &mut host);
    // Tensors created: h=1 (empty construct), h=2 (source from flat), h=3 (bound filled copy).
    // After statement fills of 3.5 then 7.0, source (h=2) must be 7.0 and filled (h=3) stays -2.5.
    let neg_2_5 = (-2.5_f64).to_bits() as i64;
    let pos_7_0 = (7.0_f64).to_bits() as i64;
    assert_eq!(host.tensors[&2].2, vec![pos_7_0; 4]);
    assert_eq!(host.tensors[&3].2, vec![neg_2_5; 4]);
}

#[test]
fn tensor_fill_mut_param_with_dropped_temp_emits_in_place_copy_zero() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let tf32 = MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let temp_dropped = radix_mir::MirTempId(0);

    let clear_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tf32,
            mode: radix_mir::MirParamMode::MutRef,
            span: span(),
        }],
        locals: vec![local(0, tf32)],
        temps: vec![radix_mir::MirTemp {
            id: temp_dropped,
            ty: tf32,
            span: span(),
        }],
        return_ty: void_ty,
        error_ty: None,
        blocks: vec![blk(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(temp_dropped)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                        args: vec![loc(0), MirOperand::Constant(MirConstant::Float(0.0))],
                        return_ty: tf32,
                    },
                },
                span: span(),
            }],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let lir = lower_and_roundtrip(vec![clear_fn], types);
    let fill_imp = lir
        .imports
        .iter()
        .position(|i| i.name == SYMBOL_TENSOR_FILL)
        .expect("expected tensor_fill import");
    let fill_imp_id = radix_lir::ImportId(u32::try_from(fill_imp).unwrap());

    let mut const_i32 = HashMap::new();
    let mut copy_flags = Vec::new();
    for inst in &lir.functions[0].blocks[0].insts {
        if let radix_lir::Op::Const(radix_lir::Constant::I32(v)) = inst.op
            && let [(val, _)] = inst.results.as_slice()
        {
            const_i32.insert(*val, v);
        }
        if let radix_lir::Op::CallImport { import, args } = &inst.op
            && *import == fill_imp_id
        {
            copy_flags.push(const_i32[&args[4]]);
        }
    }
    assert_eq!(copy_flags, vec![0]);
}

#[test]
fn tensor_create_fixed_shape_bounded_array_lowers_and_runs_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape_2x2)));
    let bounded_shape_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_ty,
        capacity: two,
    }));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let i_ty = MirType::semantic(i64_ty);
    let f_ty = MirType::semantic(f64_ty);
    let b_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let v_ty = MirType::semantic(types.primitive(Primitive::Void));

    let f = simple_fn(
        0,
        vec![
            local(0, tf64),
            local(1, bounded_shape_ty),
            local(2, list_i64),
            local(3, i_ty),
            local(4, i_ty),
            local(5, i_ty),
            local(6, i_ty),
            local(7, f_ty),
            local(8, i_ty),
            local(9, i_ty),
            local(10, b_ty),
        ],
        i_ty,
        vec![blk(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tf64,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                make_array(1, bounded_shape_ty, &[2, 2]),
                rt_call(
                    Some(0),
                    MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                    vec![
                        loc(0),
                        MirOperand::Constant(MirConstant::Float(0.0)),
                        loc(1),
                    ],
                    tf64,
                ),
                rt_call(
                    Some(3),
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![loc(0)],
                    i_ty,
                ),
                rt_call(
                    Some(4),
                    MirIntrinsic::Collection(MirCollectionOp::TensorRank),
                    vec![loc(0)],
                    i_ty,
                ),
                assign_val(
                    5,
                    i_ty,
                    MirValueKind::TensorExtent {
                        tensor: loc(0),
                        axis: 0,
                    },
                ),
                assign_val(
                    6,
                    i_ty,
                    MirValueKind::TensorExtent {
                        tensor: loc(0),
                        axis: 1,
                    },
                ),
                make_array(2, list_i64, &[1, 0]),
                rt_call(
                    Some(7),
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![loc(0), loc(2)],
                    f_ty,
                ),
                assign_val(
                    10,
                    b_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Eq,
                        lhs: loc(7),
                        rhs: MirOperand::Constant(MirConstant::Float(0.0)),
                    },
                ),
                rt_call(None, MirIntrinsic::Assert, vec![loc(10)], v_ty),
                assign_val(
                    8,
                    i_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: loc(3),
                        rhs: loc(4),
                    },
                ),
                assign_val(
                    9,
                    i_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: loc(5),
                        rhs: loc(6),
                    },
                ),
                assign_val(
                    8,
                    i_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: loc(8),
                        rhs: loc(9),
                    },
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(8))),
                span: span(),
            },
        )],
    );

    let lir = lower_and_roundtrip(vec![f], types);
    assert!(lir.imports.iter().any(|i| i.name == SYMBOL_TENSOR_CREATE));
    let mut host = TensorMockHost::default();
    // length(4) + rank(2) + extent0(2) + extent1(2) = 10
    assert_eq!(
        run_with_host(&lir, &mut host),
        Outcome::Returned(vec![Scalar::I64(10)])
    );
    assert_eq!(
        host.created_calls,
        vec![(
            TAG_FLOAT,
            0.0_f64.to_bits() as i64,
            vec![2, 2],
            DENSE_KIND_F64
        )]
    );
    assert!(
        host.calls.iter().any(|c| c == SYMBOL_TENSOR_GET),
        "missing {SYMBOL_TENSOR_GET}"
    );
    let created = host
        .tensors
        .values()
        .find(|(_, s, _)| s == &[2, 2])
        .unwrap();
    assert_eq!(created.0, DENSE_KIND_F64);
    assert_eq!(created.2, vec![0.0_f64.to_bits() as i64; 4]);
}

#[test]
fn tensor_create_dynamic_shape_runtime_array_preserves_extent_checks_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let f64_ty = types.primitive(Primitive::Float);
    let dyn_shape = types.intern_index(IndexExpr::Unspecified);
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, dyn_shape)));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let i_ty = MirType::semantic(i64_ty);

    let build_fn = |dims: [i64; 2]| {
        simple_fn(
            0,
            vec![local(0, tf64), local(1, list_i64), local(2, i_ty)],
            i_ty,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Tensor,
                                ty: tf64,
                                fields: MirAggregateFields::Ordered(vec![]),
                            },
                        },
                        span: span(),
                    },
                    make_array(1, list_i64, &dims),
                    rt_call(
                        Some(0),
                        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                        vec![
                            loc(0),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                            loc(1),
                        ],
                        tf64,
                    ),
                    rt_call(
                        Some(2),
                        MirIntrinsic::Collection(MirCollectionOp::Length),
                        vec![loc(0)],
                        i_ty,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(loc(2))),
                    span: span(),
                },
            )],
        )
    };

    let lir_ok = lower_and_roundtrip(vec![build_fn([2, 3])], types.clone());
    let mut host = TensorMockHost::default();
    assert_eq!(
        run_with_host(&lir_ok, &mut host),
        Outcome::Returned(vec![Scalar::I64(6)])
    );
    assert_eq!(
        host.created_calls,
        vec![(
            TAG_FLOAT,
            0.0_f64.to_bits() as i64,
            vec![2, 3],
            DENSE_KIND_F64
        )]
    );

    let lir_neg = lower_and_roundtrip(vec![build_fn([-1, 3])], types);
    let mut host_neg = TensorMockHost::default();
    assert!(matches!(
        run_with_host(&lir_neg, &mut host_neg),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
}

fn make_coord_array(dst: u32, arr_ty: MirType, coords: Vec<MirOperand>) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(dst)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: arr_ty,
                fields: MirAggregateFields::Ordered(
                    coords.into_iter().map(MirAggregateItem::Operand).collect(),
                ),
            },
        },
        span: span(),
    }
}

fn make_float_tensor_2x2(
    grid: u32,
    tf64: MirType,
    flat_tmp: u32,
    shape_tmp: u32,
    list_f64: MirType,
    list_i64: MirType,
) -> Vec<MirStatement> {
    vec![
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(flat_tmp)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_f64,
                    fields: MirAggregateFields::Ordered(
                        [0.0, 0.0, 0.0, 0.0]
                            .into_iter()
                            .map(|f| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                    f,
                                )))
                            })
                            .collect(),
                    ),
                },
            },
            span: span(),
        },
        make_array(shape_tmp, list_i64, &[2, 2]),
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(grid)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tensor,
                    ty: tf64,
                    fields: MirAggregateFields::Ordered(vec![]),
                },
            },
            span: span(),
        },
        rt_call(
            Some(grid),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![loc(grid), loc(flat_tmp), loc(shape_tmp)],
            tf64,
        ),
    ]
}

#[test]
fn tensor_inline_bounded_array_coords_read_and_write_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let f64_ty = types.primitive(Primitive::Float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape_2x2)));
    let list_f64 = MirType::semantic(types.intern(Type::Array(f64_ty)));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let bounded_i64 = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_ty,
        capacity: two,
    }));
    let bounded_i32 = MirType::semantic(types.intern(Type::BoundedArray {
        element: i32_ty,
        capacity: two,
    }));
    let i_ty = MirType::semantic(i64_ty);
    let f_ty = MirType::semantic(f64_ty);
    let b_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let v_ty = MirType::semantic(types.primitive(Primitive::Void));

    let assert_cell_eq = |cell_tmp: u32, cond_tmp: u32, expected: f64| -> Vec<MirStatement> {
        vec![
            assign_val(
                cond_tmp,
                b_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: loc(cell_tmp),
                    rhs: MirOperand::Constant(MirConstant::Float(expected)),
                },
            ),
            rt_call(None, MirIntrinsic::Assert, vec![loc(cond_tmp)], v_ty),
        ]
    };

    let mut stmts = make_float_tensor_2x2(0, tf64, 1, 2, list_f64, list_i64);
    // Named list<signed> write `grid[ix] = 2.0`, inline BoundedArray read `grid[[0, 1]] == 2.0`.
    stmts.push(make_array(3, list_i64, &[0, 1]));
    stmts.push(rt_call(
        None,
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![
            loc(0),
            loc(3),
            MirOperand::Constant(MirConstant::Float(2.0)),
        ],
        v_ty,
    ));
    stmts.push(make_array(4, bounded_i64, &[0, 1]));
    stmts.push(rt_call(
        Some(5),
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![loc(0), loc(4)],
        f_ty,
    ));
    stmts.extend(assert_cell_eq(5, 6, 2.0));

    // Inline BoundedArray write `grid[[1, 0]] = 5.0`, named list<signed> read `grid[ix2] == 5.0`.
    stmts.push(make_array(4, bounded_i64, &[1, 0]));
    stmts.push(rt_call(
        None,
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![
            loc(0),
            loc(4),
            MirOperand::Constant(MirConstant::Float(5.0)),
        ],
        v_ty,
    ));
    stmts.push(make_array(3, list_i64, &[1, 0]));
    stmts.push(rt_call(
        Some(5),
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![loc(0), loc(3)],
        f_ty,
    ));
    stmts.extend(assert_cell_eq(5, 6, 5.0));

    // Dynamic variable coordinate updates `grid[[row, 0]] = 3.0` then `row = 1; grid[[row, 1]] = 7.0`.
    stmts.push(assign_val(
        7,
        i_ty,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
    ));
    stmts.push(make_coord_array(
        4,
        bounded_i64,
        vec![loc(7), MirOperand::Constant(MirConstant::Int(0))],
    ));
    stmts.push(rt_call(
        None,
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![
            loc(0),
            loc(4),
            MirOperand::Constant(MirConstant::Float(3.0)),
        ],
        v_ty,
    ));
    stmts.push(assign_val(
        7,
        i_ty,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
    ));
    stmts.push(make_coord_array(
        4,
        bounded_i64,
        vec![loc(7), MirOperand::Constant(MirConstant::Int(1))],
    ));
    stmts.push(rt_call(
        None,
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![
            loc(0),
            loc(4),
            MirOperand::Constant(MirConstant::Float(7.0)),
        ],
        v_ty,
    ));
    // Verify narrow signed i32 BoundedArray coordinates widen cleanly on read and write.
    stmts.push(make_array(8, bounded_i32, &[0, 0]));
    stmts.push(rt_call(
        Some(5),
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![loc(0), loc(8)],
        f_ty,
    ));
    stmts.extend(assert_cell_eq(5, 6, 3.0));
    stmts.push(make_array(8, bounded_i32, &[1, 1]));
    stmts.push(rt_call(
        Some(5),
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![loc(0), loc(8)],
        f_ty,
    ));
    stmts.extend(assert_cell_eq(5, 6, 7.0));
    // Write via narrow i32 BoundedArray `[0, 0]` = 11.0 and read back.
    stmts.push(make_array(8, bounded_i32, &[0, 0]));
    stmts.push(rt_call(
        None,
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![
            loc(0),
            loc(8),
            MirOperand::Constant(MirConstant::Float(11.0)),
        ],
        v_ty,
    ));
    stmts.push(rt_call(
        Some(5),
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![loc(0), loc(8)],
        f_ty,
    ));
    stmts.extend(assert_cell_eq(5, 6, 11.0));

    let f = simple_fn(
        0,
        vec![
            local(0, tf64),
            local(1, list_f64),
            local(2, list_i64),
            local(3, list_i64),
            local(4, bounded_i64),
            local(5, f_ty),
            local(6, b_ty),
            local(7, i_ty),
            local(8, bounded_i32),
        ],
        i_ty,
        vec![blk(
            0,
            stmts,
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
                span: span(),
            },
        )],
    );

    let lir = lower_and_roundtrip(vec![f], types);
    let mut host = TensorMockHost::default();
    assert_eq!(
        run_with_host(&lir, &mut host),
        Outcome::Returned(vec![Scalar::I64(1)])
    );
    let (_, shape, data) = host.tensors.values().next().unwrap();
    assert_eq!(shape, &[2, 2]);
    let bits: Vec<i64> = [11.0_f64, 2.0, 5.0, 7.0]
        .into_iter()
        .map(|f| f.to_bits() as i64)
        .collect();
    assert_eq!(data, &bits);
}

#[test]
fn tensor_inline_coords_column_overflow_and_negative_fault_oracle() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let f64_ty = types.primitive(Primitive::Float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape_2x2)));
    let list_f64 = MirType::semantic(types.intern(Type::Array(f64_ty)));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let bounded_i64 = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_ty,
        capacity: two,
    }));
    let bounded_i32 = MirType::semantic(types.intern(Type::BoundedArray {
        element: i32_ty,
        capacity: two,
    }));
    let f_ty = MirType::semantic(f64_ty);
    let v_ty = MirType::semantic(types.primitive(Primitive::Void));

    let run_case = |coord_ty: MirType, coords: [i64; 2], is_write: bool| -> Outcome {
        let mut stmts = make_float_tensor_2x2(0, tf64, 1, 2, list_f64, list_i64);
        stmts.push(make_array(3, coord_ty, &coords));
        if is_write {
            stmts.push(rt_call(
                None,
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    loc(0),
                    loc(3),
                    MirOperand::Constant(MirConstant::Float(9.0)),
                ],
                v_ty,
            ));
        } else {
            stmts.push(rt_call(
                Some(4),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![loc(0), loc(3)],
                f_ty,
            ));
        }
        let f = simple_fn(
            0,
            vec![
                local(0, tf64),
                local(1, list_f64),
                local(2, list_i64),
                local(3, coord_ty),
                local(4, f_ty),
            ],
            v_ty,
            vec![blk(
                0,
                stmts,
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            )],
        );
        let lir = lower_and_roundtrip(vec![f], types.clone());
        let mut host = TensorMockHost::default();
        run_with_host(&lir, &mut host)
    };

    // `[0, 2]` on `[2, 2]` overflows column 2 even though `0 * 2 + 2 = 2` is a valid flat ordinal.
    for is_write in [false, true] {
        assert!(matches!(
            run_case(bounded_i64, [0, 2], is_write),
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ));
    }
    // Negative narrow `i32` coordinate must sign-extend to `-1` and trap.
    assert!(matches!(
        run_case(bounded_i32, [-1, 0], false),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
}
