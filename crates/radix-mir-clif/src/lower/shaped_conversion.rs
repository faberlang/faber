//! Host materialization of a MIR shaped cast. The loop is over logical cells,
//! not physical storage, so a view and a contiguous input have the same result.

use radix_mir_core::MirConversionFlavor;
use radix_types::shaped_conversion::{ShapedFamily, parts};

use super::{
    BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirConversion, MirOperand,
    MirPlace, MirType, Rep, TypeTable, abi,
    convert::{Plan, numeric_conversion},
    packed_tensor_kind_code, rep_of, tensor_kind_code, types,
};

#[derive(Clone, Copy)]
enum CellCast {
    Numeric(Plan),
    Complex(radix_types::FloatFormat),
}

struct CastPlan {
    family: ShapedFamily,
    source: MirType,
    target: MirType,
    from: Rep,
    to: Rep,
    cell: CellCast,
    kind: Option<i64>,
}

fn plan(table: &TypeTable, conversion: &MirConversion) -> Option<CastPlan> {
    if conversion.flavor != MirConversionFlavor::Shaped {
        return None;
    }
    let (family, from, _) = parts(table, conversion.source_ty.semantic_id())?;
    let (target_family, to, _) = parts(table, conversion.target_ty.semantic_id())?;
    if family != target_family {
        return None;
    }
    let source = MirType::semantic(from);
    let target = MirType::semantic(to);
    let (from_rep, to_rep) = (rep_of(table, source).ok()?, rep_of(table, target).ok()?);
    let complex_format = if table.complex_float_format(from).is_some() {
        table.complex_float_format(to)
    } else {
        None
    };
    if complex_format.is_none()
        && ![from_rep, to_rep]
            .into_iter()
            .all(|rep| matches!(rep, Rep::Int | Rep::Float | Rep::Dec))
    {
        return None;
    }
    Some(CastPlan {
        family,
        source,
        target,
        from: from_rep,
        to: to_rep,
        cell: if let Some(format) = complex_format {
            CellCast::Complex(format)
        } else {
            CellCast::Numeric(numeric_conversion(table, from, to)?)
        },
        kind: if family == ShapedFamily::Tensor {
            Some(if complex_format.is_some() {
                super::complex_tensor_flat_kind(table, to)
            } else {
                tensor_kind_code(table, to).or_else(|| packed_tensor_kind_code(table, to))?
            })
        } else {
            None
        },
    })
}

pub(crate) fn supported(table: &TypeTable, conversion: &MirConversion) -> bool {
    plan(table, conversion).is_some()
}

impl FunctionLower<'_, '_> {
    pub(super) fn shaped_convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        operand: &MirOperand,
    ) -> Lowered<()> {
        let Some(plan) = plan(self.state.input.types, conversion) else {
            return Err(Decline::new(
                "unsupported host shaped conversion element types",
            ));
        };
        let (source, rep) = self.scalar(operand)?;
        let (length_symbol, read_symbol) = match (plan.family, rep) {
            (ShapedFamily::Tensor, Rep::Tensor) => {
                (&abi::device::TENSOR_LENGTH, &abi::device::TENSOR_INDEX)
            }
            (ShapedFamily::Vector, Rep::List) | (ShapedFamily::Matrix, Rep::Matrix) => {
                (&abi::LIST_LEN, &abi::LIST_GET)
            }
            _ => return Err(Decline::new("shaped conversion source representation")),
        };
        // An unbacked rank-zero seed has a logical length of one but no cell to read.
        // Preserve that seed rather than materializing a scalar or indexing its empty backing.
        let seed_join = if plan.kind.is_some() {
            let is_seed = self
                .call_runtime(&abi::device::TENSOR_UNBACKED_SEED, &[source])?
                .ok_or_else(|| Decline::new("seed predicate"))?;
            let seed = self.builder.create_block();
            let materialize = self.builder.create_block();
            let join = self.builder.create_block();
            self.builder.append_block_param(join, types::I64);
            self.builder
                .ins()
                .brif(is_seed, seed, &[], materialize, &[]);
            self.builder.switch_to_block(seed);
            let empty = self
                .call_runtime(&abi::device::TENSOR_EMPTY, &[])?
                .ok_or_else(|| Decline::new("empty tensor handle"))?;
            self.builder.ins().jump(join, &[BlockArg::Value(empty)]);
            self.builder.switch_to_block(materialize);
            Some(join)
        } else {
            None
        };
        let length = if plan.family == ShapedFamily::Matrix {
            self.matrix_length(conversion.source_ty)?
        } else {
            self.call_runtime(length_symbol, &[source])?
                .expect("cell count")
        };
        let result = if plan.family == ShapedFamily::Matrix {
            let (rows, cols) =
                super::matrix::shape(self.state.input.types, conversion.target_ty.semantic_id())
                    .ok_or_else(|| Decline::new("nonliteral matrix shaped conversion"))?;
            self.matrix_new_carrier(rows, cols, plan.target)?
        } else {
            self.call_runtime(&abi::LIST_NEW, &[])?
                .ok_or_else(|| Decline::new("cell list"))?
        };
        let raw_decimal = plan.kind.is_some() && plan.to == Rep::Dec;
        let tag = if raw_decimal {
            self.builder.ins().iconst(types::I32, abi::TAG_INT)
        } else {
            self.cell_tag_value(plan.to, plan.target)?
        };
        let mut scalar = conversion.clone();
        scalar.source_ty = plan.source;
        scalar.target_ty = plan.target;
        let cell = self
            .builder
            .declare_var(plan.to.cl_type().expect("numeric cell type"));
        let header = self.builder.create_block();
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(header, types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().jump(header, &[BlockArg::Value(zero)]);
        self.builder.switch_to_block(header);
        let index = self.builder.block_params(header)[0];
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, length);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let value = if plan.family == ShapedFamily::Matrix {
            self.matrix_load_cell(source, index, plan.from)
        } else {
            let bits = self
                .call_runtime(read_symbol, &[source, index])?
                .ok_or_else(|| Decline::new("source cell"))?;
            if plan.kind.is_some() && plan.from == Rep::Dec {
                self.decimal_cell_from_raw(bits, plan.source.semantic_id())?
            } else {
                self.element_value(bits, plan.from)
            }
        };
        let value = match plan.cell {
            CellCast::Complex(format) => {
                let re = self
                    .call_runtime(&abi::COMPLEX_RE, &[value])?
                    .ok_or_else(|| Decline::new("complex cast real"))?;
                let im = self
                    .call_runtime(&abi::COMPLEX_IM, &[value])?
                    .ok_or_else(|| Decline::new("complex cast imaginary"))?;
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                self.call_runtime(&abi::COMPLEX_NEW, &[re, im, fmt])?
                    .ok_or_else(|| Decline::new("complex cast result"))?
            }
            CellCast::Numeric(numeric) => {
                self.numeric_convert(numeric, &scalar, value, cell, false)?;
                self.builder.use_var(cell)
            }
        };
        if plan.family == ShapedFamily::Matrix {
            self.matrix_store_cell(result, index, value, plan.to)?;
        } else {
            let bits = if raw_decimal {
                self.decimal_cell_raw(value, plan.target.semantic_id(), "shaped conversion cell")?
            } else {
                self.element_bits_unpinned(value, plan.to)?
            };
            self.call_runtime(&abi::LIST_PUSH, &[result, tag, bits])?;
        }
        let next = self.builder.ins().iadd_imm_s(index, 1);
        self.builder.ins().jump(header, &[BlockArg::Value(next)]);
        self.builder.switch_to_block(done);
        if let Some(kind) = plan.kind {
            let shape = self
                .call_runtime(&abi::device::TENSOR_SHAPE, &[source])?
                .expect("tensor shape");
            let kind = self.builder.ins().iconst(types::I64, kind);
            let zero_tag = self.builder.ins().iconst(types::I32, 0);
            let value = self.call_runtime(
                &abi::device::TENSOR_FROM_FLAT,
                &[result, shape, kind, zero_tag, zero, zero_tag],
            )?;
            let value = value.ok_or_else(|| Decline::new("tensor from flat handle"))?;
            let join = seed_join.ok_or_else(|| Decline::new("tensor seed join"))?;
            self.builder.ins().jump(join, &[BlockArg::Value(value)]);
            self.builder.switch_to_block(join);
            let value = self.builder.block_params(join)[0];
            self.finish_collection(destination, (Some(value), Rep::Tensor))
        } else {
            let result_rep = if plan.family == ShapedFamily::Matrix {
                Rep::Matrix
            } else {
                Rep::List
            };
            self.finish_collection(destination, (Some(result), result_rep))
        }
    }
}
