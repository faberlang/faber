//! Static explicit tensor expansion (`TensorExpand`) in pointwise `Elementwise`
//! kernels with proven mutable-output or returned-tensor delivery.

use super::*;

/// Return the slice of call operands whose values must stay live. For
/// `TensorExpand`, `call.args[1]` is a shape-only witness and is never read for
/// values, so only `call.args[0]` participates in value liveness.
pub(super) fn live_args(call: &radix_mir::MirRuntimeCall) -> &[MirOperand] {
    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorExpand) {
        call.args.get(..1).unwrap_or(&[])
    } else {
        &call.args
    }
}

impl Lowering<'_> {
    /// Lower a verified static `TensorExpand` inside a pointwise `Elementwise`
    /// kernel with proven mutable-output or returned-tensor delivery by projecting
    /// `self.state.lane` onto the immutable `f32` source parameter via
    /// `expansion.index_terms()` and reading directly with scalar `self.load`
    /// (never materializing a repeated buffer, never issuing wide W4 reads on
    /// stretched axes, and never reading values from the shape-witness operand).
    pub(super) fn tensor_expand(
        &mut self,
        call: &radix_mir::MirRuntimeCall,
    ) -> Result<V, LowerError> {
        if !self.is_elementwise
            || self.axis.is_some()
            || self.class_copy.is_some()
            || !matches!(self.state.window.top(), ReadWindow::Whole)
        {
            return Err(not_yet(
                "a tensor expansion outside a pointwise elementwise kernel",
            ));
        }
        let mutable_outputs = !self.projection.outs.is_empty()
            && self
                .projection
                .outs
                .iter()
                .all(|out| out.parameter && out.local.is_some());
        let returned_output = self.projection.outs.len() == 1
            && !self.projection.outs[0].parameter
            && self.projection.outs[0].local.is_none()
            && self.kernel.signature.output.source_local.is_none()
            && self.kernel.signature.output.access == radix_mir::MirKernelResourceAccess::Write
            && !self
                .kernel
                .function
                .params
                .iter()
                .any(|param| param.mode == radix_mir::MirParamMode::MutRef);
        if !mutable_outputs && !returned_output {
            return Err(not_yet(
                "a tensor expansion without a mutable output or proven returned tensor",
            ));
        }
        let expansion = radix_mir::tensor_expansion::TensorExpansion::for_call(
            self.kernel.function,
            call,
            self.kernel.context,
        )
        .ok_or_else(|| {
            not_yet("a tensor expansion without an exact compatible static tensor witness")
        })?;
        let Some(MirOperand::Place(source_place)) = call.args.first() else {
            return Err(not_yet(
                "a tensor expansion over a value that is not a tensor parameter",
            ));
        };
        if !source_place.projections.is_empty() {
            return Err(not_yet("a tensor expansion over a projected tensor"));
        }
        let MirPlaceBase::Local(source_local) = source_place.base else {
            return Err(not_yet(
                "a tensor expansion over a value that is not a tensor parameter",
            ));
        };
        let Some(ParamInfo::Tensor {
            name, cell, shape, ..
        }) = self.projection.infos.get(&source_local).cloned()
        else {
            return Err(not_yet(
                "a tensor expansion over a value that is not a tensor parameter",
            ));
        };
        if self.state.slots.contains_key(&Key::Local(source_local.0))
            || self
                .kernel
                .function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    radix_mir::read_analysis::statement_destination_place(statement)
                        .is_some_and(|dest| dest.base == MirPlaceBase::Local(source_local))
                })
        {
            return Err(not_yet(
                "a tensor expansion over a written or aliased tensor source",
            ));
        }
        if self
            .projection
            .outs
            .iter()
            .any(|out| out.local == Some(source_local) || out.name == name)
            || self.kernel.function.params.iter().any(|param| {
                param.local == source_local && param.mode == radix_mir::MirParamMode::MutRef
            })
        {
            return Err(not_yet(
                "a tensor expansion over a writable tensor parameter",
            ));
        }
        if cell.scalar != ScalarType::F32 || cell.carrier != Carrier::F32 {
            return Err(not_yet("a tensor expansion over elements that are not f32"));
        }
        let types = self.kernel.context.types.as_table();
        let Some(result_elem) = tensor_element(self.kernel.context, call.return_ty) else {
            return Err(internal("a tensor expansion whose result is not a tensor"));
        };
        let result_cell = super::super::types::cell(types, result_elem)?;
        if result_cell.scalar != ScalarType::F32 || result_cell.carrier != Carrier::F32 {
            return Err(not_yet("a tensor expansion over elements that are not f32"));
        }
        let Some(source_axes) = shape.as_deref().and_then(literal_dims) else {
            return Err(not_yet(
                "a tensor expansion over a run-time shaped source tensor",
            ));
        };
        if source_axes != expansion.source_shape {
            return Err(internal(
                "a tensor expansion whose source parameter disagrees with its expansion shape",
            ));
        }
        let ResultDomain::Literal {
            count: domain_count,
            dims: domain_dims,
        } = &self.domain
        else {
            return Err(not_yet(
                "a tensor expansion in a run-time or unshaped result domain",
            ));
        };
        let result_count = expansion
            .result_shape
            .iter()
            .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| impossible("a tensor expansion of more than 2^64 elements"))?;
        if result_count != *domain_count {
            return Err(not_yet(
                "a tensor expansion whose result shape disagrees with the kernel output shape",
            ));
        }
        if mutable_outputs {
            let Some(domain_dims) = domain_dims.as_ref() else {
                return Err(not_yet(
                    "a tensor expansion in a run-time or unshaped result domain",
                ));
            };
            if expansion.result_shape != *domain_dims {
                return Err(not_yet(
                    "a tensor expansion whose result shape disagrees with the kernel output shape",
                ));
            }
            if self.projection.outs.iter().any(|out| {
                out.shape.as_deref().and_then(literal_dims).as_deref()
                    != Some(expansion.result_shape.as_slice())
            }) {
                return Err(not_yet(
                    "a tensor expansion whose result shape disagrees with a mutable output shape",
                ));
            }
        } else {
            let out_dims = self.projection.outs[0]
                .shape
                .as_deref()
                .map(|axes| {
                    literal_dims(axes).ok_or_else(|| {
                        not_yet("a tensor expansion in a run-time or unshaped result domain")
                    })
                })
                .transpose()?;
            let return_dims = tensor_axes(self.kernel.context, self.kernel.function.return_ty)
                .as_deref()
                .and_then(literal_dims)
                .ok_or_else(|| {
                    not_yet("a tensor expansion in a run-time or unshaped result domain")
                })?;
            if domain_dims
                .as_ref()
                .is_some_and(|dims| dims != &expansion.result_shape)
                || out_dims
                    .as_ref()
                    .is_some_and(|dims| dims != &expansion.result_shape)
                || return_dims != expansion.result_shape
            {
                return Err(not_yet(
                    "a tensor expansion whose result shape disagrees with the kernel output shape",
                ));
            }
        }
        let mut src_index: Option<Expr> = None;
        for (_target_axis, target_stride, target_extent, source_stride) in expansion.index_terms() {
            let coord = if target_stride == 1 {
                self.state.lane.clone()
            } else {
                self.bind(expr::div(
                    self.state.lane.clone(),
                    self.lane_word(target_stride),
                ))
            };
            let wrapped = self.bind(expr::rem(coord, self.lane_word(target_extent)));
            let term = if source_stride == 1 {
                wrapped
            } else {
                self.bind(expr::mul(wrapped, self.lane_word(source_stride)))
            };
            src_index = Some(match src_index {
                None => term,
                Some(acc) => self.bind(expr::add(acc, term)),
            });
        }
        let src_index = src_index.unwrap_or_else(|| self.lane_word(0));
        Ok(self.load(&name, cell, src_index))
    }
}
