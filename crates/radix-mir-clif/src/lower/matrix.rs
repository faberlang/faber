//! Register matrices use row-major tagged lists. MIR has already expanded register
//! arithmetic into scalar operations; only construction, cell access and boundary
//! conversions need a carrier here. Unlike tensors these values need no device session.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirAggregateItem, MirConversion,
    MirOperand, MirPlace, MirType, Rep, Type, TypeId, TypeTable, Value, abi, resolve, types,
};

fn plain_float(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        resolve(table, ty),
        Type::Primitive(super::Primitive::Float)
            | Type::SizedNumeric(
                super::Primitive::Float,
                super::NumericWidth::F32 | super::NumericWidth::F64 | super::NumericWidth::BF16
            )
    )
}

pub(super) fn shape(table: &TypeTable, ty: TypeId) -> Option<(u8, u8)> {
    let Type::Matrix(_, shape) = table.get(table.peel_access_marker(ty).1) else {
        return None;
    };
    radix_mir_core::matrix_shape::literal_matrix_shape(*shape, table)
}

/// Matrix/list conversions preserve element identity, or round plain float cells.
/// Other element-changing conversions remain explicit refusals rather than unchecked copies.
pub(crate) fn matrix_conversion(table: &TypeTable, source: TypeId, target: TypeId) -> bool {
    match (resolve(table, source), resolve(table, target)) {
        (Type::Array(from) | Type::BoundedArray { element: from, .. }, Type::Matrix(to, _))
            if shape(table, target).is_some() =>
        {
            let from = match resolve(table, *from) {
                Type::Array(inner) | Type::BoundedArray { element: inner, .. } => *inner,
                _ => *from,
            };
            resolve(table, from) == resolve(table, *to)
                || (plain_float(table, from) && plain_float(table, *to))
        }
        (Type::Matrix(from, _), Type::Array(to)) => resolve(table, *from) == resolve(table, *to),
        _ => false,
    }
}

impl FunctionLower<'_, '_> {
    /// A matrix literal carries exactly one operand per cell of its literal shape; a
    /// different count would build a list the cell projections index out of bounds.
    pub(super) fn matrix_construct_cells(
        &self,
        ty: MirType,
        items: &[MirAggregateItem],
    ) -> Lowered<(u8, u8)> {
        let (rows, columns) = shape(self.state.input.types, ty.semantic_id()).ok_or_else(|| {
            crate::lower::decline_not_yet!("nonliteral_matrix_shape", "nonliteral matrix shape")
        })?;
        let cells = usize::from(rows) * usize::from(columns);
        if items.len() != cells
            || items
                .iter()
                .any(|item| !matches!(item, MirAggregateItem::Operand(_)))
        {
            return Err(crate::lower::decline_not_yet!(
                "matrix_construct_cell_count",
                "matrix construct cell count"
            ));
        }
        Ok((rows, columns))
    }

    /// Allocate an unboxed matrix carrier for `rows x columns` cells.
    pub(super) fn matrix_new_carrier(
        &mut self,
        rows: u8,
        columns: u8,
        element_ty: MirType,
    ) -> Lowered<Value> {
        let rep = super::rep_of(self.state.input.types, element_ty)?;
        let tag = self.cell_tag_value(rep, element_ty)?;
        let rows_val = self.builder.ins().iconst(types::I64, i64::from(rows));
        let cols_val = self.builder.ins().iconst(types::I64, i64::from(columns));
        self.call_runtime(&abi::MATRIX_NEW, &[rows_val, cols_val, tag])?
            .ok_or_else(|| Decline::new("matrix new result"))
    }

    /// Load the `cells` pointer from `FaberClifMatrixHeader`.
    pub(super) fn matrix_cells_ptr(&mut self, matrix: Value) -> Value {
        let offset = i32::try_from(std::mem::offset_of!(
            radix_runtime_contract::clif_shapes::FaberClifMatrixHeader,
            cells
        ))
        .unwrap_or(0);
        self.builder.ins().load(
            types::I64,
            cranelift_codegen::ir::MachMemFlags::new(),
            matrix,
            offset,
        )
    }

    /// Compute `cells + 8 * index`.
    pub(super) fn matrix_cell_addr(&mut self, cells_ptr: Value, index: Value) -> Value {
        let eight = self.builder.ins().iconst(types::I64, 8);
        let byte_offset = self.builder.ins().imul(index, eight);
        self.builder.ins().iadd(cells_ptr, byte_offset)
    }

    /// Encode a cell value into its 64-bit matrix payload.
    pub(super) fn encode_matrix_cell_payload(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        let value = if matches!(rep, Rep::WideInt(_)) || (rep == Rep::Int && self.is_wide(value)) {
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_WIDE_INT);
            self.call_runtime(&abi::DUPLICATE, &[tag, value])?
                .ok_or_else(|| Decline::new("wide cell duplicate"))?
        } else if super::wide_limbs::wide_rep_bits(rep).is_some() {
            self.call_runtime(&abi::WIDE_LIMBS_BOX, &[value])?
                .ok_or_else(|| Decline::new("wide cell box"))?
        } else {
            value
        };
        Ok(match rep {
            Rep::Float => self.builder.ins().bitcast(
                types::I64,
                cranelift_codegen::ir::MachMemFlags::new(),
                value,
            ),
            Rep::Bool => self.builder.ins().uextend(types::I64, value),
            _ => value,
        })
    }

    /// Decode a 64-bit matrix payload into its element representation.
    pub(super) fn decode_matrix_cell_payload(&mut self, payload: Value, rep: Rep) -> Value {
        match rep {
            Rep::Float => self.builder.ins().bitcast(
                types::F64,
                cranelift_codegen::ir::MachMemFlags::new(),
                payload,
            ),
            Rep::Bool => self.builder.ins().ireduce(types::I8, payload),
            _ => payload,
        }
    }

    /// Load a cell at `index` from a matrix carrier.
    pub(super) fn matrix_load_cell(&mut self, matrix: Value, index: Value, rep: Rep) -> Value {
        let cells_ptr = self.matrix_cells_ptr(matrix);
        let addr = self.matrix_cell_addr(cells_ptr, index);
        let payload = self.builder.ins().load(
            types::I64,
            cranelift_codegen::ir::MachMemFlags::new(),
            addr,
            0,
        );
        self.decode_matrix_cell_payload(payload, rep)
    }

    /// Store `value` into a matrix carrier at `index`.
    pub(super) fn matrix_store_cell(
        &mut self,
        matrix: Value,
        index: Value,
        value: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let payload = self.encode_matrix_cell_payload(value, rep)?;
        let cells_ptr = self.matrix_cells_ptr(matrix);
        let addr = self.matrix_cell_addr(cells_ptr, index);
        self.builder
            .ins()
            .store(cranelift_codegen::ir::MachMemFlags::new(), payload, addr, 0);
        Ok(())
    }

    /// The number of cells follows from the validated literal shape, including empty axes.
    pub(super) fn matrix_length(&mut self, ty: MirType) -> Lowered<Value> {
        let (rows, columns) = shape(self.state.input.types, ty.semantic_id()).ok_or_else(|| {
            crate::lower::decline_not_yet!("nonliteral_matrix_shape", "nonliteral matrix shape")
        })?;
        Ok(self
            .builder
            .ins()
            .iconst(types::I64, i64::from(rows) * i64::from(columns)))
    }

    /// Resolve a validated literal cell into its row-major list offset.
    pub(super) fn matrix_cell_index(&mut self, ty: MirType, row: u8, column: u8) -> Lowered<Value> {
        let (rows, columns) = shape(self.state.input.types, ty.semantic_id()).ok_or_else(|| {
            crate::lower::decline_not_yet!("nonliteral_matrix_shape", "nonliteral matrix shape")
        })?;
        if row >= rows || column >= columns {
            return Err(Decline::new("matrix cell outside shape"));
        }
        Ok(self.builder.ins().iconst(
            types::I64,
            i64::from(row) * i64::from(columns) + i64::from(column),
        ))
    }

    /// Build the row wrappers only at a display boundary; arithmetic stays flat.
    pub(super) fn matrix_rows(&mut self, flat: Value, ty: MirType) -> Lowered<Value> {
        let (rows, columns) = shape(self.state.input.types, ty.semantic_id()).ok_or_else(|| {
            crate::lower::decline_not_yet!("nonliteral_matrix_display", "nonliteral matrix display")
        })?;
        let element = self.element_type(ty)?;
        let rep = super::rep_of(self.state.input.types, element)?;
        let tag = self.cell_tag_value(rep, element)?;
        let list_tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
        let result = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list result"))?;
        let cells_ptr = self.matrix_cells_ptr(flat);
        for row in 0..rows {
            let cells = self
                .call_runtime(&abi::LIST_NEW, &[])?
                .ok_or_else(|| Decline::new("list result"))?;
            for column in 0..columns {
                let index = self.matrix_cell_index(ty, row, column)?;
                let addr = self.matrix_cell_addr(cells_ptr, index);
                let bits = self.builder.ins().load(
                    types::I64,
                    cranelift_codegen::ir::MachMemFlags::new(),
                    addr,
                    0,
                );
                self.call_runtime(&abi::LIST_PUSH, &[cells, tag, bits])?;
            }
            self.call_runtime(&abi::LIST_PUSH, &[result, list_tag, cells])?;
        }
        Ok(result)
    }

    /// Check all row boundaries before reading cells. Recovery uses the normal
    /// conversion control flow, including lazy recovery regions.
    pub(super) fn matrix_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let (source, rep) = self.scalar(argument)?;
        if matches!(
            resolve(self.state.input.types, conversion.source_ty.semantic_id()),
            Type::Matrix(..)
        ) {
            if rep != Rep::Matrix {
                return Err(Decline::new("matrix conversion source"));
            }
            let flat = self.matrix_to_flat_list(source, conversion.source_ty)?;
            return self.define_result(destination, Some(flat), Rep::List);
        }
        if rep != Rep::List {
            return Err(Decline::new("matrix conversion source"));
        }
        let (rows, columns) = shape(self.state.input.types, conversion.target_ty.semantic_id())
            .ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "nonliteral_matrix_conversion",
                    "nonliteral matrix conversion"
                )
            })?;
        let (Type::Array(element) | Type::BoundedArray { element, .. }) =
            resolve(self.state.input.types, conversion.source_ty.semantic_id())
        else {
            return Err(Decline::new("matrix conversion source type"));
        };
        let nested = matches!(
            resolve(self.state.input.types, *element),
            Type::Array(_) | Type::BoundedArray { .. }
        );
        let source_element = if nested {
            self.element_type(MirType::semantic(*element))?
                .semantic_id()
        } else {
            *element
        };
        let target_element = self.element_type(conversion.target_ty)?.semantic_id();
        let rounding = resolve(self.state.input.types, source_element)
            != resolve(self.state.input.types, target_element)
            && plain_float(self.state.input.types, target_element);
        let copy_register_cells = matches!(
            resolve(self.state.input.types, target_element),
            Type::Vector(..) | Type::Matrix(..)
        );
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let length = self
            .call_runtime(&abi::LIST_LEN, &[source])?
            .expect("list length");
        let expected = if nested {
            i64::from(rows)
        } else {
            i64::from(rows) * i64::from(columns)
        };
        let failed = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, length, expected);
        let invalid = self.builder.create_block();
        let valid = self.builder.create_block();
        let finish = self.builder.create_block();
        self.builder.append_block_param(finish, types::I8);
        self.builder.append_block_param(finish, types::I64);
        self.builder.ins().brif(failed, invalid, &[], valid, &[]);
        self.builder.switch_to_block(valid);
        if nested {
            // Validate every row before constructing the flattened result.
            for row in 0..rows {
                let index = self.builder.ins().iconst(types::I64, i64::from(row));
                let cells = self
                    .call_runtime(&abi::LIST_GET, &[source, index])?
                    .expect("row result");
                let length = self
                    .call_runtime(&abi::LIST_LEN, &[cells])?
                    .expect("row length");
                let failed =
                    self.builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, length, i64::from(columns));
                let next = self.builder.create_block();
                self.builder.ins().brif(failed, invalid, &[], next, &[]);
                self.builder.switch_to_block(next);
            }
        }
        // Allocate only on the successful edge, after all shape checks.
        let target_element = self.element_type(conversion.target_ty)?;
        let target_rep = super::rep_of(self.state.input.types, target_element)?;
        let cell_tag = self.cell_tag_value(target_rep, target_element)?;
        let result = self.matrix_new_carrier(rows, columns, target_element)?;
        let cells_ptr = self.matrix_cells_ptr(result);
        if nested {
            for row in 0..rows {
                let row_idx = self.builder.ins().iconst(types::I64, i64::from(row));
                let row_list = self
                    .call_runtime(&abi::LIST_GET, &[source, row_idx])?
                    .expect("row result");
                for col in 0..columns {
                    let col_idx = self.builder.ins().iconst(types::I64, i64::from(col));
                    let bits = self
                        .call_runtime(&abi::LIST_GET, &[row_list, col_idx])?
                        .ok_or_else(|| Decline::new("cell result"))?;
                    let bits = if copy_register_cells {
                        self.call_runtime(&abi::DUPLICATE, &[cell_tag, bits])?
                            .ok_or_else(|| Decline::new("cell copy"))?
                    } else if rounding {
                        let value = self.builder.ins().bitcast(
                            types::F64,
                            cranelift_codegen::ir::MachMemFlags::new(),
                            bits,
                        );
                        let narrow = self.builder.ins().fdemote(types::F32, value);
                        let wide = self.builder.ins().fpromote(types::F64, narrow);
                        self.builder.ins().bitcast(
                            types::I64,
                            cranelift_codegen::ir::MachMemFlags::new(),
                            wide,
                        )
                    } else {
                        bits
                    };
                    let flat_idx = usize::from(row) * usize::from(columns) + usize::from(col);
                    let byte_offset = i32::try_from(flat_idx * 8)
                        .map_err(|_| Decline::new("matrix cell byte offset"))?;
                    self.builder.ins().store(
                        cranelift_codegen::ir::MachMemFlags::new(),
                        bits,
                        cells_ptr,
                        byte_offset,
                    );
                }
            }
        } else {
            let total = usize::from(rows) * usize::from(columns);
            for idx in 0..total {
                let idx_val = self.builder.ins().iconst(types::I64, idx as i64);
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[source, idx_val])?
                    .ok_or_else(|| Decline::new("cell result"))?;
                let bits = if copy_register_cells {
                    self.call_runtime(&abi::DUPLICATE, &[cell_tag, bits])?
                        .ok_or_else(|| Decline::new("cell copy"))?
                } else if rounding {
                    let value = self.builder.ins().bitcast(
                        types::F64,
                        cranelift_codegen::ir::MachMemFlags::new(),
                        bits,
                    );
                    let narrow = self.builder.ins().fdemote(types::F32, value);
                    let wide = self.builder.ins().fpromote(types::F64, narrow);
                    self.builder.ins().bitcast(
                        types::I64,
                        cranelift_codegen::ir::MachMemFlags::new(),
                        wide,
                    )
                } else {
                    bits
                };
                let byte_offset =
                    i32::try_from(idx * 8).map_err(|_| Decline::new("matrix cell byte offset"))?;
                self.builder.ins().store(
                    cranelift_codegen::ir::MachMemFlags::new(),
                    bits,
                    cells_ptr,
                    byte_offset,
                );
            }
        }
        let no = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().jump(
            finish,
            &[super::BlockArg::Value(no), super::BlockArg::Value(result)],
        );
        self.builder.switch_to_block(invalid);
        let yes = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().jump(
            finish,
            &[super::BlockArg::Value(yes), super::BlockArg::Value(source)],
        );
        self.builder.switch_to_block(finish);
        let failed = self.builder.block_params(finish)[0];
        let result = self.builder.block_params(finish)[1];
        let converted = self.finish_conversion(
            result,
            Some((
                failed,
                super::convert::Failure::conversion("Failed", "lista", "matrix"),
            )),
            recovery,
            Rep::Matrix,
            region,
        )?;
        self.define_result(destination, Some(converted), Rep::Matrix)
    }

    /// Materialize an independent flat list from a matrix carrier.
    pub(super) fn matrix_to_flat_list(
        &mut self,
        matrix: Value,
        matrix_ty: MirType,
    ) -> Lowered<Value> {
        let (rows, columns) =
            shape(self.state.input.types, matrix_ty.semantic_id()).ok_or_else(|| {
                crate::lower::decline_not_yet!("nonliteral_matrix_shape", "nonliteral matrix shape")
            })?;
        let element = self.element_type(matrix_ty)?;
        let rep = super::rep_of(self.state.input.types, element)?;
        let tag = self.cell_tag_value(rep, element)?;
        let result = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list result"))?;
        let total = usize::from(rows) * usize::from(columns);
        if total > 0 {
            let cells_ptr = self.matrix_cells_ptr(matrix);
            let copy_register_cells = matches!(
                resolve(self.state.input.types, element.semantic_id()),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Map(_, _)
                    | Type::Set(_)
                    | Type::Record(_)
                    | Type::Tuple(_)
                    | Type::Vector(_, _)
                    | Type::Matrix(_, _)
            );
            for idx in 0..total {
                let byte_offset =
                    i32::try_from(idx * 8).map_err(|_| Decline::new("matrix cell byte offset"))?;
                let bits = self.builder.ins().load(
                    types::I64,
                    cranelift_codegen::ir::MachMemFlags::new(),
                    cells_ptr,
                    byte_offset,
                );
                let bits = if copy_register_cells {
                    self.call_runtime(&abi::DUPLICATE, &[tag, bits])?
                        .ok_or_else(|| Decline::new("cell copy"))?
                } else {
                    bits
                };
                self.call_runtime(&abi::LIST_PUSH, &[result, tag, bits])?;
            }
        }
        Ok(result)
    }
}

impl FunctionLower<'_, '_> {
    /// Matrices share the tensor coordinate contract, but not its registry handle.
    pub(super) fn matrix_collection(
        &mut self,
        destination: Option<&MirPlace>,
        op: super::MirCollectionOp,
        call: &super::MirRuntimeCall,
    ) -> Lowered<()> {
        use super::{BlockArg, MirCollectionOp};
        let receiver = call
            .args
            .first()
            .ok_or_else(|| Decline::new("matrix receiver"))?;
        let ty = self.operand_type(receiver)?;
        let (rows, columns) = shape(self.state.input.types, ty.semantic_id())
            .ok_or_else(|| Decline::new("matrix shape"))?;
        let (handle, _) = self.scalar(receiver)?;
        if op == MirCollectionOp::TensorFlatten {
            let flat = self.matrix_to_flat_list(handle, ty)?;
            return self.finish_collection(destination, (Some(flat), Rep::List));
        }
        if op == MirCollectionOp::TensorShape {
            let list = self.call_runtime(&abi::LIST_NEW, &[])?.expect("shape list");
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
            for axis in [rows, columns] {
                let axis = self.builder.ins().iconst(types::I64, i64::from(axis));
                self.call_runtime(&abi::LIST_PUSH, &[list, tag, axis])?;
            }
            return self.finish_collection(destination, (Some(list), Rep::List));
        }
        let index = call
            .args
            .get(1)
            .ok_or_else(|| Decline::new("matrix index"))?;
        let (index, index_rep) = self.scalar(index)?;
        if index_rep != Rep::List {
            return Err(Decline::new("matrix coordinate list representation"));
        }
        let message = if op == MirCollectionOp::TensorSet {
            radix_runtime_contract::tensor::ERR_PONDE_INVALID_INDEX
        } else {
            radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX
        };
        self.validate_matrix_coordinates(index, message)?;
        let element = self.element_type(ty)?;
        let element_rep = super::rep_of(self.state.input.types, element)?;
        let store = if op == MirCollectionOp::TensorSet {
            let value = call
                .args
                .get(2)
                .ok_or_else(|| Decline::new("matrix store value"))?;
            Some(self.element_operand(value, element)?.0)
        } else {
            None
        };
        let optional = matches!(
            resolve(self.state.input.types, call.return_ty.semantic_id()),
            Type::Option(_)
        );
        let invalid = self.builder.create_block();
        let read = self.builder.create_block();
        let finish = self.builder.create_block();
        self.builder.append_block_param(finish, types::I64);
        let length = self
            .call_runtime(&abi::LIST_LEN, &[index])?
            .expect("index length");
        let zero = self.builder.ins().iconst(types::I64, 0);
        let wrong_rank = self.builder.ins().icmp_imm_s(IntCC::NotEqual, length, 2);
        self.builder.ins().brif(wrong_rank, invalid, &[], read, &[]);
        self.builder.switch_to_block(read);
        let one = self.builder.ins().iconst(types::I64, 1);
        let row = self
            .call_runtime(&abi::LIST_GET, &[index, zero])?
            .expect("row");
        let column = self
            .call_runtime(&abi::LIST_GET, &[index, one])?
            .expect("column");
        // Unsigned comparisons reject negative coordinates as well as high ones.
        let bad_row =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, row, i64::from(rows));
        let bad_column = self.builder.ins().icmp_imm_u(
            IntCC::UnsignedGreaterThanOrEqual,
            column,
            i64::from(columns),
        );
        let outside = self.builder.ins().bor(bad_row, bad_column);
        let valid = self.builder.create_block();
        self.builder.ins().brif(outside, invalid, &[], valid, &[]);
        self.builder.switch_to_block(valid);
        let base = self.builder.ins().imul_imm_s(row, i64::from(columns));
        let offset = self.builder.ins().iadd(base, column);
        let result = if let Some(value) = store {
            self.matrix_store_cell(handle, offset, value, element_rep)?;
            zero
        } else {
            let cells_ptr = self.matrix_cells_ptr(handle);
            let addr = self.matrix_cell_addr(cells_ptr, offset);
            let bits = self.builder.ins().load(
                types::I64,
                cranelift_codegen::ir::MachMemFlags::new(),
                addr,
                0,
            );
            if optional {
                let value = self.element_value(bits, element_rep);
                self.wrap_some_typed(value, element_rep, element)?
            } else {
                bits
            }
        };
        self.builder.ins().jump(finish, &[BlockArg::Value(result)]);
        self.builder.switch_to_block(invalid);
        if optional && store.is_none() {
            self.builder.ins().jump(finish, &[BlockArg::Value(zero)]);
        } else {
            let failed = self.builder.ins().iconst(types::I8, 1);
            let message = if store.is_some() {
                radix_runtime_contract::tensor::ERR_PONDE_INVALID_INDEX
            } else {
                radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX
            };
            self.trap_if(failed, message)?;
            self.builder.ins().jump(finish, &[BlockArg::Value(zero)]);
        }
        self.builder.switch_to_block(finish);
        let result = self.builder.block_params(finish)[0];
        if store.is_some() {
            return Ok(());
        }
        let rep = if optional { Rep::Opt } else { element_rep };
        let value = self.element_value(result, rep);
        self.finish_collection(destination, (Some(value), rep))
    }
}

impl FunctionLower<'_, '_> {
    /// Negative coordinate cells are errors even for optional reads or wrong-rank lists.
    fn validate_matrix_coordinates(
        &mut self,
        coordinates: Value,
        message: &'static str,
    ) -> Lowered<()> {
        use super::BlockArg;
        let length = self
            .call_runtime(&abi::LIST_LEN, &[coordinates])?
            .expect("index length");
        let header = self.builder.create_block();
        self.builder.append_block_param(header, types::I64);
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().jump(header, &[BlockArg::Value(zero)]);
        self.builder.switch_to_block(header);
        let index = self.builder.block_params(header)[0];
        let more = self
            .builder
            .ins()
            .icmp(IntCC::SignedLessThan, index, length);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let coordinate = self
            .call_runtime(&abi::LIST_GET, &[coordinates, index])?
            .expect("coordinate");
        let negative = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, coordinate, 0);
        self.trap_if(negative, message)?;
        let next = self.builder.ins().iadd_imm_s(index, 1);
        self.builder.ins().jump(header, &[BlockArg::Value(next)]);
        self.builder.switch_to_block(done);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_conversions_preserve_element_identity_and_literal_shape() {
        let mut table = TypeTable::new();
        let element = table.primitive(radix_types::Primitive::Float);
        let number = table.primitive(radix_types::Primitive::Int);
        let rows = table.intern_index(radix_types::IndexExpr::Literal(2));
        let columns = table.intern_index(radix_types::IndexExpr::Literal(3));
        let dims = table.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
        let matrix = table.intern(Type::Matrix(element, dims));
        let flat = table.array(element);
        let nested = table.array(flat);
        let integers = table.array(number);
        let narrow = table.sized_numeric(
            super::super::Primitive::Float,
            super::super::NumericWidth::F32,
        );
        let narrow_matrix = table.intern(Type::Matrix(narrow, dims));
        assert!(matrix_conversion(&table, flat, narrow_matrix));
        assert!(matrix_conversion(&table, nested, narrow_matrix));
        assert_eq!(shape(&table, matrix), Some((2, 3)));
        assert!(matrix_conversion(&table, flat, matrix));
        assert!(matrix_conversion(&table, nested, matrix));
        assert!(matrix_conversion(&table, matrix, flat));
        assert!(!matrix_conversion(&table, integers, matrix));
        assert!(!matrix_conversion(&table, matrix, integers));
        assert!(!matrix_conversion(&table, flat, flat));
    }
}
