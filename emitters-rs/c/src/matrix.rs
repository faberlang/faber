//! Fixed-shape floating matrix carriers and host operations for the C backend.
//!
//! Matrix values are inline by-value fixed-layout C structs (matching register-class matrix
//! value semantics, with zero arena allocation). Their cells remain in row-major order, and
//! optional inverses use a `{ bool has; <matrix> value; }` struct. The admission boundary is
//! deliberately narrow: literal 2-D shapes with at most 256 cells and f32/f64 elements; the
//! implemented operations are the glyph corpus surface, matrix-vector apply, transpose, and
//! analytic 2x2 inverse.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::ty::{Elem, Inner, TensorElem, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirArrayElement, HirBinOp, HirCallArg, HirExpression, HirExpressionKind};
use std::fmt::Write as _;

pub(crate) fn carrier_name(element: TensorElem, rows: u8, columns: u8) -> String {
    format!("faber_matrix_{}x{rows}x{columns}", element.marker())
}

pub(crate) fn opt_carrier_name(element: TensorElem, rows: u8, columns: u8) -> String {
    format!("faber_opt_matrix_{}x{rows}x{columns}", element.marker())
}

fn element_formatter(element: TensorElem) -> (&'static str, usize) {
    match element {
        TensorElem::Float => ("faber_f64_text", 400),
        TensorElem::Float32 => ("faber_f32_text", 64),
        _ => ("faber_i128_text", 41),
    }
}

impl Emitter<'_> {
    /// Emit declarations and any requested runner-style matrix display functions.
    pub(crate) fn matrix_declarations(&self) -> String {
        let mut out = String::new();
        for &(element, rows, columns) in &self.matrices {
            let name = carrier_name(element, rows, columns);
            let opt_name = opt_carrier_name(element, rows, columns);
            let cells = usize::from(rows) * usize::from(columns);
            writeln!(
                out,
                "typedef struct {name} {{ {} cells[{cells}]; }} {name};",
                element.c_type()
            )
            .ok();
            writeln!(
                out,
                "typedef struct {opt_name} {{ bool has; {name} value; }} {opt_name};"
            )
            .ok();
        }
        for &(element, rows, columns) in &self.matrix_shows {
            let name = carrier_name(element, rows, columns);
            let (formatter, lane_buffer) = element_formatter(element);
            let capacity = (lane_buffer + 2) * usize::from(rows) * usize::from(columns)
                + 4 * usize::from(rows)
                + 4;
            writeln!(
                out,
                "static inline __attribute__((unused)) const char *{name}_text(\
                 {name} value, char *buffer) {{"
            )
            .ok();
            out.push_str("    size_t at = 0;\n    size_t row;\n    size_t column;\n    buffer[at++] = '[';\n");
            writeln!(out, "    for (row = 0; row < {rows}; row++) {{").ok();
            out.push_str("        if (row > 0) { buffer[at++] = ','; buffer[at++] = ' '; }\n        buffer[at++] = '[';\n");
            writeln!(
                out,
                "        for (column = 0; column < {columns}; column++) {{"
            )
            .ok();
            writeln!(
                out,
                "            char lane_buffer[{lane_buffer}];\n            const char *text = {formatter}(value.cells[row * {columns} + column], lane_buffer);\n            size_t length = strlen(text);"
            )
            .ok();
            out.push_str("            if (column > 0) { buffer[at++] = ','; buffer[at++] = ' '; }\n            memcpy(buffer + at, text, length);\n            at += length;\n        }\n        buffer[at++] = ']';\n    }\n    buffer[at++] = ']';\n    buffer[at] = '\\0';\n    return buffer;\n}\n");
            writeln!(out, "/* matrix display buffer capacity: {capacity} */").ok();
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    pub(crate) fn matrix_literal(
        &mut self,
        elements: &[HirArrayElement],
        element: TensorElem,
        rows: u8,
        columns: u8,
    ) -> Result<Operand, CodegenError> {
        if !matches!(element, TensorElem::Float | TensorElem::Float32)
            || elements.len() != usize::from(rows)
        {
            return Err(not_yet("matrix literal shape outside the C carrier subset"));
        }
        let mut cells = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in elements {
            let HirArrayElement::Expr(row) = row else {
                return Err(not_yet("matrix literal with a spread row"));
            };
            let HirExpressionKind::Array(row) = &row.kind else {
                return Err(not_yet("matrix literal with a non-literal row"));
            };
            if row.len() != usize::from(columns) {
                return Err(unsupported("matrix literal row width mismatch"));
            }
            for cell in row {
                let HirArrayElement::Expr(cell) = cell else {
                    return Err(not_yet("matrix literal with a spread cell"));
                };
                let value = self.expr(cell)?;
                let value = self.settle(value, element.ty())?;
                if value.value != Value::from(element.ty()) {
                    return Err(not_yet("matrix cell stored without a float conversion"));
                }
                cells.push(value);
            }
        }
        self.allocate_matrix(element, rows, columns, cells)
    }

    pub(crate) fn matrix_conversion(
        &mut self,
        source: &HirExpression,
        element: TensorElem,
        rows: u8,
        columns: u8,
    ) -> Result<Operand, CodegenError> {
        if let HirExpressionKind::Array(elements) = &source.kind {
            return self.matrix_literal(elements, element, rows, columns);
        }
        if let Some(Ty::Tensor(source_element)) =
            source.ty.map(|ty| classify(self.types, ty)).transpose()?
        {
            return self.tensor_to_matrix(source, source_element, element, rows, columns);
        }
        let value = self.expr(source)?;
        if value.value == Value::Matrix(element, rows, columns) {
            Ok(value)
        } else if let Value::List(source_element) = value.value {
            self.list_to_matrix(value, source_element, element, rows, columns)
        } else {
            Err(not_yet("conversion to matrix from this value"))
        }
    }

    /// Materialize a runtime list into a fixed matrix: the semantic check has proved the
    /// element class and static shape, so this route only checks the live length against
    /// the cell count through the fault route and copies row-major.
    fn list_to_matrix(
        &mut self,
        list: Operand,
        source_element: Elem,
        element: TensorElem,
        rows: u8,
        columns: u8,
    ) -> Result<Operand, CodegenError> {
        if source_element.ty() != element.ty() {
            return Err(unsupported("list-to-matrix element class mismatch"));
        }
        let mut list = list;
        let effect = list.effect;
        let prelude = self.bind(&mut list)?;
        let payload = self.text_literal("list to matrix conversion failed")?;
        let route = self.fault_route(&payload);
        let cells = (0..usize::from(rows) * usize::from(columns))
            .map(|index| {
                Operand::new(
                    format!("({})->items[{index}]", list.text),
                    Value::from(element.ty()),
                )
            })
            .collect::<Vec<_>>();
        let matrix = self.allocate_matrix(element, rows, columns, cells)?;
        let checked = format!(
            "(__extension__ ({{ if (({})->len != INT64_C({})) {{ {route} }} {}; }}))",
            list.text,
            usize::from(rows) * usize::from(columns),
            matrix.text
        );
        Ok(Operand::new(wrap(&prelude, &checked), matrix.value).with_effect(effect))
    }

    /// Lower the checked scalar-coordinate matrix bracket read `m[[r, c]]`.
    pub(crate) fn matrix_index_read(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        element: TensorElem,
        rows: u8,
        columns: u8,
    ) -> Result<Operand, CodegenError> {
        let matrix = self.expr(base)?;
        if matrix.value != Value::Matrix(element, rows, columns) {
            return Err(unsupported("matrix bracket read from another carrier"));
        }
        let HirExpressionKind::Array(coordinates) = &index.kind else {
            return Err(not_yet("matrix bracket read without a coordinate tuple"));
        };
        let [HirArrayElement::Expr(row), HirArrayElement::Expr(column)] = coordinates.as_slice()
        else {
            return Err(not_yet(
                "matrix bracket read outside two scalar coordinates",
            ));
        };
        let row = self.expr(row)?;
        let row = self.fit(row)?;
        let column = self.expr(column)?;
        let column = self.fit(column)?;
        if row.value != Value::Int || column.value != Value::Int {
            return Err(unsupported(
                "matrix bracket coordinate that is not an integer",
            ));
        }
        let effect = matrix.effect || row.effect || column.effect;
        let mut operands = [matrix, row, column];
        let prelude = self.sequence(&mut operands)?;
        let [matrix, row, column] = operands;
        self.support.need(Helper::Trap);
        let route = "faber_trap(\"tensor get invalid index\");";
        let text = format!(
            "(__extension__ ({{ if ({} < 0 || {} >= INT64_C({rows}) || {} < 0 || {} >= INT64_C({columns})) {{ {route} }} ({}).cells[(size_t){} * {columns} + (size_t){}]; }}))",
            row.text, row.text, column.text, column.text, matrix.text, row.text, column.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::from(element.ty())).with_effect(effect))
    }

    /// Materialize a rank-two tensor into a fixed matrix after checking its live shape.
    fn tensor_to_matrix(
        &mut self,
        source: &HirExpression,
        source_element: TensorElem,
        element: TensorElem,
        rows: u8,
        columns: u8,
    ) -> Result<Operand, CodegenError> {
        if source_element != element {
            return Err(not_yet(
                "tensor-to-matrix conversion with element conversion",
            ));
        }
        let mut tensor = self.expr(source)?;
        if tensor.value != Value::Tensor(source_element) {
            return Err(unsupported("tensor-to-matrix source carrier mismatch"));
        }
        let effect = tensor.effect;
        let prelude = self.bind(&mut tensor)?;
        self.support.need(Helper::Tensor(source_element.family()));
        self.need_class(Ty::Tensor(source_element));
        let payload = self.text_literal("tensor to matrix conversion failed")?;
        let route = self.fault_route(&payload);
        let mut cells = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for index in 0..usize::from(rows) * usize::from(columns) {
            cells.push(Operand::new(
                format!(
                    "faber_tensor_{}_flat_at({}, {index})",
                    source_element.marker(),
                    tensor.text
                ),
                Value::from(element.ty()),
            ));
        }
        let matrix = self.allocate_matrix(element, rows, columns, cells)?;
        let checked = format!(
            "(__extension__ ({{ if (({}).storage == NULL || ({}).storage->rank != 2 || ({}).storage->shape[0] != INT64_C({rows}) || ({}).storage->shape[1] != INT64_C({columns})) {{ {route} }} {}; }}))",
            tensor.text, tensor.text, tensor.text, tensor.text, matrix.text
        );
        Ok(Operand::new(wrap(&prelude, &checked), matrix.value).with_effect(effect))
    }

    fn allocate_matrix(
        &mut self,
        element: TensorElem,
        rows: u8,
        columns: u8,
        mut cells: Vec<Operand>,
    ) -> Result<Operand, CodegenError> {
        if cells.len() != usize::from(rows) * usize::from(columns) {
            return Err(unsupported("matrix construction cell count mismatch"));
        }
        self.need_class(Ty::Matrix(element, rows, columns));
        let effect = cells.iter().any(|cell| cell.effect);
        let prelude = self.sequence(&mut cells)?;
        let name = carrier_name(element, rows, columns);
        let result = format!("faber_m{}", self.temps);
        self.temps += 1;
        let mut body = format!("{name} {result}; ");
        for (index, cell) in cells.iter().enumerate() {
            write!(body, "{result}.cells[{index}] = {}; ", cell.text).ok();
        }
        body.push_str(&result);
        Ok(Operand::new(
            wrap(&prelude, &format!("(__extension__ ({{ {body}; }}))")),
            Value::Matrix(element, rows, columns),
        )
        .with_effect(effect))
    }

    pub(crate) fn matrix_binary(
        &mut self,
        op: HirBinOp,
        result_ty: Option<radix_types::TypeId>,
        lhs: Operand,
        rhs: Operand,
    ) -> Result<Operand, CodegenError> {
        let effect = lhs.effect || rhs.effect;
        let mut operands = [lhs, rhs];
        let prelude = self.sequence(&mut operands)?;
        let [lhs, rhs] = operands;
        match (lhs.value, rhs.value) {
            (
                Value::Vector(left_element, left_width),
                Value::Vector(right_element, right_width),
            ) if op == HirBinOp::TensorProduct
                && left_element == right_element
                && matches!(left_element, TensorElem::Float | TensorElem::Float32) =>
            {
                let (element, rows, columns) = matrix_result_layout(self.types, result_ty)?;
                if rows != left_width || columns != right_width || element != left_element {
                    return Err(unsupported("matrix outer product result shape mismatch"));
                }
                self.need_class(Ty::Matrix(element, rows, columns));
                let matrix = carrier_name(element, rows, columns);
                let result = format!("faber_m{}", self.temps);
                let row = format!("faber_i{}", self.temps + 1);
                let column = format!("faber_j{}", self.temps + 2);
                self.temps += 3;
                let text = format!(
                    "(__extension__ ({{ {matrix} {result}; size_t {row}; size_t {column}; for ({row} = 0; {row} < {rows}; {row}++) for ({column} = 0; {column} < {columns}; {column}++) {result}.cells[{row} * {columns} + {column}] = ({}).lanes[{row}] * ({}).lanes[{column}]; {result}; }}))",
                    lhs.text, rhs.text
                );
                Ok(
                    Operand::new(wrap(&prelude, &text), Value::Matrix(element, rows, columns))
                        .with_effect(effect),
                )
            }
            (
                Value::Matrix(left_element, rows, inner),
                Value::Matrix(right_element, right_rows, columns),
            ) if left_element == right_element
                && matches!(op, HirBinOp::Dot | HirBinOp::Hadamard)
                && matches!(left_element, TensorElem::Float | TensorElem::Float32) =>
            {
                if op == HirBinOp::Dot && inner != right_rows {
                    return Err(unsupported("matrix multiplication inner extent mismatch"));
                }
                if op == HirBinOp::Hadamard && (rows != right_rows || inner != columns) {
                    return Err(unsupported("matrix elementwise shape mismatch"));
                }
                let (out_rows, out_columns) = if op == HirBinOp::Dot {
                    (rows, columns)
                } else {
                    (rows, inner)
                };
                if let Some(ty) = result_ty
                    && classify(self.type_view(), ty)?
                        != Ty::Matrix(left_element, out_rows, out_columns)
                {
                    return Err(unsupported("matrix operator result shape mismatch"));
                }
                self.need_class(Ty::Matrix(left_element, out_rows, out_columns));
                let matrix = carrier_name(left_element, out_rows, out_columns);
                let result = format!("faber_m{}", self.temps);
                self.temps += 1;
                let text = if op == HirBinOp::Hadamard {
                    format!(
                        "(__extension__ ({{ {matrix} {result}; size_t i; for (i = 0; i < {}; i++) {result}.cells[i] = ({}).cells[i] * ({}).cells[i]; {result}; }}))",
                        usize::from(out_rows) * usize::from(out_columns),
                        lhs.text,
                        rhs.text
                    )
                } else {
                    let row = format!("faber_i{}", self.temps);
                    let column = format!("faber_j{}", self.temps + 1);
                    let k = format!("faber_k{}", self.temps + 2);
                    self.temps += 3;
                    format!(
                        "(__extension__ ({{ {matrix} {result}; size_t {row}; size_t {column}; size_t {k}; for ({row} = 0; {row} < {out_rows}; {row}++) for ({column} = 0; {column} < {out_columns}; {column}++) {{ double accum = 0.0; for ({k} = 0; {k} < {inner}; {k}++) accum += (double)({}).cells[{row} * {inner} + {k}] * (double)({}).cells[{k} * {out_columns} + {column}]; {result}.cells[{row} * {out_columns} + {column}] = ({})accum; }} {result}; }}))",
                        lhs.text,
                        rhs.text,
                        left_element.c_type()
                    )
                };
                Ok(Operand::new(
                    wrap(&prelude, &text),
                    Value::Matrix(left_element, out_rows, out_columns),
                )
                .with_effect(effect))
            }
            (
                Value::Matrix(left_element, rows, columns),
                Value::Matrix(right_element, right_rows, right_columns),
            ) if left_element == right_element
                && matches!(
                    op,
                    HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
                ) =>
            {
                if rows != right_rows || columns != right_columns {
                    return Err(unsupported("matrix equality shape mismatch"));
                }
                self.support.need_bool();
                let equal = format!("faber_eq{}", self.temps);
                let index = format!("faber_i{}", self.temps + 1);
                self.temps += 2;
                let cells = usize::from(rows) * usize::from(columns);
                let negate = matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq);
                let text = format!(
                    "(__extension__ ({{ bool {equal} = true; size_t {index}; for ({index} = 0; {index} < {cells}; {index}++) {equal} = {equal} && (({}).cells[{index}] == ({}).cells[{index}]); {}{equal}; }}))",
                    lhs.text,
                    rhs.text,
                    if negate { "!" } else { "" }
                );
                Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
            }
            _ => Err(not_yet(
                "matrix glyph operation outside the C carrier subset",
            )),
        }
    }

    /// Lower supported matrix methods, including the fixed element count.
    pub(crate) fn matrix_method(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let Some(receiver_ty) = receiver.ty else {
            return Err(unsupported(
                "matrix method without a resolved receiver type",
            ));
        };
        let Ty::Matrix(element, rows, columns) = classify(self.type_view(), receiver_ty)? else {
            return Err(not_yet("matrix method receiver type"));
        };
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(not_yet("named, spread, or marked matrix method argument"));
        }
        let name = self.names.resolve_symbol(method);
        let mut matrix = self.expr(receiver)?;
        if matrix.value != Value::Matrix(element, rows, columns) {
            return Err(unsupported("matrix receiver carrier mismatch"));
        }
        let effect = matrix.effect;
        let receiver_prelude = self.bind(&mut matrix)?;
        matrix.effect = false;
        self.matrices.insert((element, rows, columns));
        match (name, args) {
            ("longitudo" | "length", []) => Ok(Operand::new(
                wrap(
                    &format!("{receiver_prelude}(void){}; ", matrix.text),
                    &format!("((int64_t){rows} * (int64_t){columns})"),
                ),
                Value::Int,
            )
            .with_effect(effect)),
            ("transpose", []) => {
                let (out_element, out_rows, out_columns) =
                    matrix_result_layout(self.types, expr.ty)?;
                if element != out_element || out_rows != columns || out_columns != rows {
                    return Err(unsupported("matrix transpose result shape mismatch"));
                }
                self.need_class(Ty::Matrix(element, out_rows, out_columns));
                let output = carrier_name(element, out_rows, out_columns);
                let result = format!("faber_m{}", self.temps);
                let row = format!("faber_i{}", self.temps + 1);
                let column = format!("faber_j{}", self.temps + 2);
                self.temps += 3;
                let text = format!(
                    "(__extension__ ({{ {output} {result}; size_t {row}; size_t {column}; for ({row} = 0; {row} < {out_rows}; {row}++) for ({column} = 0; {column} < {out_columns}; {column}++) {result}.cells[{row} * {out_columns} + {column}] = ({}).cells[{column} * {columns} + {row}]; {result}; }}))",
                    matrix.text
                );
                Ok(Operand::new(
                    wrap(&receiver_prelude, &text),
                    Value::Matrix(element, out_rows, out_columns),
                )
                .with_effect(effect))
            }
            ("applica" | "apply", [arg]) => {
                let vector = self.expr(&arg.expr)?;
                let Value::Vector(vector_element, width) = vector.value else {
                    return Err(unsupported("matrix apply argument is not a vector"));
                };
                if vector_element != element || width != columns {
                    return Err(unsupported("matrix apply vector width mismatch"));
                }
                let Some(result_ty) = expr.ty else {
                    return Err(unsupported("matrix apply without a result type"));
                };
                let Ty::Vector(result_element, result_width) =
                    classify(self.type_view(), result_ty)?
                else {
                    return Err(unsupported("matrix apply result type is not a vector"));
                };
                if result_element != element || result_width != rows {
                    return Err(unsupported("matrix apply result width mismatch"));
                }
                self.need_class(Ty::Vector(element, rows));
                let mut operands = [matrix, vector];
                let prelude = self.sequence(&mut operands)?;
                let [matrix, vector] = operands;
                let vector_name = crate::vector::carrier_name(element, rows);
                let lanes = (0..rows)
                    .map(|row| {
                        let terms = (0..columns)
                            .map(|column| {
                                format!(
                                    "(double)({}).cells[{}] * (double)({}).lanes[{column}]",
                                    matrix.text,
                                    usize::from(row) * usize::from(columns) + usize::from(column),
                                    vector.text
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(" + ");
                        format!("({})({terms})", element.c_type())
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let text = format!("({vector_name}){{ .lanes = {{{lanes}}} }}");
                let prelude = format!("{receiver_prelude}{prelude}");
                Ok(
                    Operand::new(wrap(&prelude, &text), Value::Vector(element, rows))
                        .with_effect(effect || vector.effect),
                )
            }
            ("inversa" | "invert", []) => {
                matrix.effect = effect;
                self.matrix_inverse(expr, &matrix, element, rows, columns, &receiver_prelude)
            }
            _ => Err(not_yet("matrix method outside the C carrier subset")),
        }
    }

    fn matrix_inverse(
        &mut self,
        expr: &HirExpression,
        matrix: &Operand,
        element: TensorElem,
        rows: u8,
        columns: u8,
        prelude: &str,
    ) -> Result<Operand, CodegenError> {
        if rows != 2 || columns != 2 {
            return Err(not_yet("matrix inverse outside the C 2x2 subset"));
        }
        let Some(result_ty) = expr.ty else {
            return Err(unsupported("matrix inverse without a result type"));
        };
        let Ty::Opt(Inner::Matrix(out_element, out_rows, out_columns)) =
            classify(self.type_view(), result_ty)?
        else {
            return Err(unsupported(
                "matrix inverse result is not an optional matrix",
            ));
        };
        if (element, rows, columns) != (out_element, out_rows, out_columns) {
            return Err(unsupported("matrix inverse result shape mismatch"));
        }
        self.need_class(Ty::Matrix(element, rows, columns));
        let opt_name = opt_carrier_name(element, rows, columns);
        let result = format!("faber_m{}", self.temps);
        self.temps += 1;
        let text = format!(
            "(__extension__ ({{ double a = (double)({}).cells[0]; double b = (double)({}).cells[1]; double c = (double)({}).cells[2]; double d = (double)({}).cells[3]; double det = a * d - b * c; {opt_name} {result} = {{0}}; if (det != 0.0) {{ {result}.has = true; {result}.value.cells[0] = ({}) (d / det); {result}.value.cells[1] = ({}) (-b / det); {result}.value.cells[2] = ({}) (-c / det); {result}.value.cells[3] = ({}) (a / det); }} {result}; }}))",
            matrix.text,
            matrix.text,
            matrix.text,
            matrix.text,
            element.c_type(),
            element.c_type(),
            element.c_type(),
            element.c_type()
        );
        Ok(Operand::new(
            wrap(prelude, &text),
            Value::Opt(Inner::Matrix(element, rows, columns)),
        )
        .with_effect(matrix.effect))
    }

    pub(crate) fn matrix_show(
        &mut self,
        value: &Operand,
        element: TensorElem,
        rows: u8,
        columns: u8,
    ) -> String {
        self.matrices.insert((element, rows, columns));
        self.matrix_shows.insert((element, rows, columns));
        let (_, lane_buffer) = element_formatter(element);
        let capacity = (lane_buffer + 2) * usize::from(rows) * usize::from(columns)
            + 4 * usize::from(rows)
            + 4;
        format!(
            "{}_text({}, (char[{capacity}]){{0}})",
            carrier_name(element, rows, columns),
            value.text
        )
    }
}

fn matrix_result_layout(
    types: &radix_types::TypeTable,
    ty: Option<radix_types::TypeId>,
) -> Result<(TensorElem, u8, u8), CodegenError> {
    let Some(ty) = ty else {
        return Err(unsupported(
            "matrix operation without a resolved result type",
        ));
    };
    match classify(types, ty)? {
        Ty::Matrix(element, rows, columns) => Ok((element, rows, columns)),
        _ => Err(unsupported("matrix operation result is not a matrix")),
    }
}

#[cfg(test)]
#[path = "matrix_display_test.rs"]
mod matrix_display_test;
