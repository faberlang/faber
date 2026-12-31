//! The Python tensor carrier prelude and its type-driven emission gate.

use crate::PythonCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_field, walk_function, walk_item, walk_local};
use radix_hir::{
    HirCallArg, HirExpression, HirField, HirFunction, HirItem, HirItemKind, HirLocal, HirModule,
};
use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_BROADCAST_SHAPE, ERR_CREA_INVALID_SHAPE,
    ERR_ELEMENT_COUNT_OVERFLOW, ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_RESHAPE_COUNT,
    ERR_MATMUL_ARGUMENT_RANK, ERR_MATMUL_BATCH_DIMENSION, ERR_MATMUL_INNER_DIMENSION,
    ERR_MATMUL_RECEIVER_RANK, ERR_NEGATIVE_DIM, ERR_PERMUTE_AXIS_OUT_OF_RANGE,
    ERR_PERMUTE_DUPLICATE_AXIS, ERR_PERMUTE_NEGATIVE_AXIS, ERR_PERMUTE_RANK,
    ERR_PONDE_INVALID_INDEX, ERR_SECTIO_INVALID_SLICE_BOUNDS, ERR_TENSOR_BOUNDED_CONVERSION,
    ERR_TENSOR_CONVERSION_COUNT_MISMATCH, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH,
    ERR_TENSOR_EDGE_NOT_SHIFTED, ERR_TENSOR_EDGE_POLICY_INVALID, ERR_TENSOR_EDGE_RANK_MISMATCH,
    ERR_TENSOR_EDGE_READ_ONLY, ERR_TENSOR_EDGE_UNRESOLVED_READ,
    ERR_TENSOR_GATHER_INDEX_OUT_OF_RANGE, ERR_TENSOR_MATERIALIZE_UNRESOLVED,
    ERR_TENSOR_RELU_ELEMENT_TYPE_MISMATCH, ERR_TENSOR_SOFTMAX_EMPTY, ERR_TENSOR_SOFTMAX_NONFINITE,
    ERR_TRANSPOSE_RANK,
};
use radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH;
use radix_types::{AppliedArg, IndexExpr, Primitive, RuntimeExtentId, Type, TypeId};

const RUNTIME: &str = include_str!("tensor_runtime.py");

/// Lift a registered scalar math function over the Python tensor carrier.
pub(crate) fn write_math_function(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !args.is_empty() {
        return Ok(false);
    }
    let Some(function) =
        radix_codegen_shared::unsupported::lifted_tensor_math(codegen.types, receiver.ty, name)
    else {
        return Ok(false);
    };
    let Some(element) = expr
        .ty
        .and_then(|ty| match crate::arith::peel_type(codegen, ty) {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        })
    else {
        return Ok(false);
    };
    let narrow = matches!(
        crate::arith::peel_type(codegen, element),
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
    );
    // The Python runtime `_faber_math` helper does not define signum or float
    // rounding entries; refuse them by name instead of emitting a runtime miss.
    if matches!(
        function,
        radix_types::MirMathFunction::Sign
            | radix_types::MirMathFunction::Floor
            | radix_types::MirMathFunction::Ceiling
            | radix_types::MirMathFunction::Round
            | radix_types::MirMathFunction::Truncate
    ) {
        return Err(radix_codegen_shared::unsupported::tensor_math_function(
            function,
            radix_codegen_shared::unsupported::Target::HirPython,
        ));
    }
    writer.write("_FaberTensor.map(");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", lambda __v: ");
    if narrow {
        writer.write("_faber_f32(");
    }
    if matches!(function, radix_types::MirMathFunction::Abs) {
        writer.write("abs(__v)");
    } else {
        writer.write(&format!("_faber_math(\"{}\", __v)", function.name()));
    }
    if narrow {
        writer.write(")");
    }
    writer.write(")");
    Ok(true)
}

/// Whether this HIR unit names a tensor carrier at a declaration or use site.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }

    impl Finder<'_, '_> {
        fn note_type(&mut self, ty: Option<TypeId>) {
            if let Some(ty) = ty {
                let mut visited = handroll::FxHashSet::default();
                if names_carrier(self.codegen, ty, &mut visited) {
                    self.found = true;
                }
            }
        }
    }

    impl HirVisitor for Finder<'_, '_> {
        fn visit_param(&mut self, param: &radix_hir::HirParam) {
            self.note_type(Some(param.ty));
            self.visit_def(param.def_id, param.name);
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_function(&mut self, function: &HirFunction) {
            self.note_type(function.ret_ty);
            self.note_type(function.err_ty);
            walk_function(self, function);
        }

        fn visit_field(&mut self, field: &HirField) {
            self.note_type(Some(field.ty));
            walk_field(self, field);
        }

        fn visit_local(&mut self, local: &HirLocal) {
            self.note_type(local.ty);
            walk_local(self, local);
        }

        fn visit_item(&mut self, item: &HirItem) {
            match &item.kind {
                HirItemKind::Enum(enum_item) => {
                    let variant_fields = enum_item
                        .variants
                        .iter()
                        .flat_map(|variant| variant.fields.iter());
                    for field in enum_item.commune_fields.iter().chain(variant_fields) {
                        self.note_type(Some(field.ty));
                    }
                }
                HirItemKind::TypeAlias(alias) => self.note_type(Some(alias.ty)),
                _ => {}
            }
            walk_item(self, item);
        }

        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            self.note_type(expr.ty);
            walk_expr(self, expr);
        }
    }

    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

fn names_carrier(
    codegen: &PythonCodegen<'_>,
    ty: TypeId,
    visited: &mut handroll::FxHashSet<TypeId>,
) -> bool {
    if !visited.insert(ty) {
        return false;
    }
    match codegen.types.get(ty) {
        Type::Field { element, .. } => names_carrier(codegen, *element, visited),
        Type::Space(_) | Type::Point(_) => false,
        Type::Tensor(_, _) => true,
        Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. } => false,
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. }
        | Type::Heap { element: inner, .. }
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => names_carrier(codegen, *inner, visited),
        Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparse(element, _)
        | Type::Range(element, _) => names_carrier(codegen, *element, visited),
        Type::Map(key, value) | Type::Ledger(key, value) => {
            names_carrier(codegen, *key, visited) || names_carrier(codegen, *value, visited)
        }
        Type::Record(fields) => fields
            .values()
            .any(|field| names_carrier(codegen, *field, visited)),
        Type::PromiseFailable(ok, err) | Type::AsyncCursor(ok, err) => {
            names_carrier(codegen, *ok, visited) || names_carrier(codegen, *err, visited)
        }
        Type::Func(signature) => {
            signature
                .params
                .iter()
                .any(|param| names_carrier(codegen, param.ty, visited))
                || names_carrier(codegen, signature.ret, visited)
                || signature
                    .err
                    .is_some_and(|err| names_carrier(codegen, err, visited))
        }
        Type::Applied(base, args) => {
            names_carrier(codegen, *base, visited)
                || args.iter().any(|arg| match arg {
                    AppliedArg::Type(ty) => names_carrier(codegen, *ty, visited),
                    AppliedArg::Size(_) | AppliedArg::Policy(_) => false,
                })
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => members
            .iter()
            .any(|member| names_carrier(codegen, *member, visited)),
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Rational
        | Type::Error => false,
    }
}

/// Emit an explicit conversion into the shared Python tensor carrier when its
/// source is already a flat/list-shaped tensor family.
pub(crate) fn generate_conversio(
    codegen: &PythonCodegen<'_>,
    expr: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let radix_hir::HirExpressionKind::Conversion {
        source,
        target: radix_hir::HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return Ok(false);
    };
    let target_type = crate::arith::peel_type(codegen, *target);
    let source_type = source.ty.map(|ty| crate::arith::peel_type(codegen, ty));
    if params.is_empty()
        && write_tensor_to_register(codegen, source, source_type, target_type, writer)?
    {
        return Ok(true);
    }
    let Type::Tensor(element, shape) = target_type else {
        return Ok(false);
    };
    if !params.is_empty() {
        if let Some(big_endian) = byte_order(codegen, params) {
            return write_bytes_to_tensor(
                codegen,
                BytesTensorInput {
                    source,
                    source_type,
                    element: *element,
                    shape: *shape,
                    big_endian,
                    recovery: recovery.as_deref(),
                },
                writer,
            );
        }
        return Ok(false);
    }
    let bounded_numeric = source.ty.is_some_and(|source_ty| {
        radix_hir::list_tensor::resolve_bounded_lista_padded_shape(
            source_ty,
            *target,
            codegen.types,
        )
        .is_some()
            || (radix_hir::list_tensor::padded_literal_facts(source_ty, *target, codegen.types)
                .is_some()
                && radix_hir::list_tensor::flat_literal_adopts_tensor_element(
                    source,
                    *target,
                    codegen.types,
                ))
    });
    if bounded_numeric {
        writer.write("_FaberTensor.fromBounded(");
        generate_expr(codegen, source, writer)?;
        writer.write(", ");
        write_shape_literal(codegen, *shape, writer)?;
        writer.write(", lambda value: value, ");
        if let Some(fill) = recovery {
            generate_expr(codegen, fill, writer)?;
        } else if matches!(
            crate::arith::peel_type(codegen, *element),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(..)
        ) {
            writer.write("0.0");
        } else {
            writer.write("0");
        }
        writer.write(", None, ");
        if let Some(policy) = crate::store::tensor_store_policy(codegen, *element) {
            writer.write(&policy);
        } else {
            writer.write("None");
        }
        writer.write(")");
        return Ok(true);
    }
    let source_kind = match source_type {
        Some(Type::Tensor(..)) => "flatten()",
        Some(Type::Matrix(..) | Type::Vector(..)) => "",
        Some(Type::Array(_) | Type::BoundedArray { .. }) => "",
        _ => return Ok(false),
    };
    writer.write("_FaberTensor.from_array(");
    generate_expr(codegen, source, writer)?;
    if !source_kind.is_empty() {
        writer.write(".");
        writer.write(source_kind);
    }
    writer.write(", ");
    write_shape_literal(codegen, *shape, writer)?;
    writer.write(", ");
    if let Some(policy) = crate::store::tensor_store_policy(codegen, *element) {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    if let Some(fallback) = recovery {
        writer.write(", lambda: ");
        generate_expr(codegen, fallback, writer)?;
    }
    writer.write(")");
    Ok(true)
}

fn write_tensor_to_register(
    codegen: &PythonCodegen<'_>,
    source: &radix_hir::HirExpression,
    source_type: Option<&Type>,
    target_type: &Type,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(Type::Tensor(source_element, source_shape)) = source_type else {
        return Ok(false);
    };
    let Some(source_shape) = literal_shape(codegen, *source_shape) else {
        return Ok(false);
    };
    match target_type {
        Type::Vector(target_element, width)
            if codegen.types.equals(*source_element, *target_element) =>
        {
            let IndexExpr::Literal(width) = codegen.types.get_index(*width) else {
                return Ok(false);
            };
            if source_shape.as_slice() != [*width] {
                return Ok(false);
            }
            writer.write("_faber_register_vector(_faber_tensor_flat(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!("), {width}, None, "));
            if let Some(policy) = crate::store::collection_store_policy(codegen, *target_element) {
                writer.write(&policy);
            } else {
                writer.write("None");
            }
            writer.write(")");
            Ok(true)
        }
        Type::Matrix(target_element, target_shape)
            if codegen.types.equals(*source_element, *target_element) =>
        {
            let Some(target_shape) = literal_shape(codegen, *target_shape) else {
                return Ok(false);
            };
            let [rows, columns] = target_shape.as_slice() else {
                return Ok(false);
            };
            if source_shape != target_shape {
                return Ok(false);
            }
            writer.write("_faber_register_matrix(_faber_tensor_flat(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!("), {rows}, {columns}, None, "));
            if let Some(policy) = crate::store::collection_store_policy(codegen, *target_element) {
                writer.write(&policy);
            } else {
                writer.write("None");
            }
            writer.write(")");
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn literal_shape(codegen: &PythonCodegen<'_>, shape: radix_types::IndexId) -> Option<Vec<u64>> {
    let IndexExpr::Tuple(axes) = codegen.types.get_index(shape) else {
        return None;
    };
    axes.iter()
        .map(|axis| match codegen.types.get_index(*axis) {
            IndexExpr::Literal(value) => Some(*value),
            _ => None,
        })
        .collect()
}

fn byte_order(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<bool> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "le" => Some(false),
            "be" => Some(true),
            _ => None,
        })
}

fn byte_source(codegen: &PythonCodegen<'_>, source_type: Option<&Type>) -> bool {
    match source_type {
        Some(Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }) => true,
        Some(Type::Array(element) | Type::BoundedArray { element, .. }) => matches!(
            crate::arith::peel_type(codegen, *element),
            Type::Bits(radix_types::BitsWidth::B8)
        ),
        _ => false,
    }
}

fn bytes_tensor_getter(codegen: &PythonCodegen<'_>, element: TypeId) -> Option<&'static str> {
    use radix_types::NumericWidth;

    match crate::arith::peel_type(codegen, element) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8) => Some("getInt8"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8) => Some("getUint8"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16) => Some("getInt16"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16) => Some("getUint16"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => Some("getInt32"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32) => Some("getUint32"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64) => Some("getInt64"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => Some("getUint64"),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some("getFloat32"),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some("getFloat64"),
        _ => None,
    }
}

struct BytesTensorInput<'a> {
    source: &'a HirExpression,
    source_type: Option<&'a Type>,
    element: TypeId,
    shape: radix_types::IndexId,
    big_endian: bool,
    recovery: Option<&'a HirExpression>,
}

fn write_bytes_to_tensor(
    codegen: &PythonCodegen<'_>,
    input: BytesTensorInput<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let BytesTensorInput {
        source,
        source_type,
        element,
        shape,
        big_endian,
        recovery,
    } = input;
    if !byte_source(codegen, source_type) {
        return Ok(false);
    }
    let Some(getter) = bytes_tensor_getter(codegen, element) else {
        return Ok(false);
    };
    writer.write("_FaberTensor.fromBytes(");
    generate_expr(codegen, source, writer)?;
    writer.write(", ");
    write_shape_literal(codegen, shape, writer)?;
    writer.write(&format!(
        ", \"{getter}\", {}",
        if big_endian { "False" } else { "True" }
    ));
    if let Some(recovery) = recovery {
        writer.write(", lambda: ");
        generate_expr(codegen, recovery, writer)?;
    }
    writer.write(")");
    Ok(true)
}

pub(crate) fn write_shape_literal(
    codegen: &PythonCodegen<'_>,
    shape: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<(), radix_codegen_shared::CodegenError> {
    if let IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) =
        codegen.types.get_index(shape)
        && codegen.is_list_binding(*binding)
    {
        writer.write(codegen.resolve_def(*binding)?);
        return Ok(());
    }
    let axes = match codegen.types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes.clone(),
        IndexExpr::Unspecified => {
            return Err(crate::error::unsupported(
                "type",
                "unspecified tensor shape",
            ));
        }
        _ => vec![shape],
    };
    writer.write("[");
    for (axis, dim) in axes.iter().enumerate() {
        if axis > 0 {
            writer.write(", ");
        }
        write_dimension(codegen, *dim, writer, 0)?;
    }
    writer.write("]");
    Ok(())
}

pub(crate) fn write_dimension(
    codegen: &PythonCodegen<'_>,
    dimension: radix_types::IndexId,
    writer: &mut CodeWriter,
    depth: usize,
) -> Result<(), radix_codegen_shared::CodegenError> {
    if depth > codegen.types.index_count() {
        return Err(crate::error::unsupported("type", "cyclic tensor shape"));
    }
    match codegen.types.get_index(dimension) {
        IndexExpr::Literal(value) => writer.write(&value.to_string()),
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
            writer.write(codegen.resolve_def(*binding)?);
        }
        IndexExpr::Affine { base, offset } => {
            writer.write("(");
            write_dimension(codegen, *base, writer, depth + 1)?;
            if *offset < 0 {
                writer.write(&format!(" - {}", offset.unsigned_abs()));
            } else if *offset > 0 {
                writer.write(&format!(" + {offset}"));
            }
            writer.write(")");
        }
        IndexExpr::Add { lhs, rhs } => {
            writer.write("(");
            write_dimension(codegen, *lhs, writer, depth + 1)?;
            writer.write(" + ");
            write_dimension(codegen, *rhs, writer, depth + 1)?;
            writer.write(")");
        }
        IndexExpr::Subtract { lhs, rhs } => {
            writer.write("(");
            write_dimension(codegen, *lhs, writer, depth + 1)?;
            writer.write(" - ");
            write_dimension(codegen, *rhs, writer, depth + 1)?;
            writer.write(")");
        }
        IndexExpr::Divide { numerator, divisor } => {
            writer.write("(");
            write_dimension(codegen, *numerator, writer, depth + 1)?;
            writer.write(&format!(" // {divisor})"));
        }
        _ => {
            return Err(crate::error::not_yet(
                "type",
                "tensor shape extent without a Python runtime value",
            ));
        }
    }
    Ok(())
}

pub(crate) fn write_empty(
    codegen: &PythonCodegen<'_>,
    element: TypeId,
    shape: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<(), radix_codegen_shared::CodegenError> {
    writer.write("_FaberTensor.empty(");
    write_shape_literal(codegen, shape, writer)?;
    if let Some(policy) = crate::store::tensor_store_policy(codegen, element) {
        writer.write(", ");
        writer.write(&policy);
    }
    writer.write(")");
    Ok(())
}

/// Write the contract data and helper only for modules whose HIR names a tensor.
pub(crate) fn write_helpers(writer: &mut CodeWriter, used: bool) {
    if !used {
        return;
    }
    let errors = [
        ("accipe", ERR_ACCIPE_INVALID_INDEX),
        ("broadcast_shape", ERR_BROADCAST_SHAPE),
        ("bounded_conversion", ERR_TENSOR_BOUNDED_CONVERSION),
        ("bytes_tensor_length", BYTES_TENSOR_LENGTH_MISMATCH),
        (
            "conversion_count_mismatch",
            ERR_TENSOR_CONVERSION_COUNT_MISMATCH,
        ),
        ("copy_into", ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH),
        ("crea_shape", ERR_CREA_INVALID_SHAPE),
        ("edge_not_shifted", ERR_TENSOR_EDGE_NOT_SHIFTED),
        ("edge_policy", ERR_TENSOR_EDGE_POLICY_INVALID),
        ("edge_rank", ERR_TENSOR_EDGE_RANK_MISMATCH),
        ("edge_read_only", ERR_TENSOR_EDGE_READ_ONLY),
        ("edge_unresolved", ERR_TENSOR_EDGE_UNRESOLVED_READ),
        ("element_count_overflow", ERR_ELEMENT_COUNT_OVERFLOW),
        ("forma_element_count", ERR_FORMA_ELEMENT_COUNT),
        ("forma_reshape", ERR_FORMA_RESHAPE_COUNT),
        ("gather_index", ERR_TENSOR_GATHER_INDEX_OUT_OF_RANGE),
        ("matmul_argument_rank", ERR_MATMUL_ARGUMENT_RANK),
        ("matmul_batch_dimension", ERR_MATMUL_BATCH_DIMENSION),
        ("matmul_inner_dimension", ERR_MATMUL_INNER_DIMENSION),
        ("matmul_receiver_rank", ERR_MATMUL_RECEIVER_RANK),
        ("materialize_unresolved", ERR_TENSOR_MATERIALIZE_UNRESOLVED),
        ("negative_dim", ERR_NEGATIVE_DIM),
        ("permute_axis_out_of_range", ERR_PERMUTE_AXIS_OUT_OF_RANGE),
        ("permute_duplicate_axis", ERR_PERMUTE_DUPLICATE_AXIS),
        ("permute_negative_axis", ERR_PERMUTE_NEGATIVE_AXIS),
        ("permute_rank", ERR_PERMUTE_RANK),
        ("ponde", ERR_PONDE_INVALID_INDEX),
        ("relu_element_type", ERR_TENSOR_RELU_ELEMENT_TYPE_MISMATCH),
        ("sectio", ERR_SECTIO_INVALID_SLICE_BOUNDS),
        ("softmax_empty", ERR_TENSOR_SOFTMAX_EMPTY),
        ("softmax_nonfinite", ERR_TENSOR_SOFTMAX_NONFINITE),
        ("transpose_rank", ERR_TRANSPOSE_RANK),
    ];
    writer.writeln("_FABER_TENSOR_ERRORS = {");
    writer.indent();
    for (name, text) in errors {
        writer.writeln(&format!(
            "{}: {},",
            crate::expr::python_string(name),
            crate::expr::python_string(text)
        ));
    }
    writer.dedent();
    writer.writeln("}");
    writer.newline();
    let runtime = RUNTIME.replace(
        "{trap_class}",
        &crate::trap::program_logic_class().to_string(),
    );
    for line in runtime.lines() {
        writer.writeln(line);
    }
    writer.newline();
}
