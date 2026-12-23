//! The two Rust kernel reference cases observed failing with `E1765` at `898992279c` reach the
//! external `faber-emit-rust` plugin's input cleanly with their typed and shape facts intact.
//!
//! `--target rust` is served by the external `faber-emit-rust` plugin (`crates/radix-hir-rust`
//! is no longer in-tree): `faber emit -t rust <case>` prepares each case's canonical
//! `+++ sexp hir` document beside the norma library and hands it to the plugin, which decodes it
//! via `radix_hir_fhir::loaded::load_sexp`. These tests cover that in-tree boundary independently
//! for each of the two cases:
//! - `reference/kernel/bits-generic-kernel/bits-generic-kernel.fab`
//! - `reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab`

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirBinOp, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirReductionOp,
    HirTypeParamConstraint,
};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use radix_module::syntax::GenericParamKind;
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};
use radix_types::{
    BitsWidth, DefId, GenericWitness, IndexExpr, Primitive, RuntimeExtentId, Type, TypeTable,
};
use std::fs;
use std::path::PathBuf;

const BITS_GENERIC_KERNEL_CASE: &str = "kernel/bits-generic-kernel/bits-generic-kernel.fab";
const SIZE_GENERIC_AXIS_REDUCTION_CASE: &str =
    "kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab";

fn corpus_case(case: &str) -> (PathBuf, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference")
        .join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    (path, source)
}

fn rust_tier_config() -> Config {
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(library_home)
}

fn sexp_hir_section(document: &str) -> &str {
    let start = document
        .match_indices("+++ sexp hir")
        .map(|(offset, _)| offset)
        .find(|&offset| offset == 0 || document[..offset].ends_with('\n'))
        .unwrap_or_else(|| panic!("no `+++ sexp hir` section in:\n{document}"));
    let rest = &document[start..];
    let body = rest
        .strip_prefix("+++ sexp hir")
        .and_then(|after| after.find('\n').map(|newline| &after[newline + 1..]))
        .unwrap_or_else(|| panic!("no body under the `+++ sexp hir` header in:\n{rest}"));
    let end = body.find("\n+++ ").unwrap_or(body.len());
    &body[..end]
}

fn emit_and_load(case: &str) -> (String, radix_hir_fhir::loaded::LoadedUnit) {
    let (path, source) = corpus_case(case);
    let output = emit_portable_hir_document_with_host_float_widen(
        &rust_tier_config().without_locale_root(),
        &path.display().to_string(),
        &source,
        false,
    )
    .unwrap_or_else(|diagnostics| panic!("{case} must emit its HIR document, got {diagnostics:?}"));
    let deprecated: Vec<_> = output
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated))
        .collect();
    assert!(
        deprecated.is_empty(),
        "{case}: no deprecated `@ radix` advisory may remain, got {deprecated:?}"
    );
    assert!(
        !output.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                || diag.code == Some("E1765")
        }),
        "{case}: must not emit E1765 on the plugin HIR tier, got {:?}",
        output.diagnostics
    );
    assert!(
        !output.diagnostics.iter().any(Diagnostic::is_error),
        "{case}: no error diagnostic may remain, got {:?}",
        output.diagnostics
    );
    let unit =
        radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text)).unwrap_or_else(|error| {
            panic!("{case}: the plugin's loader must decode its document: {error:?}")
        });
    (output.text, unit)
}

struct ErrorTypeCounter<'a> {
    types: &'a TypeTable,
    error_typed: usize,
}

impl HirVisitor for ErrorTypeCounter<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty
            && matches!(self.types.get(ty), Type::Error)
        {
            self.error_typed += 1;
        }
        walk_expr(self, expr);
    }
}

struct GroupedReductionCollector {
    reductions: Vec<(HirReductionOp, Option<radix_types::TypeId>)>,
}

impl HirVisitor for GroupedReductionCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Reduction {
            op, group: Some(_), ..
        } = &expr.kind
        {
            self.reductions.push((*op, expr.ty));
        }
        walk_expr(self, expr);
    }
}

struct BitsKernelFacts<'a> {
    types: &'a TypeTable,
    bit_ops: Vec<HirBinOp>,
    wide_u64_adds: Vec<NumericWidth>,
}

impl HirVisitor for BitsKernelFacts<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(op, _, _) = &expr.kind {
            if matches!(op, HirBinOp::BitAnd | HirBinOp::BitXor | HirBinOp::BitOr) {
                self.bit_ops.push(*op);
            }
            if *op == HirBinOp::Add
                && let Some(width) = expr.ty.and_then(|ty| numerus_integer_width(self.types, ty))
                && matches!(width, NumericWidth::UnsignedBits(bits) if bits > 64)
            {
                self.wide_u64_adds.push(width);
            }
        }
        walk_expr(self, expr);
    }
}

fn find_kernel<'a>(
    unit: &'a radix_hir_fhir::loaded::LoadedUnit,
    name: &str,
) -> (DefId, &'a HirFunction) {
    unit.artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if unit.interner.resolve(func.name) == name => {
                Some((item.def_id, func.as_ref()))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected kernel `{name}` in decoded HIR"))
}

#[test]
fn bits_generic_kernel_reaches_rust_plugin_input_deterministically_without_e1765() {
    let (doc_first, unit) = emit_and_load(BITS_GENERIC_KERNEL_CASE);
    let (doc_second, _) = emit_and_load(BITS_GENERIC_KERNEL_CASE);
    assert_eq!(
        doc_first, doc_second,
        "{BITS_GENERIC_KERNEL_CASE}: repeated HIR emissions must be byte-for-byte deterministic"
    );

    let mut counter = ErrorTypeCounter {
        types: &unit.types,
        error_typed: 0,
    };
    counter.visit_program(&unit.artifact.hir);
    assert_eq!(
        counter.error_typed, 0,
        "{BITS_GENERIC_KERNEL_CASE}: decoded HIR must carry no error-typed expressions"
    );

    let (kernel_def, kernel) = find_kernel(&unit, "bit_mask");
    assert!(kernel.is_kernel, "bit_mask must retain is_kernel");
    assert_eq!(kernel.type_params.len(), 2, "bit_mask<bits B, size N>");
    assert_eq!(kernel.type_params[0].kind, GenericParamKind::Type);
    assert_eq!(
        kernel.type_params[0].constraint,
        HirTypeParamConstraint::Bits
    );
    assert_eq!(kernel.type_params[1].kind, GenericParamKind::Size);

    let bit_mask_calls: Vec<_> = unit
        .types
        .resolved_generic_calls
        .iter()
        .filter(|call| call.callee == Some(kernel_def))
        .collect();
    assert_eq!(
        bit_mask_calls.len(),
        2,
        "bit_mask must preserve both b32 and b64 generic call instantiations, got {bit_mask_calls:?}"
    );
    let instantiated_bits: Vec<BitsWidth> = bit_mask_calls
        .iter()
        .filter_map(|call| match call.bindings.first()?.witness {
            GenericWitness::Type(ty) => match unit.types.get(ty) {
                Type::Bits(width) => Some(*width),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        instantiated_bits,
        vec![BitsWidth::B32, BitsWidth::B64],
        "bit_mask instantiations must preserve b32 and b64 arguments"
    );

    let size_bindings = unit
        .shape_obligations
        .function_size_bindings
        .get(&kernel_def)
        .unwrap_or_else(|| panic!("bit_mask must carry function_size_bindings for N"));
    assert_eq!(
        size_bindings.len(),
        1,
        "bit_mask must carry runtime witness for size N, got {size_bindings:?}"
    );
    assert_eq!(
        size_bindings[0].parameter, 1,
        "size N is generic parameter ordinal 1"
    );
    assert!(
        matches!(
            unit.types.get_index(size_bindings[0].witness),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter: 1,
                axis: 0,
            })
        ),
        "expected parameter 1 (`x`) axis 0 witness for N, got {:?}",
        unit.types.get_index(size_bindings[0].witness)
    );

    let mut bits_facts = BitsKernelFacts {
        types: &unit.types,
        bit_ops: Vec::new(),
        wide_u64_adds: Vec::new(),
    };
    bits_facts.visit_program(&unit.artifact.hir);
    assert!(
        bits_facts.bit_ops.contains(&HirBinOp::BitAnd)
            && bits_facts.bit_ops.contains(&HirBinOp::BitXor)
            && bits_facts.bit_ops.contains(&HirBinOp::BitOr),
        "bit_mask must preserve its typed bitwise operations, got {:?}",
        bits_facts.bit_ops
    );
    assert!(
        !bits_facts.wide_u64_adds.is_empty(),
        "bits-generic-kernel must preserve its widened >64-bit u64 addition types"
    );

    assert!(
        unit.provider_units.contains_key("norma:console"),
        "{BITS_GENERIC_KERNEL_CASE}: must carry the norma:console provider unit"
    );
}

#[test]
fn size_generic_axis_reduction_reaches_rust_plugin_input_deterministically_without_e1765() {
    let (doc_first, unit) = emit_and_load(SIZE_GENERIC_AXIS_REDUCTION_CASE);
    let (doc_second, _) = emit_and_load(SIZE_GENERIC_AXIS_REDUCTION_CASE);
    assert_eq!(
        doc_first, doc_second,
        "{SIZE_GENERIC_AXIS_REDUCTION_CASE}: repeated HIR emissions must be byte-for-byte deterministic"
    );

    let mut counter = ErrorTypeCounter {
        types: &unit.types,
        error_typed: 0,
    };
    counter.visit_program(&unit.artifact.hir);
    assert_eq!(
        counter.error_typed, 0,
        "{SIZE_GENERIC_AXIS_REDUCTION_CASE}: decoded HIR must carry no error-typed expressions"
    );

    let expected_kernels = [
        ("row_sums", HirReductionOp::Sum, 0usize),
        ("col_sums", HirReductionOp::Sum, 1usize),
        ("row_maxs", HirReductionOp::Max, 0usize),
        ("col_mins", HirReductionOp::Min, 1usize),
    ];
    for (name, expected_op, expected_result_param_idx) in expected_kernels {
        let (def_id, func) = find_kernel(&unit, name);
        assert!(func.is_kernel, "{name} must retain is_kernel");
        assert_eq!(func.type_params.len(), 2, "{name}<size R, size C>");
        assert!(
            func.type_params
                .iter()
                .all(|param| param.kind == GenericParamKind::Size),
            "{name} generic params must both be Size"
        );

        let body = func.body.as_ref().expect("kernel body");
        let mut reductions = GroupedReductionCollector {
            reductions: Vec::new(),
        };
        reductions.visit_block(body);
        assert_eq!(
            reductions.reductions.len(),
            1,
            "{name} must preserve its grouped axis reduction"
        );
        let (op, result_ty) = reductions.reductions[0];
        assert_eq!(op, expected_op, "{name} reduction operator");
        let result_ty = result_ty.expect("reduction result type");
        match unit.types.get(result_ty) {
            Type::Tensor(elem, shape) => {
                assert!(
                    matches!(
                        unit.types.get(*elem),
                        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
                    ),
                    "{name}: expected f32 element type, got {:?}",
                    unit.types.get(*elem)
                );
                let expected_sym = func.type_params[expected_result_param_idx].name;
                let matches_symbolic_extent = match unit.types.get_index(*shape) {
                    IndexExpr::Tuple(dims) if dims.len() == 1 => matches!(
                        unit.types.get_index(dims[0]),
                        IndexExpr::Param(sym) if *sym == expected_sym
                    ),
                    IndexExpr::Param(sym) => *sym == expected_sym,
                    _ => false,
                };
                assert!(
                    matches_symbolic_extent,
                    "{name}: expected symbolic result shape [{}], got {:?}",
                    unit.interner.resolve(expected_sym),
                    unit.types.get_index(*shape)
                );
            }
            other => panic!("{name}: expected tensor result type, got {other:?}"),
        }

        let bindings = unit
            .shape_obligations
            .function_size_bindings
            .get(&def_id)
            .unwrap_or_else(|| panic!("{name}: missing function_size_bindings for R and C"));
        assert_eq!(
            bindings.len(),
            2,
            "{name}: must carry runtime witnesses for both R and C, got {bindings:?}"
        );
        for (expected_axis, binding) in bindings.iter().enumerate() {
            assert_eq!(
                binding.parameter as usize, expected_axis,
                "{name}: witness ordinal"
            );
            assert!(
                matches!(
                    unit.types.get_index(binding.witness),
                    IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter: 0, axis })
                        if *axis as usize == expected_axis
                ),
                "{name}: expected parameter 0 axis {expected_axis} witness, got {:?}",
                unit.types.get_index(binding.witness)
            );
        }
    }

    assert_eq!(
        unit.types.resolved_generic_calls.len(),
        5,
        "{SIZE_GENERIC_AXIS_REDUCTION_CASE}: all 5 size-generic kernel calls must be preserved, got {:?}",
        unit.types.resolved_generic_calls
    );
    assert!(
        unit.provider_units.contains_key("norma:console"),
        "{SIZE_GENERIC_AXIS_REDUCTION_CASE}: must carry the norma:console provider unit"
    );
}
