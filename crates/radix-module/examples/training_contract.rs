//! Source-analysis consumer for the training structural-contract spike.
//!
//! The ordinary front end supplies all types, names and parameter identities. This
//! executable checks structural projection only: it does not run AD, an optimizer,
//! a fold or a device program. Generated scale inputs measure analysis and schema
//! construction separately from Cargo compilation.

use radix_module::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use radix_module::hir::HirItemKind;
use radix_types::record_projection::{FieldPath, ProjectionError, RecordLeafSchema};
use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, TypeId};
use std::fmt::Write;
use std::time::Instant;

fn main() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "corpus/device/training-static-facts/model.fab".to_owned());
    let source = std::fs::read_to_string(&path).map_err(|err| format!("{path}: {err}"))?;
    let session = Session::new(Config::default().with_dev_locale_root());
    check_fixture(&session, &path, &source)?;
    for count in [128, 1_024, 4_096] {
        check_scale(&session, count)?;
    }
    println!("{{\"status\":\"pass\",\"scope\":\"source-to-static-contract-only\",\"training_executed\":false}}");
    Ok(())
}

fn analyze(session: &Session, path: &str, source: &str) -> Result<AnalyzedModule, String> {
    analyze_source(session, path, source, AnalyzeRequest::default())
        .map_err(|diagnostics| format!("source analysis failed: {diagnostics:?}"))
}

fn parameter(unit: &AnalyzedModule, name: &str, index: usize) -> Result<(DefId, TypeId), String> {
    unit.hir
        .items
        .iter()
        .find_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            if unit.interner.resolve(function.name) != name {
                return None;
            }
            function
                .params
                .get(index)
                .map(|param| (param.def_id, param.ty))
        })
        .ok_or_else(|| format!("missing source parameter {name}[{index}]"))
}

fn field_path(unit: &AnalyzedModule, names: &[&str]) -> Result<FieldPath, String> {
    names
        .iter()
        .map(|name| {
            unit.interner
                .lookup(name)
                .ok_or_else(|| format!("missing source label {name}"))
        })
        .collect()
}

fn require(condition: bool, reason: &str) -> Result<(), String> {
    if condition { Ok(()) } else { Err(reason.to_owned()) }
}

fn checked<T>(result: Result<T, ProjectionError>) -> Result<T, String> {
    result.map_err(|err| format!("unexpected contract refusal: {err:?}"))
}

#[derive(Debug)]
enum Mismatch {
    Shape,
    Element,
    Missing,
    Extra,
}

fn check_fixture(session: &Session, path: &str, source: &str) -> Result<(), String> {
    let start = Instant::now();
    let mut unit = analyze(session, path, source)?;
    let analysis_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let (root, model_ty) = parameter(&unit, "inspect", 0)?;
    let (other_root, other_ty) = parameter(&unit, "inspect", 1)?;
    let schema = checked(RecordLeafSchema::extract(root, model_ty, &unit.types, &unit.interner))?;
    let other = checked(RecordLeafSchema::extract(other_root, other_ty, &unit.types, &unit.interner))?;
    require(schema.leaves().len() == 5, "expected four tensor leaves and scalar metadata")?;
    require(unit.types.equals(model_ty, other_ty), "fixture must have equal model types")?;
    require(
        other.leaves().len() == schema.leaves().len(),
        "equal model types must produce the same number of leaves",
    )?;
    require(
        schema
            .leaves()
            .iter()
            .zip(other.leaves())
            .all(|(a, b)| a.key != b.key),
        "equal types must not merge independent parameter identities",
    )?;
    let selectors = [field_path(&unit, &["encoder"])?, field_path(&unit, &["head", "w"])?];
    let selected = checked(schema.select(&selectors, &unit.types))?;
    require(
        selected.leaves().len() == 3,
        "selected projection must omit frozen and metadata",
    )?;
    let projected = checked(selected.project(&mut unit.types))?;
    let (_, expected) = parameter(&unit, "expected", 0)?;
    require(
        unit.types.equals(projected, expected),
        "projection disagrees with source-declared gradient record",
    )?;
    let wide = unit
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F64);
    let moments = checked(selected.map_elements(&mut unit.types, |_| wide))?;
    let (_, expected_moments) = parameter(&unit, "expected", 1)?;
    require(
        unit.types.equals(moments, expected_moments),
        "moment dtype mapping disagrees with source",
    )?;
    checked(selected.validate_counterpart(expected_moments, &unit.types, &unit.interner, |_| wide))?;
    check_rejections(&mut unit, &schema, &selected, wide)?;
    check_symbolic(&mut unit, wide)?;
    println!(
        "{{\"case\":\"source-model\",\"schema_leaves\":5,\"selected_tensors\":3,\"independent_roots\":2,\"analysis_ms\":{analysis_ms:.3},\"status\":\"pass\"}}"
    );
    Ok(())
}

fn check_rejections(
    unit: &mut AnalyzedModule,
    schema: &RecordLeafSchema,
    selected: &radix_types::record_projection::RecordProjection,
    wide: TypeId,
) -> Result<(), String> {
    let unknown = vec![unit.interner.intern("absent_field")];
    require(
        matches!(schema.select(&[unknown], &unit.types), Err(ProjectionError::UnknownPath { .. })),
        "unknown selector was not refused",
    )?;
    let metadata = field_path(unit, &["step"])?;
    require(
        matches!(
            schema.select(&[metadata], &unit.types),
            Err(ProjectionError::NonDifferentiable { .. })
        ),
        "scalar metadata selector was not refused",
    )?;
    let encoder = field_path(unit, &["encoder"])?;
    let weight = field_path(unit, &["encoder", "w"])?;
    require(
        matches!(
            schema.select(&[encoder, weight], &unit.types),
            Err(ProjectionError::Overlap { .. })
        ),
        "overlapping selectors were not refused",
    )?;
    let encoder = field_path(unit, &["encoder"])?;
    require(
        matches!(
            schema.select(&[encoder.clone(), encoder], &unit.types),
            Err(ProjectionError::Overlap { .. })
        ),
        "repeated selector was not refused",
    )?;
    for (index, expected_kind) in [
        (2, Mismatch::Shape),
        (3, Mismatch::Element),
        (4, Mismatch::Missing),
        (5, Mismatch::Extra),
    ] {
        let (_, counterpart) = parameter(unit, "expected", index)?;
        let result = selected.validate_counterpart(counterpart, &unit.types, &unit.interner, |_| wide);
        let correct = match expected_kind {
            Mismatch::Shape => matches!(result, Err(ProjectionError::ShapeMismatch { .. })),
            Mismatch::Element => matches!(result, Err(ProjectionError::ElementMismatch { .. })),
            Mismatch::Missing => matches!(result, Err(ProjectionError::MissingLeaf { .. })),
            Mismatch::Extra => matches!(result, Err(ProjectionError::ExtraLeaf { .. })),
        };
        require(correct, &format!("wrong {expected_kind:?} counterpart refusal"))?;
    }
    let empty = checked(schema.select(&[], &unit.types))?;
    require(empty.leaves().is_empty(), "empty selection must not request gradients")?;
    println!("{{\"case\":\"typed-refusals\",\"checks\":9,\"status\":\"pass\"}}");
    Ok(())
}

fn check_symbolic(unit: &mut AnalyzedModule, wide: TypeId) -> Result<(), String> {
    let (root, model) = parameter(unit, "symbolic", 0)?;
    let schema = checked(RecordLeafSchema::extract(root, model, &unit.types, &unit.interner))?;
    let path = field_path(unit, &["block"])?;
    let selected = checked(schema.select(&[path], &unit.types))?;
    let (_, counterpart) = parameter(unit, "symbolic", 1)?;
    checked(selected.validate_counterpart(counterpart, &unit.types, &unit.interner, |_| wide))?;
    let (_, wrong_shape) = parameter(unit, "symbolic", 2)?;
    require(
        matches!(
            selected.validate_counterpart(wrong_shape, &unit.types, &unit.interner, |_| wide),
            Err(ProjectionError::ShapeMismatch { .. })
        ),
        "symbolic dimension mismatch was not refused",
    )?;
    let carries_symbol = selected
        .leaves()
        .iter()
        .filter_map(|leaf| leaf.tensor)
        .any(|tensor| {
            let IndexExpr::Tuple(axes) = unit.types.get_index(tensor.shape) else {
                return false;
            };
            axes.iter()
                .any(|axis| matches!(unit.types.get_index(*axis), IndexExpr::Param(_)))
        });
    require(carries_symbol, "source size parameter must remain symbolic")?;
    let mapped = checked(selected.map_elements(&mut unit.types, |_| wide))?;
    checked(selected.validate_counterpart(mapped, &unit.types, &unit.interner, |_| wide))?;
    println!("{{\"case\":\"symbolic-shape\",\"selected_tensors\":2,\"status\":\"pass\"}}");
    Ok(())
}

fn check_scale(session: &Session, count: usize) -> Result<(), String> {
    let mut source = String::from("+++ toml\nlocale = \"en\"\n+++ faber\ntype Model = record<weights: record<");
    for index in 0..count {
        if index > 0 {
            source.push_str(", ");
        }
        write!(&mut source, "p{index:05}: record<w: tensor<f32, [2]>>").map_err(|err| err.to_string())?;
    }
    source.push_str(">, step: int>\nfn inspect(Model model) → signed { return model.step }\n");
    let start = Instant::now();
    let mut unit = analyze(session, "generated-training-scale.fab", &source)?;
    let analysis_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let (root, ty) = parameter(&unit, "inspect", 0)?;
    let wide = unit
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F64);
    let types_before = unit.types.type_count();
    let start = Instant::now();
    let schema = checked(RecordLeafSchema::extract(root, ty, &unit.types, &unit.interner))?;
    let path = field_path(&unit, &["weights"])?;
    let selected = checked(schema.select(&[path], &unit.types))?;
    let projected = checked(selected.map_elements(&mut unit.types, |_| wide))?;
    checked(selected.validate_counterpart(projected, &unit.types, &unit.interner, |_| wide))?;
    let query_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let added_types = unit.types.type_count() - types_before;
    require(selected.leaves().len() == count, "scale query lost parameter leaves")?;
    // Each source occurrence can retain its own shape handle, so the mapped
    // tensor and its enclosing one-field record can each add one arena node.
    require(
        added_types <= 2 * count + 8,
        "schema construction added superlinear arena entries",
    )?;
    println!(
        "{{\"case\":\"scale\",\"selected_tensors\":{count},\"source_bytes\":{},\"analysis_ms\":{analysis_ms:.3},\"query_ms\":{query_ms:.3},\"added_types\":{added_types},\"status\":\"pass\"}}",
        source.len()
    );
    Ok(())
}
