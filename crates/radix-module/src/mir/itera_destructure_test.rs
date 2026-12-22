//! DB-U4: itera destructuring follows binding-position MIR lowering.
//!
//! The semantic layer expands a pattern binder into ordinary locals before MIR
//! lowering. These tests pin that seam: the per-element projection shape is
//! the same as the corresponding binding-position shape.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::MirLoweringOptions;
use crate::mir::{
    MirConstant, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirValue, MirValueKind, lower_analyzed_unit,
};
use std::fmt::Write;

fn session() -> Session {
    Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    )
}

fn initializer_shape(source: &str, function_name: &str, names: &[&str]) -> Vec<String> {
    let unit = analyze_source(&session(), "itera-destructure.fab", source, AnalyzeRequest::default())
        .expect("fixture analyzes");
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("fixture lowers to MIR");
    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == function_name)
        })
        .unwrap_or_else(|| panic!("function {function_name} is present"));

    names
        .iter()
        .map(|name| {
            let local = function
                .locals
                .iter()
                .find(|local| {
                    local
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == *name)
                })
                .unwrap_or_else(|| panic!("local {name} is present"));
            let value = function
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .find_map(|statement| {
                    let crate::mir::MirStatementKind::Assign { place, value } = &statement.kind else {
                        return None;
                    };
                    if place.base == MirPlaceBase::Local(local.id) && place.projections.is_empty() {
                        Some(value)
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| panic!("local {name} receives a MIR initializer"));
            value_shape(value, &lowered.interner)
        })
        .collect()
}

fn value_shape(value: &MirValue, interner: &crate::lexer::Interner) -> String {
    match &value.kind {
        MirValueKind::Operand(operand) => operand_shape(operand, interner),
        other => format!("value:{other:?}"),
    }
}

fn operand_shape(operand: &MirOperand, interner: &crate::lexer::Interner) -> String {
    match operand {
        MirOperand::Place(place) => place_shape(place, interner),
        MirOperand::Constant(MirConstant::Int(value)) => format!("const-int:{value}"),
        MirOperand::Constant(constant) => format!("const:{constant:?}"),
        MirOperand::Temp(_) => "temp".to_owned(),
        MirOperand::Value(_) => "value".to_owned(),
    }
}

fn place_shape(place: &MirPlace, interner: &crate::lexer::Interner) -> String {
    let mut shape = match place.base {
        MirPlaceBase::Local(_) => "local".to_owned(),
        MirPlaceBase::Temp(_) => "temp".to_owned(),
    };
    for projection in &place.projections {
        match projection {
            MirProjection::Field(field) => {
                let _ = write!(shape, ".field({})", interner.resolve(*field));
            }
            MirProjection::Index(index) => {
                let _ = write!(shape, ".index({})", operand_shape(index, interner));
            }
            MirProjection::VariantField { field, .. } => {
                let _ = write!(shape, ".variant-field({})", interner.resolve(*field));
            }
            other => {
                let _ = write!(shape, ".projection({other:?})");
            }
        }
    }
    shape
}

#[test]
fn loop_binder_mir_matches_binding_position_for_each_pattern_form() {
    let cases = vec![
        (
            "array positional",
            r"
functio bind(lista<signatus> row) → vacuum {
    sit [a, b] ← row
    tacet
}
",
            r"
functio loopum(lista<lista<signatus>> rows) → vacuum {
    itera ex rows sit [a, b] {
        tacet
    }
}
",
            "bind",
            "loopum",
            vec!["a", "b"],
        ),
        (
            "object by-label",
            r"
genus Point {
    varia signatus x = 0
    varia signatus y = 0
}

functio bind(Point point) → vacuum {
    sit {x ut left, y} ← point
    tacet
}
",
            r"
genus Point {
    varia signatus x = 0
    varia signatus y = 0
}

functio loopum(lista<Point> points) → vacuum {
    itera ex points sit {x ut left, y} {
        tacet
    }
}
",
            "bind",
            "loopum",
            vec!["left", "y"],
        ),
        (
            "array rest",
            r"
functio bind(lista<signatus> row) → vacuum {
    sit [head, ceteri tail] ← row
    tacet
}
",
            r"
functio loopum(lista<lista<signatus>> rows) → vacuum {
    itera ex rows sit [head, ceteri tail] {
        tacet
    }
}
",
            "bind",
            "loopum",
            vec!["head", "tail"],
        ),
        (
            "array underscore",
            r"
functio bind(lista<signatus> row) → vacuum {
    sit [?, value] ← row
    tacet
}
",
            r"
functio loopum(lista<lista<signatus>> rows) → vacuum {
    itera ex rows sit [?, value] {
        tacet
    }
}
",
            "bind",
            "loopum",
            vec!["value"],
        ),
    ];

    for (label, binding_source, loop_source, binding_name, loop_name, names) in cases {
        let binding = initializer_shape(binding_source, binding_name, &names);
        let looping = initializer_shape(loop_source, loop_name, &names);
        assert_eq!(looping, binding, "{label} loop and binding MIR projection shapes differ");
    }
}
