//! Structural validation for AIR: binding order and single-assignment.
//!
//! Validates that every value reference has a preceding binding within the
//! same function. Owns no type checking, no data-flow analysis, and no
//! backward-pass semantics.

use crate::{AirBlock, AirExpr, AirFunction, AirProgram, AirValueId};
use handroll::FxHashSet;
use radix_lexer::Span;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirValidationError {
    pub message: String,
    pub issue: &'static str,
    pub span: Span,
}

/// Validate AIR value binding order and single-assignment structure.
///
/// # Errors
///
/// Returns [`AirValidationError`] values for duplicate bindings or references
/// to values used before they are bound.
pub fn validate_program(program: &AirProgram) -> Result<(), Vec<AirValidationError>> {
    let mut validator = AirValidator {
        errors: Vec::new(),
        bound_anywhere: FxHashSet::default(),
    };
    for function in &program.functions {
        validator.validate_function(function);
    }

    if validator.errors.is_empty() {
        Ok(())
    } else {
        Err(validator.errors)
    }
}

struct AirValidator {
    errors: Vec<AirValidationError>,
    bound_anywhere: FxHashSet<AirValueId>,
}

impl AirValidator {
    fn validate_function(&mut self, function: &AirFunction) {
        self.bound_anywhere.clear();
        let mut visible = FxHashSet::default();
        for param in &function.params {
            self.bind(param.value, param.span, "parameter");
            visible.insert(param.value);
        }
        self.validate_block(&function.body, &mut visible);
    }

    fn validate_block(&mut self, block: &AirBlock, visible: &mut FxHashSet<AirValueId>) {
        for binding in &block.bindings {
            self.validate_expr(&binding.expr, visible, binding.span);
            self.bind(binding.value, binding.span, "binding");
            visible.insert(binding.value);
        }
        if let Some(result) = block.result {
            self.require_visible(result, visible, block.span);
        }
    }

    fn validate_nested_block(&mut self, block: &AirBlock, visible: &FxHashSet<AirValueId>) {
        let mut nested_visible = visible.clone();
        self.validate_block(block, &mut nested_visible);
    }

    fn validate_expr(&mut self, expr: &AirExpr, visible: &FxHashSet<AirValueId>, span: Span) {
        match expr {
            AirExpr::Copy(value)
            | AirExpr::Unary { operand: value, .. }
            | AirExpr::Field { object: value, .. }
            | AirExpr::Materialize { value, .. } => {
                self.require_visible(*value, visible, span);
            }
            AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => {}
            AirExpr::Binary { lhs, rhs, .. }
            | AirExpr::Index {
                object: lhs,
                index: rhs,
            } => {
                self.require_visible(*lhs, visible, span);
                self.require_visible(*rhs, visible, span);
            }
            AirExpr::Range { start, end, step } => {
                self.require_visible(*start, visible, span);
                self.require_visible(*end, visible, span);
                if let Some(step) = step {
                    self.require_visible(*step, visible, span);
                }
            }
            AirExpr::Array(values)
            | AirExpr::Tuple(values)
            | AirExpr::Call { args: values, .. }
            | AirExpr::ScaledContraction { args: values, .. }
            | AirExpr::RoutedContraction { args: values, .. }
            | AirExpr::TensorOp { args: values, .. } => {
                for value in values {
                    self.require_visible(*value, visible, span);
                }
            }
            AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
                for field in fields {
                    self.require_visible(field.value, visible, span);
                }
            }
            AirExpr::Block(block) => self.validate_nested_block(block, visible),
            AirExpr::If {
                cond,
                then_block,
                else_block,
            } => {
                self.require_visible(*cond, visible, span);
                self.validate_nested_block(then_block, visible);
                if let Some(else_block) = else_block {
                    self.validate_nested_block(else_block, visible);
                }
            }
            AirExpr::Match { scrutinees, arms } => {
                for scrutinee in scrutinees {
                    self.require_visible(*scrutinee, visible, span);
                }
                for arm in arms {
                    self.validate_nested_block(&arm.body, visible);
                }
            }
        }
    }

    fn bind(&mut self, value: AirValueId, span: Span, kind: &str) {
        if !self.bound_anywhere.insert(value) {
            self.errors.push(AirValidationError {
                message: format!("duplicate AIR {kind} value a{}", value.0),
                issue: "air_duplicate_binding_value",
                span,
            });
        }
    }

    fn require_visible(&mut self, value: AirValueId, visible: &FxHashSet<AirValueId>, span: Span) {
        if !visible.contains(&value) {
            self.errors.push(AirValidationError {
                message: format!("AIR value a{} used before binding", value.0),
                issue: "air_used_before_binding",
                span,
            });
        }
    }
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod tests;
