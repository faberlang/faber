use super::shape_expr_uses_nil_carrier;
use crate::value::Value;
use radix_lexer::Symbol;
use radix_mir::MirShapeExpr;
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn shape_expr_uses_nil_carrier_handles_direct_and_nested_nil_carriers() {
    let outer_field = Symbol(1);
    let inner_field = Symbol(2);

    let direct_expr = MirShapeExpr::TensorAxis {
        argument: 0,
        axis: 0,
    };
    assert!(shape_expr_uses_nil_carrier(&direct_expr, &[Value::Nil]));
    assert!(!shape_expr_uses_nil_carrier(&direct_expr, &[Value::Int(4)]));

    let nested_expr = MirShapeExpr::TensorFieldAxis {
        argument: 0,
        fields: vec![outer_field, inner_field],
        axis: 0,
    };
    let mut map = handroll::FxHashMap::default();
    map.insert(outer_field, Value::Nil);
    let record = Value::Record(Rc::new(RefCell::new(map)), Rc::from([outer_field]));
    assert!(
        shape_expr_uses_nil_carrier(&nested_expr, &[record]),
        "intermediate Nil field in TensorFieldAxis must count as a nil carrier"
    );
}
