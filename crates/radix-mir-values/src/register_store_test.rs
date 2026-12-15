//! Register-class values (vector, matrix) are stored by copy: two elements never share lanes.

use crate::dense::DenseStorage;
use crate::value::Value;
use std::cell::RefCell;
use std::rc::Rc;

fn vector(lanes: &[f64]) -> Value {
    Value::Vector(Rc::new(RefCell::new(
        lanes.iter().map(|lane| Value::Float(*lane)).collect(),
    )))
}

fn lane(value: &Value, at: usize) -> f64 {
    let Value::Vector(lanes) = value else {
        panic!("not a vector");
    };
    let Value::Float(lane) = lanes.borrow()[at] else {
        panic!("not a float lane");
    };
    lane
}

fn set_lane(value: &Value, at: usize, to: f64) {
    let Value::Vector(lanes) = value else {
        panic!("not a vector");
    };
    lanes.borrow_mut()[at] = Value::Float(to);
}

#[test]
fn storing_one_vector_into_two_elements_gives_independent_rows() {
    let one = vector(&[1.0, 2.0, 3.0, 4.0]);
    let mut storage = DenseStorage::Values(vec![Value::Nil, Value::Nil]);
    assert!(storage.set(0, &one));
    assert!(storage.set(1, &one));
    set_lane(&storage.get(0).unwrap(), 3, 9.0);
    assert_eq!(lane(&storage.get(0).unwrap(), 3), 9.0);
    assert_eq!(lane(&storage.get(1).unwrap(), 3), 4.0);
    assert_eq!(lane(&one, 3), 4.0);
}

#[test]
fn repeated_stores_give_each_element_its_own_lanes() {
    let one = vector(&[1.0, 2.0]);
    let rows = one.repeated_stores(2);
    set_lane(&rows[0], 1, 7.0);
    assert_eq!(lane(&rows[0], 1), 7.0);
    assert_eq!(lane(&rows[1], 1), 2.0);
    assert_eq!(lane(&one, 1), 2.0);
}
