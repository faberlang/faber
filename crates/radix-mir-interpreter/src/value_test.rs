//! Unit tests for runner value helpers (companion to `value.rs`).
// Test fixtures: exact float expectations and small, known-in-range numeric casts.
#![allow(
    clippy::cloned_ref_to_slice_refs,
    clippy::default_trait_access,
    clippy::useless_conversion,
    clippy::float_cmp
)]

use super::value::*;
use radix_lexer::Span;
use std::{cell::RefCell, rc::Rc};

fn field_map(
    pairs: &[(radix_lexer::Symbol, Value)],
) -> std::rc::Rc<std::cell::RefCell<handroll::FxHashMap<radix_lexer::Symbol, Value>>> {
    std::rc::Rc::new(std::cell::RefCell::new(pairs.iter().cloned().collect()))
}

/// Q-L3 (audit GAPS #13): an `intervallum` carries its bounds as a tuple-shaped
/// `Value::Tuple`, but its static type makes it print as the construction
/// literal — `2‥9` exclusive, `2…9` inclusive, a trailing step as ` per 2`.
#[test]
fn interval_displays_its_construction_literal() {
    let interner = radix_lexer::Interner::new();
    let empty = handroll::FxHashMap::default();
    let display = |value: &Value, order: FieldOrder<'_>| {
        value
            .display(&interner, order, Span::default())
            .expect("interval display")
    };
    let exclusive = Value::Tuple(vec![Value::Int(2), Value::Int(9), Value::Bool(false)]);
    assert_eq!(
        display(
            &exclusive,
            FieldOrder::new(&empty, &empty).with_interval(true)
        ),
        "2‥9"
    );
    let inclusive = Value::Tuple(vec![Value::Int(2), Value::Int(9), Value::Bool(true)]);
    assert_eq!(
        display(
            &inclusive,
            FieldOrder::new(&empty, &empty).with_interval(true)
        ),
        "2…9"
    );
    let empty_interval = Value::Tuple(vec![Value::Int(5), Value::Int(5), Value::Bool(false)]);
    assert_eq!(
        display(
            &empty_interval,
            FieldOrder::new(&empty, &empty).with_interval(true)
        ),
        "5‥5"
    );
    let stepped = Value::Tuple(vec![
        Value::Int(2),
        Value::Int(9),
        Value::Bool(false),
        Value::Int(2),
    ]);
    assert_eq!(
        display(
            &stepped,
            FieldOrder::new(&empty, &empty).with_interval(true)
        ),
        "2‥9 per 2"
    );
    // Without the declared-interval flag the carrier keeps its debug text.
    assert_eq!(
        display(&exclusive, FieldOrder::new(&empty, &empty)),
        format!("{exclusive:?}")
    );
}

// Storage identity for lexical teardown (`Value::shares_storage`): which carriers
// match by shared cell, how deep the walk reaches, that cyclic graphs terminate,
// and that containment matching is directional.

/// Shared list cell for storage-identity fixtures.
fn storage_list(values: Vec<Value>) -> Value {
    Value::Array(Rc::new(RefCell::new(values)))
}

/// Open `count` whole-view `runtime:echo` conversations on a minimal runner (the
/// fixture shape of `sermo_frame_test`): an empty program, context and host. The
/// returned handles outlive the runner; conversation slots are shared counters
/// designed for exactly that retention.
fn echo_conversations(count: usize) -> Vec<Value> {
    let types = radix_types::TypeTable::default();
    let interner = radix_lexer::Interner::new();
    let program = radix_mir::MirProgram::new();
    let context = radix_mir::MirValidationContext::new(&types);
    let mut host = crate::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    (0..count)
        .map(
            |_| match runner.sermo_open("runtime:echo".to_owned(), Span::default()) {
                Ok(Value::Conversation(sermo)) => Value::Conversation(sermo),
                other => panic!("sermo_open did not return a sermo: {other:?}"),
            },
        )
        .collect()
}

#[test]
fn shares_storage_matches_the_shared_outer_cell_per_carrier() {
    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("levis");

    let mut map = handroll::FxHashMap::default();
    map.insert(MapKey::UInt(1), Value::Int(1));
    let mut twin_map = handroll::FxHashMap::default();
    twin_map.insert(MapKey::UInt(1), Value::Int(1));
    let mut ledger = LedgerValue::new();
    ledger.insert(MapKey::UInt(1), Value::Int(1));
    let mut twin_ledger = LedgerValue::new();
    twin_ledger.insert(MapKey::UInt(1), Value::Int(1));

    let carriers = [
        (
            "array",
            storage_list(vec![Value::Int(1)]),
            storage_list(vec![Value::Int(1)]),
        ),
        (
            "vector",
            Value::Vector(Rc::new(RefCell::new(vec![Value::Int(1)]))),
            Value::Vector(Rc::new(RefCell::new(vec![Value::Int(1)]))),
        ),
        (
            "map",
            Value::Map(Rc::new(RefCell::new(map))),
            Value::Map(Rc::new(RefCell::new(twin_map))),
        ),
        (
            "ledger",
            Value::Ledger(Rc::new(RefCell::new(ledger))),
            Value::Ledger(Rc::new(RefCell::new(twin_ledger))),
        ),
        (
            "shared cell",
            Value::SharedCell(Rc::new(RefCell::new(Value::Int(1)))),
            Value::SharedCell(Rc::new(RefCell::new(Value::Int(1)))),
        ),
        (
            "class",
            Value::Struct(radix_hir::DefId(1), field_map(&[(name, Value::Int(1))])),
            Value::Struct(radix_hir::DefId(1), field_map(&[(name, Value::Int(1))])),
        ),
        (
            "record",
            Value::Record(field_map(&[(name, Value::Int(1))]), Rc::from([name])),
            Value::Record(field_map(&[(name, Value::Int(1))]), Rc::from([name])),
        ),
        (
            "variant",
            Value::EnumVariant(radix_hir::DefId(2), field_map(&[(name, Value::Int(1))])),
            Value::EnumVariant(radix_hir::DefId(2), field_map(&[(name, Value::Int(1))])),
        ),
        (
            "closure environment",
            Value::ClosureEnvironment(
                radix_mir::MirClosureEnvironmentId(7),
                field_map(&[(name, Value::Int(1))]),
            ),
            Value::ClosureEnvironment(
                radix_mir::MirClosureEnvironmentId(7),
                field_map(&[(name, Value::Int(1))]),
            ),
        ),
    ];
    for (label, carrier, twin) in &carriers {
        assert!(carrier.shares_storage(carrier), "{label} matches itself");
        assert!(
            carrier.shares_storage(&carrier.clone()),
            "{label} matches an alias of its own cell"
        );
        assert!(
            !carrier.shares_storage(twin),
            "{label} does not match an equal-content twin cell"
        );
        assert!(
            !twin.shares_storage(carrier),
            "{label} twin does not match its equal-content source"
        );
    }

    // Documented exclusions: these carriers never match by identity, even against
    // a clone of the very same allocation.
    let mut set = handroll::FxHashSet::default();
    set.insert(MapKey::UInt(1));
    for (label, carrier) in [
        (
            "tensor",
            Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
                vec![Value::Int(1)],
                vec![1],
            )))),
        ),
        (
            "matrix",
            Value::Matrix(Rc::new(RefCell::new(MatrixValue {
                rows: 1,
                columns: 1,
                data: vec![Value::Int(1)],
            }))),
        ),
        ("set", Value::Set(Rc::new(RefCell::new(set)))),
        ("tuple", Value::Tuple(vec![Value::Int(1)])),
        ("scalar", Value::Int(1)),
    ] {
        assert!(
            !carrier.shares_storage(&carrier.clone()),
            "{label} has no identity match"
        );
    }

    // Equal content under a different carrier is not shared storage either.
    let list = storage_list(vec![Value::Int(1)]);
    let register = Value::Vector(Rc::new(RefCell::new(vec![Value::Int(1)])));
    assert!(!list.shares_storage(&register));
    assert!(!register.shares_storage(&list));
}

#[test]
fn shares_storage_finds_a_nested_cell_through_every_descended_aggregate() {
    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("levis");
    let inner = storage_list(vec![Value::Int(1)]);
    let twin = storage_list(vec![Value::Int(1)]);

    let mut map = handroll::FxHashMap::default();
    map.insert(MapKey::UInt(1), inner.clone());
    let mut ledger = LedgerValue::new();
    ledger.insert(MapKey::UInt(1), inner.clone());
    let environment = Value::ClosureEnvironment(
        radix_mir::MirClosureEnvironmentId(3),
        field_map(&[(name, inner.clone())]),
    );

    let wrappers = [
        ("array element", storage_list(vec![inner.clone()])),
        (
            "vector element",
            Value::Vector(Rc::new(RefCell::new(vec![inner.clone()]))),
        ),
        (
            "tuple part",
            Value::Tuple(vec![Value::Int(0), inner.clone()]),
        ),
        (
            "class field",
            Value::Struct(radix_hir::DefId(1), field_map(&[(name, inner.clone())])),
        ),
        (
            "record field",
            Value::Record(field_map(&[(name, inner.clone())]), Rc::from([name])),
        ),
        (
            "variant field",
            Value::EnumVariant(radix_hir::DefId(2), field_map(&[(name, inner.clone())])),
        ),
        ("map value", Value::Map(Rc::new(RefCell::new(map)))),
        ("ledger value", Value::Ledger(Rc::new(RefCell::new(ledger)))),
        (
            "shared cell content",
            Value::SharedCell(Rc::new(RefCell::new(inner.clone()))),
        ),
        ("closure environment field", environment.clone()),
        (
            "closure capture",
            Value::Closure(
                radix_mir::MirFunctionId(1),
                radix_mir::MirClosureEnvironmentId(3),
                Box::new(environment.clone()),
            ),
        ),
    ];
    for (label, wrapper) in &wrappers {
        assert!(
            wrapper.shares_storage(&inner),
            "{label} reaches the nested cell"
        );
        assert!(
            !wrapper.shares_storage(&twin),
            "{label} does not match an equal-content twin"
        );
    }

    // Deep chains keep matching: list -> class field -> shared cell -> inner.
    let deep = storage_list(vec![Value::Struct(
        radix_hir::DefId(1),
        field_map(&[(
            name,
            Value::SharedCell(Rc::new(RefCell::new(inner.clone()))),
        )]),
    )]);
    assert!(deep.shares_storage(&inner));

    // Tensors are not descended, so a cell inside one is unreachable by design.
    let holding = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![inner.clone()],
        vec![1],
    ))));
    assert!(!holding.shares_storage(&inner));
}

#[test]
fn shares_storage_terminates_on_cyclic_graphs() {
    let outside = storage_list(vec![Value::Int(1)]);

    // A shared cell whose list points back at the cell itself.
    let cell = Rc::new(RefCell::new(Value::Unit));
    let cyclic = Value::SharedCell(Rc::clone(&cell));
    let target = storage_list(vec![Value::Int(2)]);
    *cell.borrow_mut() = storage_list(vec![cyclic.clone(), target.clone()]);
    assert!(
        !cyclic.shares_storage(&outside),
        "the cycle ends without a match instead of looping"
    );
    assert!(
        cyclic.shares_storage(&target),
        "the cycle still reaches a cell nested beside it"
    );

    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("levis");
    let other = interner.intern("alter");

    // A class instance stored in its own field list.
    let fields = Rc::new(RefCell::new(handroll::FxHashMap::default()));
    let self_referential = Value::Struct(radix_hir::DefId(1), Rc::clone(&fields));
    fields.borrow_mut().insert(name, self_referential.clone());
    assert!(!self_referential.shares_storage(&outside));
    let beside = storage_list(vec![Value::Int(3)]);
    fields.borrow_mut().insert(
        name,
        storage_list(vec![self_referential.clone(), beside.clone()]),
    );
    assert!(self_referential.shares_storage(&beside));

    // Two classes pointing at each other.
    let first_fields = Rc::new(RefCell::new(handroll::FxHashMap::default()));
    let second_fields = Rc::new(RefCell::new(handroll::FxHashMap::default()));
    let first = Value::Struct(radix_hir::DefId(1), Rc::clone(&first_fields));
    let second = Value::Struct(radix_hir::DefId(2), Rc::clone(&second_fields));
    first_fields.borrow_mut().insert(other, second.clone());
    second_fields.borrow_mut().insert(other, first.clone());
    let mutual_target = storage_list(vec![Value::Int(4)]);
    first_fields
        .borrow_mut()
        .insert(name, mutual_target.clone());
    assert!(!first.shares_storage(&outside));
    assert!(!second.shares_storage(&outside));
    assert!(first.shares_storage(&mutual_target));
}

#[test]
fn shares_storage_walks_only_self_so_containment_is_directional() {
    let inner = storage_list(vec![Value::Int(1)]);
    let outer = storage_list(vec![inner.clone()]);

    // WHY: `release_storage_slot` calls this with `self` as the released local
    // and `candidate` as an implicit-value cache entry; a match evicts the entry.
    // Only an entry whose root the released graph actually contains may match:
    // such entries are implicit copies of storage whose lexical lifetime just
    // ended. An entry that merely contains the released cell has its own root
    // behind a different, possibly still-live slot, and evicting it could turn a
    // later `MirOperand::Value` read of its value ID into an internal
    // "uninitialized value" error. The lease such a retained entry keeps is
    // bounded: `Frame::release_storage_reverse` clears the value cache before
    // releasing any slot, so no cache entry outlives its frame.
    assert!(
        outer.shares_storage(&inner),
        "a cached root nested in the released graph is evicted"
    );
    assert!(
        !inner.shares_storage(&outer),
        "a cache entry containing the released cell is kept"
    );
}

#[test]
fn sermo_shares_storage_compares_conversation_identity_across_view_handles() {
    let conversations = echo_conversations(2);
    let Value::Conversation(first) = &conversations[0] else {
        panic!("the first conversation must be a sermo");
    };
    let Value::Conversation(second) = &conversations[1] else {
        panic!("the second conversation must be a sermo");
    };

    // A view handle (`s.meus`/`s.tuus`) shares the underlying conversation, so
    // teardown sees one resource however many handles exist.
    let view = Value::Conversation(Rc::new(RefCell::new(
        first.borrow().with_view(crate::sermo::SermoView::Outbound),
    )));
    let whole = Value::Conversation(Rc::clone(first));
    assert!(whole.shares_storage(&view));
    assert!(view.shares_storage(&whole));

    // Two opens are two conversations, whatever their route.
    let other = Value::Conversation(Rc::clone(second));
    assert!(!whole.shares_storage(&other));
    assert!(!other.shares_storage(&whole));
    assert!(!view.shares_storage(&other));
}

#[test]
fn sermo_release_keeps_a_cached_aggregate_containing_the_released_conversation() {
    let conversations = echo_conversations(1);
    let Value::Conversation(handle) = &conversations[0] else {
        panic!("the conversation must be a sermo");
    };
    let bare = Value::Conversation(Rc::clone(handle));
    let cached_aggregate = storage_list(vec![bare.clone()]);

    // The probe for the directional case: the implicit-value cache holds an
    // aggregate whose element is the conversation handle. Releasing the bare
    // handle's local does not match that entry (only the released value is
    // walked), so the entry survives with its lease until the frame's value
    // cache clears. Safe by the direction argument in the test above; pinned
    // here so a future bidirectional change is a deliberate decision.
    assert!(!bare.shares_storage(&cached_aggregate));
    // Releasing the aggregate does match a cached bare handle inside it, so the
    // copy cannot keep the conversation open past lexical cleanup.
    assert!(cached_aggregate.shares_storage(&bare));
}

#[test]
#[ignore = "manual per-return storage teardown timing; measured on Apple M1 mini"]
fn storage_release_per_return_timing_m1_mini() {
    use std::hint::black_box;
    use std::time::Instant;

    const ITERATIONS: usize = 100_000;
    let mut interner = radix_lexer::Interner::new();
    let field = interner.intern("payload");
    let started = Instant::now();
    for _ in 0..ITERATIONS {
        let mut fields = handroll::FxHashMap::default();
        fields.insert(
            field,
            Value::Vector(Rc::new(RefCell::new(vec![Value::SharedCell(Rc::new(
                RefCell::new(Value::Int(7)),
            ))]))),
        );
        let returned = storage_list(vec![Value::Record(
            Rc::new(RefCell::new(fields)),
            Rc::from([]),
        )]);
        black_box(returned).release_storage();
    }
    let elapsed = started.elapsed();
    eprintln!(
        "Apple M1 mini storage return teardown: {ITERATIONS} iterations, {} ns/call",
        elapsed.as_nanos() / ITERATIONS as u128
    );
}

#[test]
fn ledger_take_values_drains_live_entries_and_resets_index() {
    let mut ledger = LedgerValue::new();
    ledger.insert(MapKey::UInt(1), Value::Int(11));
    ledger.insert(MapKey::UInt(2), Value::Int(22));
    ledger.remove(&MapKey::UInt(1));
    let values = ledger.take_values();
    assert_eq!(values, vec![Value::Int(22)]);
    assert_eq!(ledger.len(), 0);
    assert!(ledger.is_empty());
    assert!(ledger.get(&MapKey::UInt(2)).is_none());
}

#[test]
fn release_storage_drains_unique_nested_storage_but_preserves_shared_alias() {
    let shared = Rc::new(RefCell::new(vec![Value::Int(3)]));
    let shared_root = Rc::new(RefCell::new(vec![Value::Array(shared.clone())]));
    Value::Array(shared_root.clone()).release_storage();
    assert_eq!(shared_root.borrow().len(), 1);
    assert_eq!(shared.borrow().len(), 1);

    let unique_nested = Rc::new(RefCell::new(vec![Value::Int(5)]));
    let weak_nested = Rc::downgrade(&unique_nested);
    let unique_root = Value::Array(Rc::new(RefCell::new(vec![Value::Array(unique_nested)])));
    unique_root.release_storage();
    assert!(weak_nested.upgrade().is_none());
}

#[test]
fn release_storage_leaves_value_aliased_by_two_frames_intact() {
    let cell = Rc::new(RefCell::new(vec![Value::Int(9)]));
    let frame_one = Value::Array(cell.clone());
    let frame_two = Value::Array(cell.clone());
    frame_one.release_storage();
    assert_eq!(cell.borrow().as_slice(), &[Value::Int(9)]);
    assert_eq!(frame_two, Value::Array(cell));
}

#[test]
fn release_storage_releases_nested_unique_ledger_values() {
    let mut ledger = LedgerValue::new();
    let nested = Rc::new(RefCell::new(vec![Value::Int(4)]));
    let weak_nested = Rc::downgrade(&nested);
    ledger.insert(MapKey::UInt(1), Value::Array(nested));
    Value::Ledger(Rc::new(RefCell::new(ledger))).release_storage();
    assert!(weak_nested.upgrade().is_none());
}

/// A record's written display order is not part of its value: two records of
/// one type compare equal by field name and value even when written in
/// different order. A changed field value still differs.
#[test]
fn record_equality_ignores_written_field_order() {
    let (g, w) = (radix_lexer::Symbol(1), radix_lexer::Symbol(2));
    let one_way = Value::Record(
        field_map(&[(g, Value::Float(1.0)), (w, Value::Int(2))]),
        Rc::from([g, w]),
    );
    let other_way = Value::Record(
        field_map(&[(g, Value::Float(1.0)), (w, Value::Int(2))]),
        Rc::from([w, g]),
    );
    assert!(values_equal(&one_way, &other_way));

    let changed = Value::Record(
        field_map(&[(g, Value::Float(1.0)), (w, Value::Int(3))]),
        Rc::from([w, g]),
    );
    assert!(!values_equal(&one_way, &changed));
}

#[test]
fn sermo_send_delivers_on_runtime_echo_and_rejects_closed_send_half() {
    let types = radix_types::TypeTable::default();
    let interner = radix_lexer::Interner::new();
    let program = radix_mir::MirProgram::new();
    let context = radix_mir::MirValidationContext::new(&types);
    let mut host = crate::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);

    let Value::Conversation(sermo) = runner
        .sermo_open("runtime:echo".to_owned(), Span::default())
        .expect("open")
    else {
        panic!("expected conversation");
    };
    runner
        .sermo_set_opener(&sermo, Value::Str("salve".into()), Span::default())
        .expect("opener");
    let outbound = Rc::new(RefCell::new(
        sermo.borrow().with_view(crate::sermo::SermoView::Outbound),
    ));
    runner
        .sermo_send(&outbound, Value::Str("ping".into()), Span::default())
        .expect("send while open");
    assert_eq!(
        runner
            .sermo_finish(&outbound, Span::default())
            .expect("finish"),
        crate::sermo::SermoTerminal::Done
    );
    let err = runner
        .sermo_send(&outbound, Value::Str("late".into()), Span::default())
        .expect_err("send after finish must fail");
    assert_eq!(err.code, "runner_internal");

    let items = runner.sermo_items(&sermo, Span::default()).expect("items");
    assert_eq!(
        items,
        vec![Value::Str("salve".into()), Value::Str("ping".into())]
    );
}
