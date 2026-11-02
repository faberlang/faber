//! SCRFRAME (F-70): a received `scrinium` carries every declared field, on
//! both the `accipe` and the `cursor` path.

use super::*;
use crate::cursor::GeneratorCursor;
use crate::host::BufferHost;
use crate::sermo::SermoValue;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{MirProgram, MirType, MirValidationContext};
use radix_types::{Primitive, Type, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

const FRAME: DefId = DefId(1);
const STATUS: DefId = DefId(2);
const FIELDS: [&str; 8] = [
    "id",
    "parent_id",
    "call",
    "status",
    "data",
    "created_ms",
    "from",
    "trace",
];

struct Fixture {
    types: TypeTable,
    interner: Interner,
    program: MirProgram,
    context_fields: FxHashMap<Symbol, MirType>,
    variants: Vec<DefId>,
}

fn fixture() -> Fixture {
    let mut types = TypeTable::default();
    let mut interner = Interner::new();
    let status_ty = types.intern(Type::Enum(STATUS));
    let mut context_fields = FxHashMap::default();
    for name in FIELDS {
        context_fields.insert(interner.intern(name), MirType::semantic(status_ty));
    }
    Fixture {
        types,
        interner,
        program: MirProgram::new(),
        context_fields,
        variants: (10..17).map(DefId).collect(),
    }
}

fn field(frame: &Value, interner: &Interner, name: &str) -> Value {
    let Value::Struct(def, fields) = frame else {
        panic!("received frame is not a struct: {frame:?}");
    };
    assert_eq!(*def, FRAME);
    let fields = fields.borrow();
    assert_eq!(fields.len(), FIELDS.len(), "frame is missing fields");
    let symbol = fields
        .keys()
        .find(|symbol| interner.resolve(**symbol) == name)
        .unwrap_or_else(|| panic!("frame has no `{name}` field"));
    fields[symbol].clone()
}

fn assert_full_echo_frame(frame: &Value, fixture: &Fixture) {
    let get = |name| field(frame, &fixture.interner, name);
    assert_eq!(get("data"), Value::Str("salve".into()));
    assert_eq!(get("call"), Value::Str("runtime:echo".into()));
    assert_eq!(get("parent_id"), Value::Str("1".into()));
    let Value::EnumVariant(item, _) = get("status") else {
        panic!("status is not an enum variant");
    };
    assert_eq!(item, fixture.variants[1]);
    for absent in ["id", "created_ms", "from", "trace"] {
        assert_eq!(get(absent), Value::Nil, "{absent}");
    }
}

fn open_echo<H: Host + ?Sized>(runner: &mut Runner<'_, H>) -> Rc<RefCell<SermoValue>> {
    let Value::Sermo(sermo) = runner
        .sermo_open("runtime:echo".to_owned(), Span::default())
        .expect("open echo")
    else {
        panic!("sermo_open did not return a sermo");
    };
    runner
        .sermo_set_opener(&sermo, Value::Str("salve".into()), Span::default())
        .expect("set opener");
    sermo
}

macro_rules! runner_over {
    ($fixture:ident, $runner:ident) => {
        let mut context = MirValidationContext::new(&$fixture.types);
        context
            .struct_fields
            .insert(FRAME, $fixture.context_fields.clone());
        context
            .enum_variants
            .insert(STATUS, $fixture.variants.clone());
        let mut host = BufferHost::default();
        let mut $runner = Runner::new(
            &$fixture.program,
            &context,
            &$fixture.types,
            &$fixture.interner,
            &mut host,
        );
    };
}

#[test]
fn accipe_frame_carries_every_scrinium_field() {
    let fixture = fixture();
    runner_over!(fixture, runner);
    let sermo = open_echo(&mut runner);
    let frame = runner
        .sermo_receive(FRAME, &sermo, Span::default())
        .expect("accipe");
    assert_full_echo_frame(&frame, &fixture);
}

#[test]
fn cursor_frames_carry_every_scrinium_field() {
    let fixture = fixture();
    runner_over!(fixture, runner);
    let sermo = open_echo(&mut runner);
    let cursor = GeneratorCursor::sermo(sermo, FRAME);
    let frames = runner
        .cursor_collect(&cursor, Span::default())
        .expect("cursor");
    assert_eq!(frames.len(), 1);
    assert_full_echo_frame(&frames[0], &fixture);
}

#[test]
fn sermo_materialization_failure_carries_fault_args() {
    const ROUTE: &str = "solum:lege";
    const PATH: &str = "/nonexistent/radix-error-channel/x";

    let fixture = fixture();
    runner_over!(fixture, runner);
    let Value::Sermo(sermo) = runner
        .sermo_open(ROUTE.to_owned(), Span::default())
        .expect("open leaf route")
    else {
        panic!("sermo_open did not return a sermo");
    };
    runner
        .sermo_set_opener(&sermo, Value::Str(PATH.to_owned().into()), Span::default())
        .expect("set opener");
    let error = runner
        .sermo_first_item(&sermo, Span::default())
        .expect_err("a failed leaf reply must raise");

    // WHY: the leaf failure crosses as a kind/path record, so the conversion
    // diagnostic joins those facts as its message and carries them as
    // structured args. No platform text is asserted because none crosses;
    // comparing the whole error against the same constructor pins code,
    // issue, args, message and span together.
    let want = RunnerError {
        message: format!("NotFound {PATH}"),
        args: vec![
            (
                "detail".to_owned(),
                "sermo reply conversion failed".to_owned(),
            ),
            ("fault_kind".to_owned(), "NotFound".to_owned()),
            ("fault_path".to_owned(), PATH.to_owned()),
        ],
        ..RunnerError::conversion(Span::default(), "sermo reply conversion failed")
    };
    assert_eq!(error, want);
    assert_eq!(error.issue, "runner_sermo_reply_conversion_failed");
    assert!(
        error
            .args
            .contains(&("fault_kind".to_owned(), "NotFound".to_owned()))
    );
    assert!(
        error
            .args
            .contains(&("fault_path".to_owned(), PATH.to_owned()))
    );
}

#[test]
fn database_fault_args_reconstruct_complete_dynamic_record() {
    let mut fields = FxHashMap::default();
    fields.insert(
        MapKey::Str("kind".to_owned()),
        Value::Str("Constraint".into()),
    );
    fields.insert(
        MapKey::Str("operation".to_owned()),
        Value::Str("db:execute".into()),
    );
    fields.insert(
        MapKey::Str("source".to_owned()),
        Value::Str("fixture".into()),
    );
    fields.insert(MapKey::Str("row".to_owned()), Value::Int(7));
    fields.insert(MapKey::Str("primary_code".to_owned()), Value::Int(19));
    fields.insert(
        MapKey::Str("column".to_owned()),
        Value::Str(String::new().into()),
    );
    fields.insert(MapKey::Str("extended_code".to_owned()), Value::Int(2067));
    fields.insert(
        MapKey::Str("message".to_owned()),
        Value::Str("constraint failed".into()),
    );
    let facts = crate::sermo::database_error_facts(&Value::Map(Rc::new(RefCell::new(fields))))
        .expect("database fault record");
    let value = crate::failure_channel_value(
        &Primitive::Valor,
        None,
        Some(facts),
        "database failure".to_owned(),
    );
    let Value::Map(value) = value else {
        panic!("database alternate must be a map");
    };
    let value = value.borrow();
    assert_eq!(
        value.get(&MapKey::Str("primary_code".to_owned())),
        Some(&Value::Int(19))
    );
    assert_eq!(
        value.get(&MapKey::Str("extended_code".to_owned())),
        Some(&Value::Int(2067))
    );
    assert_eq!(
        value.get(&MapKey::Str("row".to_owned())),
        Some(&Value::Int(7))
    );
    assert_eq!(
        value.get(&MapKey::Str("operation".to_owned())),
        Some(&Value::Str("db:execute".into()))
    );
}

#[test]
fn failed_leaf_reply_carries_kind_and_path_facts() {
    const ROUTE: &str = "solum:lege";
    const PATH: &str = "/nonexistent/radix-error-channel/x";

    let fixture = fixture();
    runner_over!(fixture, runner);
    let Value::Sermo(sermo) = runner
        .sermo_open(ROUTE.to_owned(), Span::default())
        .expect("open leaf route")
    else {
        panic!("sermo_open did not return a sermo");
    };
    runner
        .sermo_set_opener(&sermo, Value::Str(PATH.to_owned().into()), Span::default())
        .expect("set opener");
    let error = runner
        .sermo_first_item(&sermo, Span::default())
        .expect_err("a failed leaf reply must raise");

    // The crossing record's kind and path survive as structured facts; the
    // diagnostic identity is the issue plus the conversion code, never
    // platform prose.
    assert_eq!(error.issue, "runner_sermo_reply_conversion_failed");
    assert_eq!(error.code, "runner_conversion");
    assert!(
        error
            .args
            .contains(&("fault_kind".to_owned(), "NotFound".to_owned()))
    );
    assert!(
        error
            .args
            .contains(&("fault_path".to_owned(), PATH.to_owned()))
    );
}

#[test]
fn database_fault_preserves_empty_strings_separately_from_null() {
    let facts = vec![
        ("kind".to_owned(), "Admission".to_owned()),
        ("operation".to_owned(), "db:next".to_owned()),
        ("column".to_owned(), String::new()),
    ];
    let value = crate::database_fault_value(&facts);
    let Value::Map(fields) = value else {
        panic!("expected fault map")
    };
    let fields = fields.borrow();
    assert_eq!(
        fields.get(&MapKey::Str("column".to_owned())),
        Some(&Value::Str(String::new().into()))
    );
    assert_eq!(
        fields.get(&MapKey::Str("row".to_owned())),
        Some(&Value::Nil)
    );
}
