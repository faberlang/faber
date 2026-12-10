//! A CPU JIT regression for the enum-family member predicate: a direct fault-family
//! record is told apart from another family and from a non-family error record by
//! its definition identity, so a catch selects the matching arm or falls through.

use super::*;

/// Test double of a runtime record header: the construction name and variant posture
/// the emitted `RECORD_NEW` writes, read back by `RECORD_IS_NAMED`.
struct NamedRecord {
    name: String,
    variant: bool,
}

thread_local! {
    static RECORDS: std::cell::RefCell<Vec<Box<NamedRecord>>> = const { std::cell::RefCell::new(Vec::new()) };
}

unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}

unsafe extern "C" fn named_record_new(
    _arena: *mut std::ffi::c_void,
    name: *const u8,
    variant: i32,
) -> *mut std::ffi::c_void {
    let record = Box::new(NamedRecord {
        name: bare_int_read_text(name),
        variant: variant != 0,
    });
    let address = (&*record as *const NamedRecord).cast_mut().cast();
    RECORDS.with(|records| records.borrow_mut().push(record));
    address
}

unsafe extern "C" fn named_record_is(
    _arena: *const std::ffi::c_void,
    record: *const std::ffi::c_void,
    name: *const u8,
    variant: i32,
) -> i8 {
    let Some(record) = (unsafe { record.cast::<NamedRecord>().as_ref() }) else {
        return 0;
    };
    let posture = record.variant == (variant != 0);
    i8::from(posture && record.name == bare_int_read_text(name))
}

/// The `IndexFault` family, a second family, and a non-family error record.
struct Members {
    index_fault: radix_hir::DefId,
    negative_index: radix_hir::DefId,
    other_fault: radix_hir::DefId,
    other_case: radix_hir::DefId,
    plain: radix_hir::DefId,
}

/// Build the entry for `subject`: it constructs the record, then asks in turn whether the
/// value is an `IndexFault`, the other family, or the plain record, and returns `1`, `2`,
/// `3` for the first arm that holds and `0` when none does.
fn membership_image(members: &Members, subject: MirAggregateKind, subject_ty: MirType) -> [i64; 2] {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let index_fault = MirType::semantic(types.intern(radix_types::Type::Enum(members.index_fault)));
    let other_fault = MirType::semantic(types.intern(radix_types::Type::Enum(members.other_fault)));
    let plain = MirType::semantic(types.intern(radix_types::Type::Struct(members.plain)));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();
    let check = |id: u32, ty: &MirType| -> MirStatement {
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(id))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                        positive: true,
                        ty: ty.clone(),
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: bool_ty.clone(),
                },
            },
            span,
        }
    };
    let branch = |condition: u32, then_block: u32, else_block: u32| -> MirTerminator {
        MirTerminator {
            kind: MirTerminatorKind::Branch {
                condition: MirOperand::Place(MirPlace::local(MirLocalId(condition))),
                then_block: MirBlockId(then_block),
                else_block: MirBlockId(else_block),
            },
            span,
        }
    };
    let returns = |value: i64| -> MirTerminator {
        MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(value)))),
            span,
        }
    };
    let block = |id: u32, statements: Vec<MirStatement>, terminator: MirTerminator| -> MirBlock {
        MirBlock {
            id: MirBlockId(id),
            statements,
            terminator,
            span,
        }
    };
    let empty = Vec::new();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                integer_local(0, subject_ty.clone()),
                integer_local(1, bool_ty.clone()),
                integer_local(2, bool_ty.clone()),
                integer_local(3, bool_ty.clone()),
            ],
            temps: Vec::new(),
            blocks: vec![
                block(
                    0,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(0)),
                                aggregate: MirAggregate {
                                    kind: subject,
                                    ty: subject_ty.clone(),
                                    fields: MirAggregateFields::Named(Vec::new()),
                                },
                            },
                            span,
                        },
                        check(1, &index_fault),
                        check(2, &other_fault),
                        check(3, &plain),
                    ],
                    branch(1, 1, 2),
                ),
                block(1, empty.clone(), returns(1)),
                block(2, empty.clone(), branch(2, 3, 4)),
                block(3, empty.clone(), returns(2)),
                block(4, empty.clone(), branch(3, 5, 6)),
                block(5, empty.clone(), returns(3)),
                block(6, empty, returns(0)),
            ],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let mut structs = crate::StructMeta::default();
    for (def, name) in [
        (members.negative_index, "NegativeIndex"),
        (members.other_case, "OtherCase"),
        (members.plain, "PlainError"),
    ] {
        structs.order.insert(def, Vec::new());
        structs.names.insert(def, name.to_owned());
    }
    structs
        .enum_variants
        .insert(members.index_fault, vec![members.negative_index]);
    structs
        .enum_variants
        .insert(members.other_fault, vec![members.other_case]);
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
        ),
        (crate::abi::RECORD_NEW.name, named_record_new as *const u8),
        (
            crate::abi::RECORD_IS_NAMED.name,
            named_record_is as *const u8,
        ),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("a mixed family membership image lowers");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the callbacks only touch records this test allocated; `cell` holds the entry word.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn mixed_family_membership_selects_the_family_and_rejects_another() {
    let members = Members {
        index_fault: radix_hir::DefId(21),
        negative_index: radix_hir::DefId(22),
        other_fault: radix_hir::DefId(23),
        other_case: radix_hir::DefId(24),
        plain: radix_hir::DefId(25),
    };
    let cell = |kind, def| {
        let mut types = TypeTable::new();
        let ty = match kind {
            MirAggregateKind::EnumVariant(_) => {
                MirType::semantic(types.intern(radix_types::Type::Enum(def)))
            }
            _ => MirType::semantic(types.intern(radix_types::Type::Struct(def))),
        };
        membership_image(&members, kind, ty)
    };
    assert_eq!(
        cell(
            MirAggregateKind::EnumVariant(members.negative_index),
            members.index_fault
        ),
        [crate::abi::TAG_INT, 1],
        "an IndexFault variant satisfies the IndexFault arm"
    );
    assert_eq!(
        cell(
            MirAggregateKind::EnumVariant(members.other_case),
            members.other_fault
        ),
        [crate::abi::TAG_INT, 2],
        "another family fails the IndexFault arm and matches its own"
    );
    assert_eq!(
        cell(MirAggregateKind::Struct(members.plain), members.plain),
        [crate::abi::TAG_INT, 3],
        "a non-family record falls past both families to its own arm"
    );
}
