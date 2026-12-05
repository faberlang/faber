//! Construction and validation of the checked list mutation helpers.

use super::*;
use radix_mir::validate::{MirInterner, MirValidationContext, validate_program};

#[test]
fn checked_list_mutation_helpers_validate() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let list = types.array(int);
    let unit = types.primitive(Primitive::Void);
    let text = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    interner.intern("bounds");
    let mut builder = FunctionBuilder::new(&types);
    for insert in [true, false] {
        builder.push_list_mutation_helper(
            MirType::semantic(list),
            MirType::semantic(int),
            MirType::semantic(int),
            MirType::semantic(int),
            MirType::semantic(unit),
            MirType::semantic(text),
            Span::default(),
            insert,
        );
    }
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let program = MirProgram { functions: builder.synthetics.functions.clone() };
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    validate_program(&program, &context).expect("checked helpers validate");
    for function in &program.functions {
        assert_eq!(function.params[0].mode, MirParamMode::MutRef);
        let failure = function
            .blocks
            .iter()
            .find(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
            .unwrap();
        assert!(failure.statements.is_empty(), "failure must not mutate the list");
        assert!(
            function
                .blocks
                .iter()
                .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Branch { .. }))
                .count()
                >= 2
        );
    }
}
