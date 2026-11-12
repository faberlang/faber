use super::*;
use radix_types::Primitive;

#[test]
fn clif_uses_its_map_carrier_for_ledgers() {
    let mut types = TypeTable::new();
    let key = types.primitive(Primitive::Textus);
    let value = types.primitive(Primitive::Numerus);
    types.intern(Type::Ledger(key, value));

    assert!(reject_ledger_type(&types, Target::MirClif).is_ok());
    assert!(reject_ledger_type(&types, Target::HirRust).is_err());
}
