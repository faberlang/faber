use super::*;
use crate::{CallableDisciplineKeyWire as Key, CallableDisciplineWire};

pub(in crate::sexp) fn encode_discipline(
    rows: &[CallableDisciplineWire],
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let rows = rows
        .iter()
        .map(|row| {
            let key = match row.key {
                Key::Function(id) => node("function", [encode_def_id(id)?]),
                Key::Method(owner, name) => node(
                    "method",
                    [encode_def_id(owner)?, encode_symbol(name, interner)],
                ),
                Key::InterfaceMethod(owner, name) => node(
                    "interface-method",
                    [encode_def_id(owner)?, encode_symbol(name, interner)],
                ),
                Key::Closure(id) => node("closure", [hir_id(id)]),
            };
            Ok(node(
                "row",
                [
                    key,
                    bool_atom(row.authored_pure),
                    bool_atom(row.authored_static),
                    bool_atom(row.settled_pure),
                    bool_atom(row.settled_static),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node("callable-discipline", rows))
}

pub(in crate::sexp) fn decode_discipline(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<CallableDisciplineWire>, HirArtifactError> {
    let (tag, rows) = index_tag(value)?;
    if tag != "callable-discipline" {
        return Err(invalid("expected callable-discipline node"));
    }
    rows.iter()
        .map(|row| {
            let args = children(row, "row", 5)?;
            let key = match index_tag(&args[0])? {
                ("function", [id]) => Key::Function(decode_def_id(id)?),
                ("method", [owner, name]) => {
                    Key::Method(decode_def_id(owner)?, decode_symbol(name, interner)?)
                }
                ("interface-method", [owner, name]) => {
                    Key::InterfaceMethod(decode_def_id(owner)?, decode_symbol(name, interner)?)
                }
                ("closure", [id]) => Key::Closure(read_hir_id(id)?),
                _ => return Err(invalid("expected callable discipline key")),
            };
            Ok(CallableDisciplineWire {
                key,
                authored_pure: read_bool(&args[1])?,
                authored_static: read_bool(&args[2])?,
                settled_pure: read_bool(&args[3])?,
                settled_static: read_bool(&args[4])?,
            })
        })
        .collect()
}
