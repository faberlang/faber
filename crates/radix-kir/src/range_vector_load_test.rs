//! Range facts for vector-load extracts and reassigned aliases.
use super::Facts;
use crate::ir::{Expr, Place, Stmt, VarId};
use crate::param::{Access, AlignFact, Param};
use crate::types::{AccessWidth, ElemType, ScalarType, Type};

#[test]
fn vector_load_extract_range_is_element_range_only_for_single_let() {
    let params = vec![Param::Buffer {
        name: "input".into(),
        elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
        access: Access::ReadWrite,
        align: AlignFact::Element,
    }];
    let load = Expr::Load {
        from: Place::Buffer {
            param: "input".into(),
            index: Box::new(crate::build::expr::lit_int(ScalarType::I64, 0)),
        },
        width: AccessWidth::W4,
        align: AlignFact::Element,
    };
    let extract = |lane| Expr::Extract {
        vector: Box::new(Expr::Var(VarId(0))),
        lane,
    };
    let body = vec![Stmt::Let {
        var: VarId(0),
        value: load.clone(),
    }];
    let mut facts = Facts::analyze(&body, &params, None);
    for lane in 0..4 {
        assert_eq!(
            facts.range(&extract(lane)),
            (Some(i32::MIN.into()), Some(i32::MAX.into()))
        );
    }
    assert_eq!(facts.range(&extract(4)), (None, None));
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: load.clone(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: load,
        },
    ];
    let mut facts = Facts::analyze(&body, &params, None);
    assert_eq!(facts.range(&extract(0)), (None, None));
}
