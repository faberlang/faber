//! Nested callback presentation reconciliation through the FHIR boundary.

use super::*;

#[test]
fn nested_callback_witness_preserves_arity_and_tensor_shape() {
    use radix_hir::{HirItemKind, HirOwnerRef, HirTypeForm, HirTypeFormArg, HirTypeFormHead, HirTypeSlot};
    use radix_types::{IndexExpr, Primitive, Type};

    for failable in [false, true] {
        let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
        let mut unit = crate::driver::analyze_source(
            &session,
            "callback.fab",
            "functio scribe((signatus) → vacuum sink) → vacuum { }\n",
            AnalyzeRequest::default(),
        )
        .expect("analyze callback fixture");
        let item = unit
            .hir
            .items
            .iter_mut()
            .find(|item| matches!(item.kind, HirItemKind::Function(_)))
            .unwrap();
        let HirItemKind::Function(function) = &mut item.kind else {
            unreachable!()
        };
        let param = &mut function.params[0];
        let Type::Func(mut sig) = unit.types.get(param.ty).clone() else {
            panic!("callback signature")
        };
        let int = sig.params[0].ty;
        let err = unit.types.primitive(Primitive::Bool);
        let old_shape = unit.types.intern_index(IndexExpr::Literal(4));
        let new_shape = unit.types.intern_index(IndexExpr::Literal(4));
        assert_ne!(old_shape, new_shape);
        let old_tensor = unit.types.intern(Type::Tensor(int, old_shape));
        let new_tensor = unit.types.intern(Type::Tensor(int, new_shape));
        sig.ret = old_tensor;
        sig.err = failable.then_some(err);
        let old_callback = unit.types.function(sig.clone());
        sig.ret = new_tensor;
        let new_callback = unit.types.function(sig.clone());
        assert_ne!(old_callback, new_callback);
        assert!(unit.types.equals(old_callback, new_callback));
        sig.params[0].ty = new_callback;
        sig.ret = int;
        sig.err = None;
        let outer = unit.types.function(sig);
        param.ty = outer;
        let site = radix_hir::HirTypeSite { owner: HirOwnerRef::Def(param.def_id), slot: HirTypeSlot::Parameter(0) };
        let node = |ty, args| HirTypeForm {
            ty,
            head: HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
            args,
            label: None,
        };
        let child = |form| HirTypeFormArg::Type(Box::new(form));
        let tensor = node(old_tensor, vec![child(node(int, vec![])), HirTypeFormArg::Size(old_shape)]);
        let mut callback_args = vec![child(node(int, vec![])), child(tensor)];
        if failable {
            callback_args.push(child(node(err, vec![])));
        }
        let form = node(outer, vec![child(node(old_callback, callback_args)), child(node(int, vec![]))]);
        let entry = unit
            .presentation
            .authored_types
            .iter_mut()
            .find(|entry| entry.site == site)
            .unwrap();
        entry.form = form;
        crate::hir::presentation_witness::normalize_presentation_witnesses(
            &unit.hir,
            &mut unit.presentation,
            &unit.types,
        );
        let form = &unit
            .presentation
            .authored_types
            .iter()
            .find(|entry| entry.site == site)
            .unwrap()
            .form;
        let HirTypeFormArg::Type(callback) = &form.args[0] else {
            panic!("callback")
        };
        assert_eq!(callback.ty, new_callback);
        assert_eq!(callback.args.len(), if failable { 3 } else { 2 });
        let HirTypeFormArg::Type(parameter) = &callback.args[0] else {
            panic!("parameter")
        };
        assert_eq!(parameter.ty, int);
        let HirTypeFormArg::Type(tensor) = &callback.args[1] else {
            panic!("return")
        };
        assert_eq!(tensor.ty, new_tensor);
        assert_eq!(tensor.args[1], HirTypeFormArg::Size(new_shape));
        if failable {
            let HirTypeFormArg::Type(error) = &callback.args[2] else {
                panic!("error")
            };
            assert_eq!(error.ty, err);
        }
        let mut artifact = build_artifact_from_unit(&unit);
        load_text(&serialize_text(&artifact)).expect("normalized callback snapshot loads");
        let form = &mut artifact
            .presentation
            .authored_types
            .iter_mut()
            .find(|entry| entry.site == site)
            .unwrap()
            .form;
        let HirTypeFormArg::Type(callback) = &mut form.args[0] else {
            panic!("callback")
        };
        callback.args.pop();
        assert!(matches!(
            load_text(&serialize_text(&artifact)),
            Err(HirArtifactError::InvalidPresentation { issue: "canonical_shape", .. })
        ));
    }
}
