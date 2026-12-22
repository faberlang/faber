//! A2: the builtin generic genus `erratum<T>` and the catch-binding pin.
//!
//! `erratum<T>` resolves as a one-field generic genus (`payload: T`). `catch`
//! still binds the payload `T` of a `⇥ T` channel, never the carrier.

use crate::test_support::analyze_source_la;
use crate::{Primitive, TypeId};
use radix_hir::visit::{HirVisitor, walk_cape, walk_program};

struct CapeBindingCollector {
    tys: Vec<Option<TypeId>>,
}

impl HirVisitor for CapeBindingCollector {
    fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
        self.tys.push(cape.binding_ty);
        walk_cape(self, cape);
    }
}

#[test]
fn catch_binds_the_payload_of_a_text_channel() {
    let source = concat!(
        "functio fallit(signatus x) → signatus ⇥ textus {\n    redde x\n}\n\n",
        "functio f(signatus x) → signatus {\n",
        "    fac {\n        redde fallit(x)\n    } cape err {\n        redde 0\n    }\n}\n",
    );
    let mut unit = analyze_source_la(source);
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);

    let mut collector = CapeBindingCollector { tys: Vec::new() };
    walk_program(&mut collector, unit.hir.as_ref().expect("hir"));
    let text = unit.types.primitive(Primitive::String);
    assert_eq!(collector.tys.len(), 1, "one catch expected");
    let binding = collector.tys[0].expect("catch binding_ty must be recorded");
    assert!(
        unit.types.equals(binding, text),
        "catch must bind the payload textus, not a carrier or ignotum"
    );
}

#[test]
fn erratum_identity_has_latin_key() {
    use crate::locale::{KeywordSurface, TypeBindingKind};

    assert_ne!(TypeBindingKind::Erratum, TypeBindingKind::Ratio);
    assert_ne!(
        TypeBindingKind::Erratum,
        TypeBindingKind::Frame(crate::locale::FrameTypeKind::Sermo)
    );
    let pack = crate::locale::latin_locale_pack();
    let surface = KeywordSurface::new(&pack);
    assert_eq!(
        surface.type_surface(TypeBindingKind::Erratum),
        "erratum",
        "the Latin fallback surface must expose the builtin erratum key"
    );
}
