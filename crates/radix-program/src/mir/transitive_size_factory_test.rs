use super::*;
use radix_mir::visit::MirVisitor;

struct FieldProjection(bool);

impl MirVisitor for FieldProjection {
    fn visit_place(&mut self, place: &radix_mir::MirPlace) {
        self.0 |= place
            .projections
            .iter()
            .any(|projection| matches!(projection, radix_mir::MirProjection::Field(_)));
        radix_mir::visit::walk_place(self, place);
    }
}

#[test]
fn product_consumers_lower_with_transitive_size_factory() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product");
    for name in ["transitive-size-factory", "transitive-size-direct"] {
        let package = root.join(name);
        let config = Config::default().with_library_home(package.join("libhome"));
        with_interpreted_lowered_package_mir(
            &config,
            &package.join("src/main.fab"),
            &crate::test_support::test_mir_seams(),
            |lowered| {
                let measure = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| {
                        function
                            .name
                            .is_some_and(|symbol| lowered.interner.resolve(symbol) == "measure")
                    })
                    .unwrap_or_else(|| panic!("{name}: missing linked measure function"));
                let mut projection = FieldProjection(false);
                projection.visit_function(measure);
                assert!(projection.0, "{name}: missing field projection in measure");
            },
        )
        .unwrap_or_else(|diagnostics| panic!("{name}: {diagnostics:?}"));
    }
}
