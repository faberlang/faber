use super::{Tier, TierInput, spawn_prepare};

#[test]
fn library_preparation_rejects_tiers_without_standalone_air() {
    let request = TierInput {
        input: "unused.fab",
        stdin: None,
        kir_profile: None,
        standalone_air: false,
        emit_library: true,
        host_float_widen: false,
        omit_mir_edge_guard: false,
        mir_arena: false,
    };
    for (tier, standalone_air) in [(Tier::Air, false), (Tier::Hir, false), (Tier::Hir, true)] {
        let result = spawn_prepare(
            tier,
            &TierInput {
                standalone_air,
                ..request
            },
            None,
            false,
        );
        let failure = result.expect_err("unsupported tier must not discard --library");
        assert_eq!(failure.status, faber_cli::exit_status::USAGE);
    }
}
