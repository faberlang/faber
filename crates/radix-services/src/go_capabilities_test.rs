use super::targets::{TargetCommandSurface, target_capabilities_for_surface};
use crate::codegen::Target;

#[test]
fn external_go_never_claims_a_compiled_backend() {
    for surface in [TargetCommandSurface::Radix, TargetCommandSurface::Faber] {
        let capabilities = target_capabilities_for_surface(surface, Target::HirGo);
        assert!(!capabilities.build);
        assert!(!capabilities.run);
        assert!(!capabilities.package);
    }
    let faber = target_capabilities_for_surface(TargetCommandSurface::Faber, Target::HirGo);
    assert!(faber.note.contains("run"));
}
