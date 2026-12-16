//! Slot-keyed KIR extents: filling them from a unit's resources, and the
//! binding slot a KIR buffer name states.

use super::{binding_slot, fill_kir_extents};
use radix::module::semantic::TypeTable;
use radix_kir::ir::CompareOp;
use radix_kir::{
    ClassPredicate, DispatchRecord, ExtentBindings, ExtentMap, Size, Target, select_resolved,
};
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
};
use radix_mir::MirType;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::layout::MirTensorStorageLayout;
use radix_types::{NumericWidth, Primitive};

fn resource(binding: u32, element_ty: radix_types::TypeId) -> DeviceResource {
    DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(binding),
            name: format!("b{binding}"),
            role: BufferRole::Input,
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty: MirType::semantic(element_ty),
            element_count: 4,
            shape: None,
            reduced_projection: None,
        },
        binding: Binding { group: 0, binding },
        access: MirKernelResourceAccess::Read,
    }
}

#[test]
fn extents_fill_by_binding_slot_and_leave_a_genus_hole_unbound() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    // Binding 1 is a genus record, so no resource states it.
    let resources = [resource(0, element_ty), resource(2, element_ty)];
    let mut extents = ExtentBindings::new();

    fill_kir_extents(&resources, &[vec![4, 5], vec![7]], &mut extents).unwrap();
    assert_eq!(extents.get(0, 0), Some(4));
    assert_eq!(extents.get(0, 1), Some(5));
    assert_eq!(extents.get(0, 2), None);
    assert_eq!(extents.get(1, 0), None);
    assert_eq!(extents.get(2, 0), Some(7));

    // A resource with no shape stays unbound, and a refill drops the last
    // call's bindings.
    fill_kir_extents(&resources, &[vec![6]], &mut extents).unwrap();
    assert_eq!(extents.get(0, 0), Some(6));
    assert_eq!(extents.get(2, 0), None);

    // A rank of 256 fills the last axis a KIR tensor has; 257 has none.
    let rank_256 = vec![1; 256];
    fill_kir_extents(&resources, &[rank_256, vec![1]], &mut extents).unwrap();
    assert_eq!(extents.get(0, 255), Some(1));
    assert_eq!(
        fill_kir_extents(&resources, &[vec![1; 257]], &mut extents),
        Err("an axis above 255".to_owned())
    );
}

fn record(name: &str, selection: ClassPredicate) -> DispatchRecord {
    DispatchRecord {
        program: name.to_owned(),
        target: Target::metal().id,
        selection,
        stages: Vec::new(),
        extent_map: ExtentMap::default(),
        scratch: Vec::new(),
    }
}

#[test]
fn a_class_resolved_from_b2_selects_through_binding_2() {
    // A name resolves to a slot only when it round-trips through the
    // recipe's spelling.
    assert_eq!(binding_slot("b2"), Some(2));
    assert_eq!(binding_slot("b02"), None);
    assert_eq!(binding_slot("b"), None);
    assert_eq!(binding_slot("in"), None);

    let narrow = record(
        "narrow",
        ClassPredicate::Compare {
            lhs: Size::extent("b2", 0),
            op: CompareOp::Le,
            rhs: Size::lit(256),
        },
    );
    let always = record("standard", ClassPredicate::Always);
    let classes = [
        narrow.resolve(&mut binding_slot),
        always.resolve(&mut binding_slot),
    ];

    let mut small = ExtentBindings::new();
    small.set_slot(2, &[100]);
    assert_eq!(select_resolved(&classes, &small).unwrap(), Some(0));

    // A shape under another binding is not the one the class compares.
    let mut large = ExtentBindings::new();
    large.set_slot(0, &[100]);
    large.set_slot(2, &[1000]);
    assert_eq!(select_resolved(&classes, &large).unwrap(), Some(1));
}
