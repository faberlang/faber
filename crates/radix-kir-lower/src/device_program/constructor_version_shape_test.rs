use super::*;

#[test]
fn same_storage_distinguishes_shape_versions_and_refuses_ambiguous_reads() {
    let mut types = radix_types::TypeTable::new();
    let ty = MirType::semantic(types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let make = |shape: Option<Vec<u64>>| ResourceBuild {
        group: 0,
        binding: 0,
        access: MirKernelResourceAccess::Read,
        buffer_id: BufferId(7),
        version: 0,
        host_slot: None,
        element_ty: ty,
        element_count: 6,
        reduced_projection: None,
        shape,
    };
    let mut rows = [
        make(Some(vec![2, 3])),
        make(Some(vec![3, 2])),
        make(Some(vec![2, 3])),
    ];
    let versions = assign_resource_versions(rows.iter_mut()).unwrap();
    assert_eq!(
        rows.iter().map(|row| row.version).collect::<Vec<_>>(),
        [1, 2, 1]
    );
    assert_eq!(versions[&BufferId(7)].len(), 2);
    let mut ambiguous = [make(None), make(Some(vec![2, 3])), make(Some(vec![3, 2]))];
    assert!(matches!(
        assign_resource_versions(ambiguous.iter_mut()),
        Err(DeviceProgramBuildError::BufferShape {
            buffer: BufferId(7),
            ..
        })
    ));
}
