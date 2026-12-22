use super::*;
use radix_mir::MirKernelResourceAccess;

/// Lower a source-only package (no manifest, so no `[device]` table) and build
/// its device image.
fn image_for(
    name: &str,
    source: &str,
) -> (
    DeviceImage,
    Vec<Omission>,
    Vec<(MirFunctionId, String)>,
    DeviceImageTiming,
) {
    image_for_backend(name, source, DeviceImageBackend::Metal)
}

fn image_for_backend(
    name: &str,
    source: &str,
    backend: DeviceImageBackend,
) -> (
    DeviceImage,
    Vec<Omission>,
    Vec<(MirFunctionId, String)>,
    DeviceImageTiming,
) {
    image_for_backend_with_text(name, source, backend)
}

fn image_for_backend_with_text(
    name: &str,
    source: &str,
    backend: DeviceImageBackend,
) -> (
    DeviceImage,
    Vec<Omission>,
    Vec<(MirFunctionId, String)>,
    DeviceImageTiming,
) {
    let root = std::env::temp_dir().join(format!("faber-image-{}-{}", name, std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp fixture dir");
    let entry = root.join("src").join("probe.fab");
    std::fs::write(&entry, source).expect("write temp fixture");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    // The check-mode probe plans a CLI entry without an argv, which is a
    // run-time question: acceptance fixtures such as `c4-lane-copy` declare
    // required operands that the parsed probe refuses when none are supplied.
    super::super::super::mir::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let named: Vec<(MirFunctionId, String)> = lowered
            .validated
            .program()
            .functions
            .iter()
            .filter_map(|function| {
                function
                    .name
                    .map(|symbol| (function.id, lowered.interner.resolve(symbol).to_owned()))
            })
            .collect();
        let (image, omitted, timing) =
            device_image_for_lowered(lowered, backend, None).expect("the image builds");
        (image, omitted, named, timing)
    })
    .expect("fixture lowers")
}

fn id_of(named: &[(MirFunctionId, String)], name: &str) -> MirFunctionId {
    named
        .iter()
        .find(|(_, candidate)| candidate == name)
        .unwrap_or_else(|| panic!("function {name} not in the lowered program"))
        .0
}

fn value_for_operand<'a>(
    function: &'a radix_mir::MirFunction,
    operand: &radix_mir::MirOperand,
) -> Option<&'a radix_mir::MirValue> {
    use radix_mir::{MirPlaceBase, MirStatementKind};
    match operand {
        radix_mir::MirOperand::Value(id) => function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign { value, .. } if value.id == *id => Some(value),
                _ => None,
            }),
        radix_mir::MirOperand::Temp(id) => function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign { place, value }
                    if place.projections.is_empty() && place.base == MirPlaceBase::Temp(*id) =>
                {
                    Some(value)
                }
                _ => None,
            }),
        _ => None,
    }
}

fn value_leaf<'a>(
    function: &'a radix_mir::MirFunction,
    mut operand: &'a radix_mir::MirOperand,
) -> Option<&'a radix_mir::MirValue> {
    for _ in 0..16 {
        let value = value_for_operand(function, operand)?;
        match &value.kind {
            radix_mir::MirValueKind::Operand(next) => operand = next,
            _ => return Some(value),
        }
    }
    None
}

#[test]
fn actual_diffusion_initializer_mir_keeps_the_runtime_i32_conversion_after_remainder() {
    use radix_mir::{MirBinOp, MirIntrinsic, MirLayoutKind, MirScalarLayout, MirStatementKind};

    const SOURCE: &str =
        include_str!("../../../../corpus/product/kernel-cluster-diffusion/src/main.fab");
    let root = std::env::temp_dir().join(format!("faber-metal-cast-mir-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp fixture dir");
    let entry = root.join("src/main.fab");
    std::fs::write(&entry, SOURCE).expect("copy the actual source fixture");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    super::super::super::mir::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "initialize")
            })
            .expect("actual initialize MIR");
        let conversion = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::Convert(conversion) => Some((conversion, call.args.as_slice())),
                    _ => None,
                },
                _ => None,
            })
            .expect("the initializer has one typed conversion");
        let source_layout = lowered
            .validated
            .validation()
            .layouts
            .layout_for_type(conversion.0.source_ty)
            .expect("conversion source layout")
            .kind;
        let target_layout = lowered
            .validated
            .validation()
            .layouts
            .layout_for_type(conversion.0.target_ty)
            .expect("conversion target layout")
            .kind;
        let [operand] = conversion.1 else {
            panic!("one conversion operand");
        };
        let value = value_leaf(function, operand).expect("conversion value definition");
        assert!(matches!(
            &value.kind,
            radix_mir::MirValueKind::Binary {
                op: MirBinOp::Mod,
                rhs: radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(256)),
                ..
            }
        ));
        assert_eq!(source_layout, MirLayoutKind::Scalar(MirScalarLayout::I32));
        assert_eq!(target_layout, MirLayoutKind::Scalar(MirScalarLayout::I32));
        assert!(matches!(
            conversion.0.flavor,
            radix_mir::MirConversionFlavor::Runtime
        ));
        assert!(conversion.0.store.is_none());
    })
    .expect("actual package lowers to typed MIR");
}

#[test]
fn two_kernels_without_a_device_table_each_get_a_unit() {
    let (image, omitted, named, _) = image_for(
        "two",
        r"@ kernel
@ public { }
fn quadratum(tf32[2] x) → tf32[2] {
    return x ⊙ x
}

@ kernel
@ public { }
fn cubus(tf32[2] x) → tf32[2] {
    return x ⊙ x ⊙ x
}",
    );
    assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
    assert_eq!(image.kernels.len(), 2, "one unit per kernel");
    let source = String::from_utf8(image.artifact.clone()).expect("MSL is text");
    for name in ["quadratum", "cubus"] {
        let id = id_of(&named, name);
        let (_, unit) = image
            .kernels
            .iter()
            .find(|(function, _)| *function == id)
            .unwrap_or_else(|| panic!("no unit for {name}"));
        assert_eq!(unit.function, id);
        assert!(
            image.entries.contains(&unit.entry),
            "entries carry {}",
            unit.entry
        );
        assert!(
            source.contains(&unit.entry),
            "artifact carries entry symbol {}",
            unit.entry
        );
    }
    assert_eq!(image.entries.len(), 2);
}

#[test]
fn device_image_marks_backward_companion() {
    let (image, omitted, named, _) = image_for(
        "backward-companion",
        r#"@ kernel
@ radix lane "air"
@ radix backward "probe_backward"
fn probe(tf32[4] x) → tf32[4] {
    return x ⊙ x
}
"#,
    );
    assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
    let companion = id_of(&named, "probe_backward");
    assert!(
        image.backward.contains(&companion),
        "the device-resident companion is marked: {:?}",
        image.backward
    );
    assert!(
        image
            .kernels
            .iter()
            .any(|(function, _)| *function == companion),
        "the companion has a kernel unit"
    );
}

/// `f64` is legal but the Metal requirement row refuses it by target, leaving
/// an unrelated portable `f32` kernel available in the same image.
#[test]
fn metal_refuses_f64_by_target_while_emitting_its_f32_neighbor() {
    let source = r"@ kernel
@ public { }
fn quadratum(tf32[2] x) → tf32[2] {
    return x ⊙ x
}

@ kernel
@ public { }
fn duplum(tf64[2] x) → tf64[2] {
    return x ⊙ x
}";
    let (image, omitted, named, _) = image_for("metal-f64-row", source);
    let wide = id_of(&named, "duplum");
    let good = id_of(&named, "quadratum");
    let (_, reason) = omitted
        .iter()
        .find(|(id, _)| *id == wide)
        .unwrap_or_else(|| panic!("Metal refuses duplum by its target row: {omitted:?}"));
    assert!(
        reason.starts_with(super::super::TARGET_REQUIREMENTS_ISSUE),
        "the refusal is target-specific: {reason}"
    );
    assert_eq!(image.kernels.len(), 1, "the f32 kernel keeps its unit");
    assert_eq!(image.kernels[0].0, good);
    let metal = String::from_utf8(image.artifact).expect("MSL is text");
    assert!(!metal.contains("duplum"), "refused f64 does not reach MSL");
}

/// CUDA and CPU use native binary64. The CUDA probe reaches LLVM emission and
/// descriptor construction; the CPU image accepts the same kernel for host execution.
#[test]
fn native_f64_kernel_is_admitted_by_cuda_and_cpu_images() {
    let source = r"@ kernel
@ public
fn scale(tensor<f64, [4]> x, mut tensor<f64, [4]> y) → void {
    for from x at [i] thread lane let value {
        y[i] ← value * 2.0
    }
}";

    let (cpu, cpu_omitted, _, _) = image_for_backend("cpu-f64", source, DeviceImageBackend::Cpu);
    assert!(
        cpu_omitted.is_empty(),
        "CPU keeps native f64: {cpu_omitted:?}"
    );
    assert_eq!(cpu.kernels.len(), 1);

    let (cuda, cuda_omitted, _, _) =
        image_for_backend("cuda-f64", source, DeviceImageBackend::Cuda);
    assert!(
        cuda_omitted.is_empty(),
        "CUDA keeps native f64: {cuda_omitted:?}"
    );
    assert_eq!(cuda.kernels.len(), 1);
    let (_, unit) = &cuda.kernels[0];
    assert!(cuda.kir_owned.contains(&unit.entry));
    assert!(
        cuda.artifact.is_empty(),
        "the CUDA image prints through KIR"
    );
}

/// A `u32` kernel whose `(x & 0xFFFFFF) * (y & 0xFFFFFF)` intermediate is 48
/// bits wide, beside a plain admitted kernel. No emitter widens a narrow-typed
/// expression, so Metal's requirement row refuses the first by name; without
/// the refusal the Metal emitter multiplies it in a 32-bit `uint` and wraps.
const NARROW_WIDE_INTERMEDIATE: &str = r"@ kernel
@ public
fn k_wide(tensor<u32, [8]> a, tensor<u32, [8]> b, mut tensor<u32, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x * b[[i]]) / 4294967296
    }
}

@ kernel
@ public { }
fn quadratum(tf32[2] x) → tf32[2] {
    return x ⊙ x
}";

/// The device run route (`faber run --device metal`) builds this image: a
/// kernel Metal's requirement row refuses is omitted by name before the Metal
/// emitter runs, and the admitted kernel keeps its unit.
#[test]
fn a_kernel_the_metal_requirement_row_refuses_is_omitted_by_name() {
    let (image, omitted, named, _) = image_for("metal-row-refusal", NARROW_WIDE_INTERMEDIATE);
    let wide = id_of(&named, "k_wide");
    let good = id_of(&named, "quadratum");
    let (_, reason) = omitted
        .iter()
        .find(|(id, _)| *id == wide)
        .unwrap_or_else(|| panic!("k_wide is omitted: {omitted:?}"));
    assert!(
        reason.starts_with(super::super::TARGET_REQUIREMENTS_ISSUE),
        "the omission names the issue: {reason}"
    );
    assert_eq!(
        image.kernels.len(),
        1,
        "only the admitted kernel has a unit"
    );
    assert_eq!(image.kernels[0].0, good);
    let source = String::from_utf8(image.artifact).expect("MSL is text");
    assert!(
        !source.contains("k_wide"),
        "the refused kernel never reaches the Metal emitter: {source}"
    );
}

/// The refusal is Metal's: the CPU lane image of the same program keeps the
/// kernel (the host computes the exact intermediate).
#[test]
fn the_cpu_image_keeps_a_kernel_only_the_metal_row_refuses() {
    let (_image, omitted, named, _) = image_for_backend(
        "metal-row-cpu",
        NARROW_WIDE_INTERMEDIATE,
        DeviceImageBackend::Cpu,
    );
    let wide = id_of(&named, "k_wide");
    assert!(
        !omitted.iter().any(|(id, reason)| *id == wide
            && reason.starts_with(super::super::TARGET_REQUIREMENTS_ISSUE)),
        "the CPU image is not refused by the Metal row: {omitted:?}"
    );
}

/// A 64-bit integer lane kernel is admitted on CUDA and its body is KIR's.
#[test]
fn a_64_bit_integer_kernel_is_owned_by_kir_on_cuda() {
    const SOURCE: &str = r"@ kernel
@ public
fn k_sum(tensor<i64, [8]> a, tensor<i64, [8]> b, mut tensor<i64, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x ∧ 4294967295) + (b[[i]] ∧ 4294967295)
    }
}";
    let (image, omitted, _, _) =
        image_for_backend("cuda-wide-int", SOURCE, DeviceImageBackend::Cuda);
    assert!(omitted.is_empty(), "{omitted:?}");
    assert_eq!(image.kernels.len(), 1);
    let (_, unit) = &image.kernels[0];
    assert!(image.kir_owned.contains(&unit.entry));
    assert!(
        image.artifact.is_empty(),
        "the CUDA image prints through KIR"
    );

    // The same kernel is also admitted on Metal.
    let (metal, metal_omitted, _, _) =
        image_for_backend("metal-wide-int", SOURCE, DeviceImageBackend::Metal);
    assert!(metal_omitted.is_empty(), "{metal_omitted:?}");
    assert_eq!(metal.kernels.len(), 1);
}

/// A float-to-integer lane kernel is admitted on CUDA and its body is KIR's.
#[test]
fn a_float_to_integer_lane_kernel_is_owned_by_kir_on_cuda() {
    const SOURCE: &str = r"@ kernel
@ public
fn k_cast(tensor<f32, [8]> a, mut tensor<i32, [8]> out) → void ⇥ string {
    for from a at [i] thread lane let x {
        out[[i]] ← x ↦ i32 via floor
    }
}";
    let (image, omitted, _, _) =
        image_for_backend("cuda-float-to-int", SOURCE, DeviceImageBackend::Cuda);
    assert!(omitted.is_empty(), "{omitted:?}");
    assert_eq!(image.kernels.len(), 1);
    let (_, unit) = &image.kernels[0];
    assert!(image.kir_owned.contains(&unit.entry));
    assert!(
        image.artifact.is_empty(),
        "the CUDA image prints through KIR"
    );

    // Metal records the no-default failure in its per-lane fault record.
    let (metal, metal_omitted, _, _) =
        image_for_backend("metal-float-to-int", SOURCE, DeviceImageBackend::Metal);
    assert!(metal_omitted.is_empty(), "{metal_omitted:?}");
    assert_eq!(metal.kernels.len(), 1);
}

/// A lane kernel `k` over `[H, W]` tensors reading `other` at `idx`, plus a
/// caller, so the kernel is not orphaned.
fn stencil_source(index: &str) -> String {
    format!(
        r"@ kernel
@ public
fn k<size H, size W>(tensor<f32, [H, W]> src, tensor<f32, [H, W]> other, mut tensor<f32, [H, W]> dst) → void {{
    for from src at [i, j] thread lane let x {{
        dst[[i, j]] ← x + other[[{index}]]
    }}
}}

main {{
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {{}}
    mut tensor<f32, [3, 4]> other ← tf32[3, 4] {{}}
    mut tensor<f32, [3, 4]> dst ← tf32[3, 4] {{}}
    k(src, other, mut dst)
}}
"
    )
}

const CLUSTER_STENCIL_SOURCE: &str = r"@ kernel
@ public
fn stencil<size N>(tensor<f32, [N]> source, mut tensor<f32, [N]> destination) → void {
    for from source at [i] thread lane let center {
        if i ≡ 0 or i ≡ N - 1 {
            destination[[i]] ← 0
        } else {
            destination[[i]] ← source[[i - 1]] + center + source[[i + 1]]
        }
    }
}

main {
    mut tensor<f32, [8]> source ← tf32[8] {}
    mut tensor<f32, [8]> destination ← tf32[8] {}
    stencil(source, mut destination)
}
";

const CLUSTER_IDENTITY_SUM_SOURCE: &str = r"@ kernel
@ public
fn total<size N>(tensor<i32, [N]> source, mut tensor<i32, [1]> result) → void {
    result[[0]] ← reduce via sum from source at [i] thread lane let value {
        return value
    }
}

main {
    mut tensor<i32, [8]> source ← ti32[8] {}
    mut tensor<i32, [1]> result ← ti32[1] {}
    total(source, mut result)
}
";

const MUT_ONLY_LANE_SOURCE: &str = r"@ kernel
@ public
fn initialize<size N>(mut tensor<i32, [N]> field) → void {
    for from field at [i] thread lane let old {
        if i ≡ 0 or i ≡ N - 1 {
            field[[i]] ← 0
        } else {
            field[[i]] ← 7
        }
    }
}

main {
    mut tensor<i32, [8]> field ← ti32[8] {}
    initialize(mut field)
}
";

#[test]
fn device_image_projects_lane_read_windows_for_metal_and_cpu() {
    for backend in [DeviceImageBackend::Metal, DeviceImageBackend::Cpu] {
        let (image, omitted, named, _) =
            image_for_backend("cluster-lane-read-window", CLUSTER_STENCIL_SOURCE, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let function = id_of(&named, "stencil");
        let reads = image
            .read_maps
            .get(&function)
            .unwrap_or_else(|| panic!("{backend:?} image omitted read facts"));
        let source = reads
            .iter()
            .find(|map| map.access == MirKernelResourceAccess::Read)
            .expect("source read map");
        assert_eq!((source.min_offset, source.max_offset), (Some(-1), Some(1)));
        assert!(reads.iter().any(|map| map.writes_full_lane_domain));
    }
}

#[test]
fn device_image_projects_only_a_proven_identity_sum_binding() {
    for backend in [DeviceImageBackend::Metal, DeviceImageBackend::Cpu] {
        let (image, omitted, named, _) =
            image_for_backend("cluster-identity-sum", CLUSTER_IDENTITY_SUM_SOURCE, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let function = id_of(&named, "total");
        assert_eq!(image.identity_sums.get(&function), Some(&0), "{backend:?}");
    }
}

#[test]
fn a_mut_only_lane_kernel_uses_one_inout_buffer_on_cpu_and_metal() {
    for backend in [DeviceImageBackend::Cpu, DeviceImageBackend::Metal] {
        let (image, omitted, named, _) =
            image_for_backend("mut-only-lane", MUT_ONLY_LANE_SOURCE, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let function = id_of(&named, "initialize");
        let unit = image
            .kernels
            .iter()
            .find(|(id, _)| *id == function)
            .map(|(_, unit)| unit)
            .expect("the mut-only lane kernel has a unit");
        assert_eq!(unit.resources.len(), 1, "{backend:?}: {:?}", unit.resources);
        assert_eq!(unit.resources[0].binding.binding, 0);
        assert_eq!(unit.resources[0].access, MirKernelResourceAccess::ReadWrite);
        let writes = image.write_maps.get(&function).expect("one write map");
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].binding, 0);
        let reads = image.read_maps.get(&function).expect("one read map");
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].binding, 0);
        assert!(reads[0].writes_full_lane_domain);
    }
}

#[test]
fn an_unproven_index_kernel_image_carries_fault_sites_and_the_count_extent() {
    let (image, _, _, _) = image_for("fault-sites", &stencil_source("i, j + 1"));
    let entry = image.entries.first().expect("one kernel entry").clone();
    let sites = image
        .fault_sites
        .get(&entry)
        .expect("the kernel has fault sites");
    assert_eq!(sites.len(), 1);
    assert_eq!((sites[0].id, sites[0].kind.clone()), (0, FaultKind::Fatal));
    assert_eq!(sites[0].text, "index out of range");
    let (_, unit) = &image.kernels[0];
    assert!(
        image.extents[&unit.entry].contains(&ExtentArg {
            tensor_binding: 1,
            axis: ELEMENT_COUNT_AXIS
        }),
        "the element count of `other` is supplied beside the extents: {:?}",
        image.extents[&unit.entry]
    );
}

/// A count-one lane kernel with a fault record reads its
/// runtime extent from the written data tensor, never from the fault record
/// (also an `Output` resource).
#[test]
fn a_singleton_lane_kernel_extent_names_a_data_tensor() {
    let (image, _, _, _) = image_for(
        "singleton-extent",
        crate::package::device::session_dispatch::rank1_lane_singleton_test::SINGLETON_LANE_SOURCE,
    );
    let (_, unit) = &image.kernels[0];
    let extents = &image.extents[&unit.entry];
    assert!(!extents.is_empty(), "the kernel reads extent scalars");
    for extent in extents {
        assert!(
            unit.resources
                .iter()
                .any(|resource| resource.binding.binding == extent.tensor_binding),
            "extent {extent:?} names a data buffer of {:?}",
            unit.resources
        );
    }
}

#[test]
fn a_binder_indexed_kernel_image_carries_no_fault_sites() {
    let (image, _, _, _) = image_for("no-fault-sites", &stencil_source("i, j"));
    assert!(image.fault_sites.is_empty(), "{:?}", image.fault_sites);
}

#[test]
fn installing_the_image_fault_sites_calls_set_fault_sites_for_the_entry() {
    let site = FaultSite {
        id: 0,
        kind: FaultKind::Fatal,
        text: "index out of range".to_owned(),
    };
    let image_sites = BTreeMap::from([("k_entry".to_owned(), vec![site.clone()])]);
    let mut calls: Vec<(String, Vec<FaultSite>)> = Vec::new();
    install_fault_sites(&image_sites, |entry, sites| {
        calls.push((entry.to_owned(), sites));
    });
    assert_eq!(calls, [("k_entry".to_owned(), vec![site])]);
    let mut none = 0;
    install_fault_sites(&BTreeMap::new(), |_, _| none += 1);
    assert_eq!(none, 0, "a kernel without sites is never installed");
}

/// The fault channel's MSL markers.
fn has_fault_channel(msl: &str) -> bool {
    ["_count", "u9_fault", "atomic"]
        .iter()
        .any(|marker| msl.contains(marker))
}

#[test]
fn a_plain_copy_kernel_has_no_fault_binding_and_no_compare() {
    let (image, _, _, _) = image_for(
        "msl-copy",
        r"@ kernel
@ public
fn copy<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
}

main {
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {}
    mut tensor<f32, [3, 4]> dst ← tf32[3, 4] {}
    copy(src, mut dst)
}
",
    );
    let msl = String::from_utf8(image.artifact).expect("MSL is text");
    assert!(!has_fault_channel(&msl), "{msl}");
    assert!(image.fault_sites.is_empty());
}

#[test]
fn a_depth_plane_style_vector_kernel_has_no_fault_binding_and_no_compare() {
    let (image, _, _, _) = image_for(
        "msl-depth-plane",
        r"@ kernel
@ public
fn depth<size H, size W>(tensor<vector<f32, size 4>, [H, W]> state, mut tensor<f32, [H, W]> depth) → void {
    for from state at [i, j] thread lane let c {
        depth[[i, j]] ← c[0]
    }
}

main {
    mut tensor<vector<f32, size 4>, [3, 4]> state ← tensor<vector<f32, size 4>, [3, 4]> {}
    mut tensor<f32, [3, 4]> out ← tf32[3, 4] {}
    depth(state, mut out)
}
",
    );
    let msl = String::from_utf8(image.artifact).expect("MSL is text");
    assert!(!has_fault_channel(&msl), "{msl}");
    assert!(image.fault_sites.is_empty());
}

fn throw_source() -> String {
    r#"@ kernel
@ public
fn k<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void ⇥ string {
    for from src at [i, j] thread lane let x {
        if x ≺ 0.0 {
            throw "negative lane"
        }
        dst[[i, j]] ← x * 2.0
    }
}

main {
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {}
    mut tensor<f32, [3, 4]> dst ← tf32[3, 4] {}
    do all {
        k(src, mut dst)
    }
    catch err {
        print err
    }
}
"#
    .to_owned()
}

#[test]
fn a_constant_throw_kernel_image_carries_a_recoverable_site_with_its_text() {
    let (image, omitted, _, _) = image_for("throw-sites", &throw_source());
    assert!(
        omitted.is_empty(),
        "the throwing kernel lowers: {omitted:?}"
    );
    let entry = image.entries.first().expect("one kernel entry").clone();
    let sites = &image.fault_sites[&entry];
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].id, 0);
    assert_eq!(
        sites[0].kind,
        FaultKind::Recoverable("negative lane".to_owned())
    );
}

const TWO_OUTPUT_LANE_SOURCE: &str = r"@ kernel
@ public
fn stats<size R, size C>(tensor<f32, [R]> dom, tensor<f32, [R, C]> s, mut tensor<f32, [R]> mx, mut tensor<f32, [R]> sm, i32 c) → void {
    for from dom at [i] thread lane let e {
        let i32 n ← c
        mut f32 m ← s[[i, 0]]
        for range 1 ‥ n let k {
            if s[[i, k]] ≻ m {
                m ← s[[i, k]]
            }
        }
        mx[[i]] ← m
        mut f32 acc ← 0.0
        for exclusive n let q {
            acc ← acc + (s[[i, q]] - m).exp()
        }
        sm[[i]] ← acc
    }
}

main {
    let size R ← 3
    let size C ← 4
    mut tensor<f32, [R]> dom ← tf32[R] {}
    mut tensor<f32, [R, C]> s ← tf32[R, C] {}
    mut tensor<f32, [R]> mx ← tf32[R] {}
    mut tensor<f32, [R]> sm ← tf32[R] {}
    stats(dom, s, mut mx, mut sm, 4)
    print mx[[0]]
}
";

#[test]
fn a_loop_lane_kernel_with_two_mut_outputs_is_one_unit_with_two_write_resources() {
    let (image, omitted, named, _) = image_for("two-output-lane", TWO_OUTPUT_LANE_SOURCE);
    assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
    assert_eq!(image.kernels.len(), 1, "one KernelUnit for the kernel");
    let id = id_of(&named, "stats");
    let (_, unit) = image
        .kernels
        .iter()
        .find(|(function, _)| *function == id)
        .expect("a unit for the kernel");
    let writes: Vec<u32> = unit
        .resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .map(|resource| resource.binding.binding)
        .collect();
    assert_eq!(
        writes,
        vec![2, 3],
        "the two outputs bind at their declared slots"
    );
    let reads: Vec<u32> = unit
        .resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Read)
        .map(|resource| resource.binding.binding)
        .collect();
    assert_eq!(reads, vec![0, 1, 4], "dom, s and the scalar bind at theirs");
    // The extent and fault bindings follow the declared resources.
    let extents = image.extents.get(&unit.entry).map_or(0, Vec::len);
    assert!(extents > 0, "the lane kernel carries extent bindings");
}

fn kernel_get_set_source() -> String {
    r"@ kernel
@ public
fn k<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void ⇥ string {
    for from src at [i, j] thread lane let x {
        dst.set([i, j], src.get([i, j + 1]))
    }
}

main {
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {}
    mut tensor<f32, [3, 4]> dst ← tf32[3, 4] {}
    do all {
        k(src, mut dst)
    }
    catch err {
        print err
    }
}
"
    .to_owned()
}

#[test]
fn a_kernel_get_set_image_carries_two_recoverable_sites_with_the_host_texts() {
    let (image, omitted, _, _) = image_for("kernel-get-set-sites", &kernel_get_set_source());
    assert!(omitted.is_empty(), "the checked access lowers: {omitted:?}");
    let entry = image.entries.first().expect("one kernel entry").clone();
    let recoverable: Vec<&FaultKind> = image.fault_sites[&entry]
        .iter()
        .map(|site| &site.kind)
        .filter(|kind| matches!(kind, FaultKind::Recoverable(_)))
        .collect();
    assert_eq!(
        recoverable,
        [
            &FaultKind::Recoverable("tensor get invalid index".to_owned()),
            &FaultKind::Recoverable("tensor set invalid index".to_owned()),
        ]
    );
}

/// Status: the forward and its companion are both generated and both reach
/// the image as ordered unit sequences. A body carrying `matmul` and a further
/// recipe is a multi-recipe body, which `build_function` lowers as one unit per
/// recipe subchain; the image keeps every subchain unit, in program order, and
/// the dispatcher runs the sequence as one call.
///
/// Boundary: hardware binding and per-op numeric agreement on the physical
/// device are GT18's verification, not this test.
#[test]
fn cuda_training_image_lowers_the_initial_model_adjoint_set() {
    let (image, omitted, named, _) = image_for_backend(
        "cuda-training",
        r#"@ kernel
@ public { }
@ radix lane "air"
@ radix backward "loss_backward"
fn loss(tf32[2, 3] x, tf32[3, 4] w, tf32[4] b, tf32[2, 4] target) → f32 {
    let tf32[2, 4] mm ← x.matmul(w)
    let tf32[2, 4] biased ← mm.added_bias(b)
    let tf32[2, 4] activated ← biased.gelu()
    let tf32[2, 4] residual ← activated - target
    return (residual ⊙ residual).mean()
}"#,
        DeviceImageBackend::Cuda,
    );
    let forward = id_of(&named, "loss");
    let companion = id_of(&named, "loss_backward");
    let omitted_ids: Vec<MirFunctionId> = omitted.iter().map(|(id, _)| *id).collect();
    for function in [forward, companion] {
        assert!(
            !omitted_ids.contains(&function),
            "the dense adjoint function {function:?} is admitted: {omitted:?}"
        );
    }
    let units_of = |function: MirFunctionId| {
        image
            .kernels
            .iter()
            .filter(|(id, _)| *id == function)
            .count()
    };
    assert!(
        units_of(forward) > 1,
        "the forward decomposes into an ordered subchain sequence: {:?}",
        image
            .kernels
            .iter()
            .map(|(function, unit)| (*function, unit.entry.clone()))
            .collect::<Vec<_>>()
    );
    assert!(
        units_of(companion) > 1,
        "the companion decomposes into an ordered subchain sequence: {:?}",
        image
            .kernels
            .iter()
            .map(|(function, unit)| (*function, unit.entry.clone()))
            .collect::<Vec<_>>()
    );
}

/// A Metal image runs no emitter (KIR prints every kernel) and compiles no PTX: only the kernel
/// construction is timed.
#[test]
fn metal_device_image_stage_timing_reports_no_emitter() {
    let (_, _, _, timing) = image_for_backend(
        "stage-timing-metal",
        r"@ kernel
@ public { }
fn quadratum(tf32[2] x) → tf32[2] {
    return x ⊙ x
}",
        DeviceImageBackend::Metal,
    );
    assert_eq!(timing.kernel_construction_ns.len(), 1);
    assert!(timing.kernel_construction_ns["quadratum"] > 0);
    assert_eq!(timing.emission_ns, 0, "the Metal image runs no emitter");
    assert_eq!(timing.ptx_compile_ns, 0, "Metal compiles no PTX");
}

fn runtime_matmul_assign_source() -> &'static str {
    r#"@ kernel
@ public
fn mm<size M, size K, size N>(tensor<f32, [M, K]> a, tensor<f32, [K, N]> b, mut tensor<f32, [M, N]> o) → void {
    o ⇇ a ⋅ b
}

fn runtime_extent(signed value) → signed {
    return value
}

main {
    let signed m ← runtime_extent(3)
    let signed k ← runtime_extent(5)
    let signed n ← runtime_extent(7)
    let tensor<f32, [size m, size k]> a ← tf32[size m, size k] {}
    let tensor<f32, [size k, size n]> b ← tf32[size k, size n] {}
    mut tensor<f32, [size m, size n]> o ← tf32[size m, size n] {}
    mm(a, b, mut o)
}"#
}

fn runtime_matmul_return_source() -> &'static str {
    r#"@ kernel
@ public
fn mm<size M, size K, size N>(tensor<f32, [M, K]> a, tensor<f32, [K, N]> b) → tensor<f32, [M, N]> {
    return a ⋅ b
}

fn runtime_extent(signed value) → signed {
    return value
}

main {
    let signed m ← runtime_extent(3)
    let signed k ← runtime_extent(5)
    let signed n ← runtime_extent(7)
    let tensor<f32, [size m, size k]> a ← tf32[size m, size k] {}
    let tensor<f32, [size k, size n]> b ← tf32[size k, size n] {}
    let tensor<f32, [size m, size n]> o ← mm(a, b)
    print o[[0, 0]]
}"#
}

fn assert_runtime_matmul_image_facts(
    image: &DeviceImage,
    named: &[(MirFunctionId, String)],
) -> MirFunctionId {
    assert_eq!(image.kernels.len(), 1, "one unit for mm; named={named:?}");
    let function = id_of(named, "mm");
    let (unit_function, unit) = &image.kernels[0];
    assert_eq!(*unit_function, function);
    assert_eq!(unit.function, function);
    assert!(
        matches!(
            &unit.plan,
            radix_kir_lower::kernel_plan::CollectionKernelPlan::TiledMatMul(plan)
                if matches!(plan.dims, radix_kir_lower::kernel_plan::MatMulDims::Runtime { .. })
        ),
        "runtime matmul plan: {:?}",
        unit.plan
    );
    assert!(
        unit.resources.iter().all(|resource| {
            resource.version.shape.is_none()
                && resource.version.element_count == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
        }),
        "all tensor resources carry the run-time shape marker: {:?}",
        unit.resources
    );
    assert_eq!(
        image.extents[&unit.entry],
        vec![
            ExtentArg {
                tensor_binding: 0,
                axis: 0
            },
            ExtentArg {
                tensor_binding: 0,
                axis: 1
            },
            ExtentArg {
                tensor_binding: 1,
                axis: 0
            },
            ExtentArg {
                tensor_binding: 1,
                axis: 1
            },
        ],
        "M, K, K, N per-axis extents"
    );
    function
}

#[test]
fn runtime_matmul_image_keeps_per_axis_extents_and_refuses_bad_shapes() {
    let (image, omitted, named, _) =
        image_for("runtime-matmul-assign", runtime_matmul_assign_source());
    assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
    let _function = assert_runtime_matmul_image_facts(&image, &named);
    let (_, unit) = &image.kernels[0];

    let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
        unit,
        &[vec![3, 5], vec![5, 7], vec![3, 7]],
    )
    .expect("matching runtime dimensions are covered");
    assert_eq!(geometry.grid, [1, 1, 1]);
    assert_eq!(geometry.block, [8, 8, 1]);

    let mismatch = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
        unit,
        &[vec![3, 5], vec![4, 7], vec![3, 7]],
    )
    .expect_err("different inner dimensions are refused");
    assert_eq!(
        mismatch.code,
        radix_kir_lower::device_program::launch_geometry::GEOMETRY_SHAPE_NOT_COVERED
    );

    let zero = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
        unit,
        &[vec![3, 5], vec![5, 7], vec![3, 0]],
    )
    .expect_err("a zero output extent is refused");
    assert_eq!(
        zero.code,
        radix_kir_lower::device_program::launch_geometry::GEOMETRY_ZERO_EXTENT
    );

    let overflow = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
        unit,
        &[vec![3, 5], vec![5, 7], vec![4_294_967_296, 4_294_967_296]],
    )
    .expect_err("overflowing output extents are refused");
    assert_eq!(
        overflow.code,
        radix_kir_lower::device_program::launch_geometry::GEOMETRY_EXTENT_OVERFLOW
    );
}

#[test]
fn runtime_matmul_image_return_keeps_per_axis_extents() {
    let (image, omitted, named, _) =
        image_for("runtime-matmul-return", runtime_matmul_return_source());
    assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
    assert_runtime_matmul_image_facts(&image, &named);
}

const SINGLE_LANE_SOURCE: &str = r"@ kernel
@ public
fn k(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    dst[[0]] ← src[[1]]
}

main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> dst ← tf32[4] {}
    k(src, mut dst)
}
";

const GRID_REDUCTION_SOURCE: &str = r"@ kernel
@ public
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {
    out[0] ← reduce via max from src at [i, j] thread lane let v { return v } coalesce 0.0
}

main {
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    mx(src, mut out)
}
";

/// A spanned Metal or CUDA image launches only through KIR: it owns every kernel, so it carries
/// no artifact (no kernel body and no hand-written support stage, such as an exact i32 sum's
/// private partial and combine) and reflects no lane range or slab origin from an old emitter,
/// which is never run. It is built with no Metal device and no NVPTX toolchain.
#[test]
fn a_spanned_image_is_owned_by_kir_and_carries_no_old_emitter_output() {
    let cases = [
        ("lane", stencil_source("i, j + 1")),
        ("single-lane", SINGLE_LANE_SOURCE.to_owned()),
        ("grid-reduction", GRID_REDUCTION_SOURCE.to_owned()),
        ("identity-sum", CLUSTER_IDENTITY_SUM_SOURCE.to_owned()),
    ];
    for backend in [
        DeviceImageBackend::MetalSpanned,
        DeviceImageBackend::CudaSpanned,
    ] {
        for (name, source) in &cases {
            let (image, omitted, _, _) =
                image_for_backend(&format!("spanned-kir-only-{name}"), source, backend);
            assert!(omitted.is_empty(), "{backend:?} {name}: {omitted:?}");
            assert!(!image.kernels.is_empty(), "{backend:?} {name}");
            let entries: BTreeSet<String> = image
                .kernels
                .iter()
                .map(|(_, unit)| unit.entry.clone())
                .collect();
            assert_eq!(
                image.kir_owned, entries,
                "{backend:?} {name}: KIR owns every kernel"
            );
            assert!(
                image.artifact.is_empty(),
                "{backend:?} {name}: no old body or support stage: {}",
                String::from_utf8_lossy(&image.artifact)
            );
            assert!(image.lane_ranges.is_empty(), "{backend:?} {name}");
            assert!(image.slab_origins.is_empty(), "{backend:?} {name}");
        }
    }
}

/// The proven identity-sum fact is analysis of the original MIR, not a property of an emitted
/// support stage: the spanned image keeps it with the stages gone.
#[test]
fn a_spanned_image_keeps_the_identity_sum_fact_with_no_support_stage() {
    for backend in [
        DeviceImageBackend::MetalSpanned,
        DeviceImageBackend::CudaSpanned,
    ] {
        let (image, omitted, named, _) =
            image_for_backend("spanned-identity-sum", CLUSTER_IDENTITY_SUM_SOURCE, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let function = id_of(&named, "total");
        assert_eq!(image.identity_sums.get(&function), Some(&0), "{backend:?}");
        assert!(image.artifact.is_empty(), "{backend:?}");
    }
}

mod sequence_refusal_law {
    use super::*;
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
        KernelLaunchPlan,
    };
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;
    use radix_types::{NumericWidth, Primitive};

    const FUNCTION: MirFunctionId = MirFunctionId(1);

    /// One unit whose resources are `(buffer id, access)` in the given order.
    fn unit(entry: &str, resources: &[(u32, MirKernelResourceAccess)]) -> KernelUnit {
        let mut types = radix::module::semantic::TypeTable::new();
        let element_ty =
            MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
        KernelUnit {
            function: FUNCTION,
            entry: entry.to_owned(),
            library_operation: LibraryOperation::Generated,
            plan: CollectionKernelPlan::Elementwise,
            resources: resources
                .iter()
                .enumerate()
                .map(|(position, (id, access))| DeviceResource {
                    buffer: BufferIdentity {
                        id: BufferId(*id),
                        name: format!("b{id}"),
                        role: BufferRole::Input,
                        storage: MirTensorStorageLayout::DeviceHandle,
                        lifetime: BufferLifetime::PerProgram,
                    },
                    version: BufferVersion {
                        version: 1,
                        element_ty,
                        element_count: 4,
                        shape: Some(vec![4]),
                        reduced_projection: None,
                    },
                    binding: Binding {
                        group: 0,
                        binding: position as u32,
                    },
                    access: *access,
                })
                .collect(),
            launch: KernelLaunchPlan {
                workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
                dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
                workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
            },
        }
    }

    fn supported() -> (KernelUnit, KernelUnit) {
        use MirKernelResourceAccess::{Read, Write};
        (
            unit("first", &[(0, Read), (1, Write)]),
            unit("second", &[(1, Read), (2, Write), (3, Write)]),
        )
    }

    fn refusal(
        units: &[&KernelUnit],
        genus: &BTreeMap<String, Vec<GenusArg>>,
        arity: Option<usize>,
        row: &[u32],
    ) -> Option<String> {
        let row: Vec<BufferId> = row.iter().copied().map(BufferId).collect();
        sequence_refusal(units, genus, arity, &row)
    }

    #[test]
    fn a_supported_sequence_with_a_complete_tuple_row_is_not_refused() {
        let (first, second) = supported();
        let none = BTreeMap::new();
        assert_eq!(refusal(&[&first, &second], &none, Some(2), &[3, 2]), None);
        // A tuple of any arity resolves, including a one-element tuple.
        assert_eq!(refusal(&[&first, &second], &none, Some(1), &[2]), None);
        // A non-tuple return needs no row.
        assert_eq!(refusal(&[&first, &second], &none, None, &[]), None);
    }

    #[test]
    fn a_single_unit_is_never_refused() {
        use MirKernelResourceAccess::ReadWrite;
        let only = unit("only", &[(0, ReadWrite)]);
        assert_eq!(refusal(&[&only], &BTreeMap::new(), Some(2), &[]), None);
    }

    #[test]
    fn an_unresolved_tuple_row_is_refused() {
        let (first, second) = supported();
        let none = BTreeMap::new();
        // No row at all (the tuple was not a plain construct of locals).
        assert!(refusal(&[&first, &second], &none, Some(2), &[]).is_some());
        // A partial row (one element has no producing unit buffer).
        assert!(refusal(&[&first, &second], &none, Some(2), &[2]).is_some());
        // A row longer than the tuple is not a match either.
        assert!(refusal(&[&first, &second], &none, Some(1), &[2, 3]).is_some());
    }

    #[test]
    fn a_readwrite_resource_in_a_sequence_is_refused() {
        use MirKernelResourceAccess::{Read, ReadWrite, Write};
        let (first, _) = supported();
        let cached = unit("cached", &[(1, Read), (2, ReadWrite), (3, Write)]);
        let reason = refusal(&[&first, &cached], &BTreeMap::new(), None, &[]);
        assert!(reason.is_some_and(|reason| reason.contains("cached")));
    }

    #[test]
    fn a_read_after_a_write_in_a_sequence_is_refused() {
        use MirKernelResourceAccess::{Read, Write};
        let (first, _) = supported();
        let late = unit("late", &[(1, Read), (2, Write), (0, Read)]);
        let reason = refusal(&[&first, &late], &BTreeMap::new(), None, &[]);
        assert!(reason.is_some_and(|reason| reason.contains("late")));
    }

    #[test]
    fn struct_parameters_in_a_sequence_are_refused() {
        let (first, second) = supported();
        let genus = BTreeMap::from([(
            "second".to_owned(),
            vec![GenusArg {
                binding: 0,
                param_index: 0,
                layout: MirStructLayout {
                    fields: Vec::new(),
                    size: 0,
                    align: 1,
                },
            }],
        )]);
        let reason = refusal(&[&first, &second], &genus, None, &[]);
        assert!(reason.is_some_and(|reason| reason.contains("second")));
        // An empty genus row (a kernel with none) does not refuse.
        let empty = BTreeMap::from([("second".to_owned(), Vec::new())]);
        assert_eq!(refusal(&[&first, &second], &empty, None, &[]), None);
    }
}

/// A forward kernel with a multi-recipe body and its backward companion build
/// as ordered unit sequences on Metal (no `clang` needed). The supported
/// shape is not refused, the companion's gradient tuple resolves to a result
/// row of its arity, and every unit's entry stays declared and emitted.
#[test]
fn a_decomposed_training_model_keeps_every_unit_entry_and_resolves_its_rows() {
    let (image, omitted, named, _) = image_for_backend(
        "metal-training-sequence",
        r#"@ kernel
@ public { }
@ radix lane "air"
@ radix backward "loss_backward"
fn loss(tf32[2, 3] x, tf32[3, 4] w, tf32[4] b, tf32[2, 4] target) → f32 {
    let tf32[2, 4] mm ← x.matmul(w)
    let tf32[2, 4] biased ← mm.added_bias(b)
    let tf32[2, 4] activated ← biased.gelu()
    let tf32[2, 4] residual ← activated - target
    return (residual ⊙ residual).mean()
}"#,
        DeviceImageBackend::Metal,
    );
    let forward = id_of(&named, "loss");
    let companion = id_of(&named, "loss_backward");
    assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
    let units_of = |function: MirFunctionId| {
        image
            .kernels
            .iter()
            .filter(|(id, _)| *id == function)
            .count()
    };
    assert!(units_of(forward) > 1, "the forward decomposes");
    assert!(units_of(companion) > 1, "the companion decomposes");
    // Generated entry IDs are per-build; every launched entry of a decomposed
    // function carries its origin's source name, including companion names.
    for (function, unit) in &image.kernels {
        let expected = if *function == forward {
            "loss"
        } else if *function == companion {
            "loss_backward"
        } else {
            continue;
        };
        for name in radix_kir_lower::device_program::launch_geometry::launched_entries(unit) {
            assert_eq!(
                image.entry_sources.get(&name).map(String::as_str),
                Some(expected),
                "{} stays attributed to {}",
                name,
                expected
            );
        }
    }
    assert!(
        image.refused.is_empty(),
        "the supported sequences are not refused: {:?}",
        image.refused
    );
    let row = image
        .result_buffers
        .get(&companion)
        .expect("the companion's gradient tuple resolves to a result row");
    assert_eq!(row.len(), 4, "one buffer per gradient: {row:?}");
    // Every unit's entry is declared to the module and emitted in the artifact.
    let source = String::from_utf8(image.artifact.clone()).expect("MSL is text");
    assert_eq!(image.entries.len(), image.kernels.len());
    for (_, unit) in &image.kernels {
        assert!(image.entries.contains(&unit.entry), "{}", unit.entry);
        assert!(source.contains(&unit.entry), "{}", unit.entry);
    }
}

/// The tiny-linear workload kernels store `x⋅W + b` (rung 1) and its relu
/// (rung 2) into the explicit output parameter `y`. The matmul plan accepts
/// the bias as a fused-tail operand, so each kernel stays one whole unit whose
/// output is `y`; decomposing it bound the matmul result as the output instead
/// and the add and relu were dropped from the device body.
#[test]
fn tiny_linear_device_kernels_keep_the_fused_tail_and_the_output_parameter() {
    for (package, relu) in [
        ("tiny-linear-device", false),
        ("tiny-linear-device-relu", true),
    ] {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/product/tensor-fragment")
            .join(package);
        let config = radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif);
        super::super::super::mir::with_check_lowered_package_mir(&config, &dir, |lowered| {
            let (image, omitted, _) =
                device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                    .expect("the image builds");
            assert!(
                omitted.is_empty(),
                "{package}: nothing omitted: {omitted:?}"
            );
            assert_eq!(image.kernels.len(), 1, "{package}: one whole kernel");
            let (_, unit) = &image.kernels[0];
            let outputs: Vec<&str> = unit
                .resources
                .iter()
                .filter(|resource| resource.access == MirKernelResourceAccess::Write)
                .map(|resource| resource.buffer.name.as_str())
                .collect();
            assert_eq!(outputs, ["y"], "{package}: the output is the `y` parameter");
            let source = String::from_utf8(image.artifact.clone()).expect("MSL is text");
            assert!(
                source.contains("_in[out_idx]"),
                "{package}: the device body reads the bias:\n{source}"
            );
            assert_eq!(
                source.contains("max("),
                relu,
                "{package}: the relu is in the device body exactly for rung 2:\n{source}"
            );
        })
        .expect("the package lowers");
    }
}

/// The names of the written resources of one kernel unit, in binding order.
fn written_resource_names(unit: &KernelUnit) -> Vec<&str> {
    unit.resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .map(|resource| resource.buffer.name.as_str())
        .collect()
}

/// `y ⇇ (x⋅W)⋅V + b` has two matmul recipes, so it decomposes into one kernel
/// per matmul. The first stores the carried product `c`; the final kernel is
/// the indexed-view kernel the source is, so its output is the declared output
/// parameter `y` and the bias add behind its matmul stays in the device body.
/// Decomposition used to bind the second matmul's result local as the output:
/// the store to `y` and the tail were dropped and `y` kept its zeros.
#[test]
fn two_matmul_device_kernels_store_the_final_tail_into_the_output_parameter() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product/tensor-fragment/tiny-linear-device-two-matmul");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    super::super::super::mir::with_check_lowered_package_mir(&config, &dir, |lowered| {
        let (image, omitted, _) =
            device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("the image builds");
        assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
        assert_eq!(image.kernels.len(), 2, "one kernel per matmul");
        assert_eq!(written_resource_names(&image.kernels[0].1), ["c"]);
        assert_eq!(
            written_resource_names(&image.kernels[1].1),
            ["y"],
            "the final kernel's output is the `y` parameter"
        );
        let source = String::from_utf8(image.artifact.clone()).expect("MSL is text");
        let (first, last) = source
            .split_once("kernel void k0__1(")
            .expect("the final kernel is in the artifact");
        assert!(
            !first.contains("_in[out_idx]"),
            "the first kernel is the bare matmul:\n{first}"
        );
        assert!(
            last.contains("_in[out_idx]"),
            "the final kernel reads the bias at the output index:\n{last}"
        );
    })
    .expect("the package lowers");
}

const EMPTY_REDUCTION_SOURCE: &str = r"@ kernel
@ public
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {
    out[0] ← reduce via max from src at [i, j] thread lane let v { return v } coalesce 7.5
}

main {
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    mx(src, mut out)
}
";

/// A whole-grid reduction whose whole body is the reduction and one store of
/// its result carries that store as a plain fact, on every backend that
/// builds an image: the `coalesce` constant and the output cell. The
/// dispatcher writes it, without a launch, when the source is empty.
#[test]
fn a_grid_reduction_carries_its_empty_source_store() {
    use super::empty_reduction::{EmptyFallback, EmptyReduction};
    for backend in [DeviceImageBackend::Metal, DeviceImageBackend::Cpu] {
        let (image, omitted, _, _) =
            image_for_backend("empty-store", EMPTY_REDUCTION_SOURCE, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let entry = &image.kernels[0].1.entry;
        assert_eq!(
            image.empty_reductions.get(entry),
            Some(&EmptyReduction {
                output_resource: 1,
                element: 0,
                fallback: EmptyFallback::Float(7.5),
            }),
            "{backend:?}: {:?}",
            image.empty_reductions
        );
    }
}

/// A boolean quantifier's empty source answers from its identity without a
/// launch: `all` over nothing is true and `any` is false.
#[test]
fn a_boolean_grid_reduction_carries_its_empty_identity_store() {
    use super::empty_reduction::{EmptyFallback, EmptyReduction};
    for (operator, identity) in [("all", true), ("any", false)] {
        let source = format!(
            r"@ kernel
@ public
fn every<size H, size W>(tensor<bool, [H, W]> flags, mut tensor<bool, [4]> out) → void {{
    out[0] ← reduce via {operator} from flags at [i, j] thread lane let v {{ return v }}
}}

main {{
    let list<bool> cells ← [true, false, true, false, true, false, true, false, true, false, true, false]
    let tensor<bool, [3, 4]> flags ← cells ↦ tensor<bool, [3, 4]>
    let list<bool> seed ← [false, false, false, false]
    mut tensor<bool, [4]> out ← seed ↦ tensor<bool, [4]>
    every(flags, mut out)
}}
"
        );
        // A boolean quantifier's empty source answers from its identity on the
        // host CPU route, with no launch.
        for backend in [DeviceImageBackend::Cpu] {
            let (image, omitted, _, _) = image_for_backend("empty-bool", &source, backend);
            assert!(omitted.is_empty(), "{operator} {backend:?}: {omitted:?}");
            let entry = &image.kernels[0].1.entry;
            assert_eq!(
                image.empty_reductions.get(entry),
                Some(&EmptyReduction {
                    output_resource: 1,
                    element: 0,
                    fallback: EmptyFallback::Bool(identity),
                }),
                "{operator} {backend:?}: {:?}",
                image.empty_reductions
            );
        }
    }
}

#[test]
fn an_optional_arg_reduction_carries_none_for_an_empty_source() {
    use super::empty_reduction::{EmptyFallback, EmptyReduction};
    let source = r"@ kernel
@ public
fn t_argmax(tf32[0] a) → i32 ∪ none {
    return reduce via argmax from a at [i] thread lane let s {
        return s
    }
}

main {
    let tf32[0] a ← empty
    print t_argmax(a)
}
";
    for backend in [DeviceImageBackend::Cpu, DeviceImageBackend::Metal] {
        let (image, omitted, _, _) = image_for_backend("empty-optional-argmax", source, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let entry = &image.kernels[0].1.entry;
        assert_eq!(
            image.empty_reductions.get(entry),
            Some(&EmptyReduction {
                output_resource: 1,
                element: 0,
                fallback: EmptyFallback::None,
            }),
            "{backend:?}: {:?}",
            image.empty_reductions
        );
        let result_layout = image
            .result_layouts
            .get(entry)
            .expect("the ungrouped reduction records its result layout");
        assert!(
            result_layout.is_optional(),
            "{backend:?}: {result_layout:?}"
        );
        assert_eq!(
            result_layout.shape,
            radix_mir::abi::MirKernelResultShape::Scalar,
            "{backend:?}: {result_layout:?}"
        );
    }
}

/// Anything past the plain store means skipping the launch would skip work
/// (here a second store), so the kernel carries no fact and an empty source
/// stays refused rather than half done.
#[test]
fn a_grid_reduction_with_a_longer_body_carries_no_empty_source_store() {
    let source =
        EMPTY_REDUCTION_SOURCE.replace("coalesce 7.5\n}", "coalesce 7.5\n    out[1] ← 3.0\n}");
    let (image, omitted, _, _) =
        image_for_backend("empty-store-long", &source, DeviceImageBackend::Metal);
    assert!(omitted.is_empty(), "{omitted:?}");
    assert_eq!(image.kernels.len(), 1);
    assert!(
        matches!(
            image.kernels[0].1.plan,
            radix_kir_lower::kernel_plan::CollectionKernelPlan::GridReduce { .. }
        ),
        "{:?}",
        image.kernels[0].1.plan
    );
    assert!(
        image.empty_reductions.is_empty(),
        "{:?}",
        image.empty_reductions
    );
    // The staged combination launch carries the same origin source as its base entry.
    let unit = &image.kernels[0].1;
    let combine =
        radix_kir_lower::device_program::launch_geometry::grid_reduce_combine_entry(&unit.entry);
    assert_eq!(
        image.entry_sources.get(&combine),
        image.entry_sources.get(&unit.entry),
        "the combine stage of {} is attributed",
        unit.entry
    );
}

/// A negative literal fallback lowers as `neg` of a constant; the store fact folds it.
#[test]
fn a_grid_reduction_carries_a_negative_empty_source_store() {
    use super::empty_reduction::{EmptyFallback, EmptyReduction};
    let source = EMPTY_REDUCTION_SOURCE.replace("coalesce 7.5", "coalesce -7.5");
    let (image, omitted, _, _) =
        image_for_backend("empty-store-neg", &source, DeviceImageBackend::Metal);
    assert!(omitted.is_empty(), "{omitted:?}");
    let entry = &image.kernels[0].1.entry;
    assert_eq!(
        image.empty_reductions.get(entry),
        Some(&EmptyReduction {
            output_resource: 1,
            element: 0,
            fallback: EmptyFallback::Float(-7.5)
        }),
        "{:?}",
        image.empty_reductions
    );
}

/// These CUDA proof kernels remain admissible on the host-backed CPU device used by clif-jit.
#[test]
fn cuda_proof_kernels_are_admitted_by_the_clif_cpu_image() {
    for (name, source) in [
        (
            "addita-proof",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel addita(tf32[256] a, tf32[256] b) → tf32[256] {\n    return a + b\n}\n",
        ),
        (
            "summa-proof",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel summa(tf32[256] a) → f32 {\n    return a.sum()\n}\n",
        ),
    ] {
        let (image, omitted, _, _) = image_for_backend(name, source, DeviceImageBackend::Cpu);
        assert_eq!(
            image.kernels.len(),
            1,
            "{name} must have an executable CPU kernel; omitted: {omitted:?}"
        );
        assert!(omitted.is_empty(), "{name} omitted on CPU: {omitted:?}");
    }
}

#[test]
fn fused_local_softmax_stays_one_kernel() {
    let (image, omitted, named, _) = image_for(
        "fused-local-softmax",
        include_str!("../../../../corpus/product/kernel-fused-softmax/src/main.fab"),
    );
    assert!(omitted.is_empty(), "omitted: {omitted:?}");
    let fused = named
        .iter()
        .find(|(_, name)| name.starts_with("fused"))
        .expect("fused instance")
        .0;
    let units: Vec<_> = image
        .kernels
        .iter()
        .filter(|(id, _)| *id == fused)
        .collect();
    assert_eq!(units.len(), 1, "the expression must stay fused");
    assert_eq!(
        units[0].1.resources.len(),
        3,
        "only s, m and p are resources"
    );
    assert!(image.param_buffers[&fused].iter().all(Option::is_some));
    let fill = named
        .iter()
        .find(|(_, name)| name.starts_with("fill"))
        .expect("fill instance")
        .0;
    let fill_unit = &image.kernels.iter().find(|(id, _)| *id == fill).unwrap().1;
    assert_eq!(
        &image.param_buffers[&fill][..2],
        &[
            Some(fill_unit.resources[0].buffer.id),
            Some(fill_unit.resources[1].buffer.id),
        ],
        "the writable tensor at binding zero precedes the scalar read at binding one"
    );
}

/// `y ⇇ x ⋅ wt` over `let _ wt ← w.transpose()`: the Metal and CUDA images (including the
/// spanned CUDA image) read `w` out-major in one product launch; the spanned Metal and CPU
/// images keep the transpose as its own recipe writing a temporary the product reads (two
/// launches, the product's right operand row-major).
fn transposed_view_product_plans(
    name: &str,
    rows: u32,
    cols: u32,
    backend: DeviceImageBackend,
) -> (Vec<CollectionKernelPlan>, String) {
    let source = format!(
        "@ kernel
@ public
fn product_t(tensor<f32, [{rows}, 16]> x, tensor<f32, [{cols}, 16]> w, mut tensor<f32, [{rows}, {cols}]> y) → void {{
    let _ wt ← w.transpose()
    y ⇇ x ⋅ wt
}}"
    );
    let (image, omitted, _, _) = image_for_backend(name, &source, backend);
    assert!(omitted.is_empty(), "{omitted:?}");
    let plans = image
        .kernels
        .iter()
        .map(|(_, unit)| unit.plan.clone())
        .collect();
    (plans, String::from_utf8_lossy(&image.artifact).into_owned())
}

#[test]
fn a_transposed_view_product_is_one_out_major_launch_on_msl() {
    let (plans, _) =
        transposed_view_product_plans("resident-t-metal", 8, 4, DeviceImageBackend::Metal);
    assert!(
        matches!(
            plans.as_slice(),
            [CollectionKernelPlan::TiledMatMul(plan)] if plan.right_transposed
        ),
        "one out-major product launch, got {plans:?}"
    );
}

#[test]
fn a_transposed_view_product_is_one_out_major_launch_on_a_spanned_cuda_image() {
    // The spanned CUDA split owns the weight's rows (the output columns) as a slab, so it reads
    // `w` out-major in one launch rather than materialising a transpose temporary.
    let (plans, _) =
        transposed_view_product_plans("resident-t-spanned", 8, 4, DeviceImageBackend::CudaSpanned);
    assert!(
        matches!(
            plans.as_slice(),
            [CollectionKernelPlan::TiledMatMul(plan)] if plan.right_transposed
        ),
        "spanned: one out-major product launch, got {plans:?}"
    );
}

#[test]
fn shared_input_gemv_images_keep_all_outputs_in_one_unit_on_metal_and_cpu() {
    const SOURCE: &str = include_str!("shared_gemv_fixture.fab");
    for backend in [
        DeviceImageBackend::Metal,
        DeviceImageBackend::Cpu,
        DeviceImageBackend::Cuda,
        DeviceImageBackend::Amd,
    ] {
        let (image, omitted, named, _) = image_for_backend("shared-input-gemv", SOURCE, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let id = id_of(&named, "shared");
        let units: Vec<_> = image.kernels.iter().filter(|(f, _)| *f == id).collect();
        assert_eq!(units.len(), 1);
        let unit = &units[0].1;
        let CollectionKernelPlan::SharedInputGemv(plan) = &unit.plan else {
            panic!("expected shared-input GEMV: {:?}", unit.plan)
        };
        assert_eq!(plan.input, 2);
        assert_eq!(plan.width, 7);
        assert_eq!(
            plan.products
                .iter()
                .map(|p| (p.weight, p.output, p.rows))
                .collect::<Vec<_>>(),
            [(1, 0, 9), (4, 3, 3)]
        );
        // The image states the plan's own launch; a Metal fill is KIR's, at the launch.
        let tiles = 3;
        assert_eq!(
            unit.launch.workgroup_count,
            radix_mir::MirKernelWorkgroupCount {
                x: 1,
                y: tiles,
                z: 1
            }
        );
        assert_eq!(written_resource_names(unit), ["y", "z"]);
        let shapes: Vec<_> = unit
            .resources
            .iter()
            .map(|r| r.version.shape.clone().expect("static shape"))
            .collect();
        let geometry =
            radix_kir_lower::device_program::launch_geometry::geometry_for_call(unit, &shapes)
                .expect("valid shapes");
        assert_eq!(geometry.grid, [1, u32::try_from(tiles).unwrap(), 1]);
        assert_eq!(geometry.block, [8, 8, 1]);
        let mut wrong = shapes;
        wrong[2] = vec![6];
        assert!(
            radix_kir_lower::device_program::launch_geometry::geometry_for_call(unit, &wrong)
                .is_err()
        );
    }
}

#[test]
fn shared_input_gemv_keeps_spanned_targets_decomposed() {
    // A fused shared-input program runs on the first partition only, so the
    // spanned images keep the per-output decomposed products.
    for backend in [
        DeviceImageBackend::CudaSpanned,
        DeviceImageBackend::MetalSpanned,
    ] {
        let (image, omitted, named, _) = image_for_backend(
            "shared-input-gemv-spanned",
            include_str!("shared_gemv_fixture.fab"),
            backend,
        );
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let id = id_of(&named, "shared");
        let units: Vec<_> = image.kernels.iter().filter(|(f, _)| *f == id).collect();
        assert_eq!(units.len(), 2, "{backend:?}");
        assert!(
            units
                .iter()
                .all(|(_, u)| matches!(u.plan, CollectionKernelPlan::TiledMatMul(_))),
            "{backend:?}"
        );
    }
}

#[test]
fn shared_input_gemv_requires_the_same_vector() {
    let source = include_str!("shared_gemv_fixture.fab")
        .replace("tf32[3, 7] b)", "tf32[3, 7] b, tf32[7] other)")
        .replace("z ⇇ b ⋅ x", "z ⇇ b ⋅ other")
        .replace("mut z, b)", "mut z, b, x)");
    let (image, omitted, named, _) = image_for("different-input-gemvs", &source);
    assert!(omitted.is_empty(), "{omitted:?}");
    let id = id_of(&named, "shared");
    assert_eq!(image.kernels.iter().filter(|(f, _)| *f == id).count(), 2);
}

#[test]
fn lane_accumulator_product_stages_tiles_and_nonzero_falls_back() {
    let source = r#"@ kernel
@ public
fn product(tensor<f32, [3, 7]> x, tensor<f32, [7, 5]> w, mut tensor<f32, [3, 5]> y) → void {
    for from y at [r, c] thread lane let old {
        mut f32 acc ← 0.0
        for exclusive 7 let k {
            acc ← acc + x[[r, k]] * w[[k, c]]
        }
        y[[r, c]] ← acc
    }
}
main {
    let tensor<f32, [3, 7]> x ← tf32[3, 7] {}
    let tensor<f32, [7, 5]> w ← tf32[7, 5] {}
    mut tensor<f32, [3, 5]> y ← tf32[3, 5] {}
    product(x, w, mut y)
    print y[[0, 0]]
}"#;
    let (image, omitted, named, _) = image_for("lane-accumulator-product", source);
    assert!(omitted.is_empty(), "{omitted:?}");
    let id = id_of(&named, "product");
    let (_, unit) = image
        .kernels
        .iter()
        .find(|(function, _)| *function == id)
        .expect("product unit");
    let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan else {
        panic!("expected tiled product, got {:?}", unit.plan);
    };
    assert_eq!((plan.m, plan.k, plan.n), (3, 7, 5));
    assert!(plan.shared_memory.shared_a.slot_count > 0);
    assert!(plan.shared_memory.shared_b.slot_count > 0);
    assert!(plan.barriers.len() >= 2);

    let side_effect = source
        .replace(
            "mut tensor<f32, [3, 5]> y) → void",
            "mut tensor<f32, [3, 5]> y, mut tensor<f32, [3, 5]> z) → void",
        )
        .replace(
            "        y[[r, c]] ← acc",
            "        z[[r, c]] ← acc + 2.0\n        y[[r, c]] ← acc",
        )
        .replace(
            "    product(x, w, mut y)",
            "    mut tensor<f32, [3, 5]> z ← tf32[3, 5] {}\n    product(x, w, mut y, mut z)",
        );
    let (image, omitted, named, _) = image_for("lane-accumulator-side-effect", &side_effect);
    assert!(omitted.is_empty(), "{omitted:?}");
    let id = id_of(&named, "product");
    let (_, unit) = image
        .kernels
        .iter()
        .find(|(function, _)| *function == id)
        .expect("product unit");
    assert!(
        matches!(unit.plan, CollectionKernelPlan::LaneGrid { .. }),
        "{:?}",
        unit.plan
    );

    let fallback = source.replace("acc ← 0.0", "acc ← 1.0");
    let (image, omitted, named, _) = image_for("lane-accumulator-nonzero", &fallback);
    assert!(omitted.is_empty(), "{omitted:?}");
    let id = id_of(&named, "product");
    let (_, unit) = image
        .kernels
        .iter()
        .find(|(function, _)| *function == id)
        .expect("product unit");
    assert!(
        matches!(unit.plan, CollectionKernelPlan::LaneGrid { .. }),
        "{:?}",
        unit.plan
    );
}

/// A computed prefix, a transpose and a pointwise tail are three units in the
/// run route's image: the elementwise prefix, the bare transpose it feeds and
/// the elementwise tail that stores the output.
#[test]
fn a_staged_transpose_body_is_three_kernels_in_the_run_image() {
    let (image, omitted, _, _) = image_for_backend(
        "staged-transpose-image",
        r"@ kernel
@ public
fn staged(tensor<f32, [2, 3]> a, tensor<f32, [2, 3]> b, mut tensor<f32, [3, 2]> o) → void {
    let _ t ← a ⊙ b
    let _ f ← t.transpose()
    o ⇇ f ⊙ f
}",
        DeviceImageBackend::Metal,
    );
    assert!(omitted.is_empty(), "{omitted:?}");
    let plans: Vec<CollectionKernelPlan> = image
        .kernels
        .iter()
        .map(|(_, unit)| unit.plan.clone())
        .collect();
    assert!(
        matches!(
            plans.as_slice(),
            [
                CollectionKernelPlan::Elementwise,
                CollectionKernelPlan::Transpose(_),
                CollectionKernelPlan::Elementwise
            ]
        ),
        "prefix, transpose and tail, got {plans:?}"
    );
}
