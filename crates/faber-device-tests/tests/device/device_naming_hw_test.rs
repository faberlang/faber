//! Device naming (gpu-reset A1 blockers 1, 2 and 6): `corpus/device/c4-naming`.
//!
//! One package carries the three defects the A1 row-op rungs found: a generic
//! lane kernel called at two static shapes (one MSL entry per specialization),
//! two kernels whose same-named parameters have equal element counts and
//! different shapes (never one buffer), and parameters named like MSL keywords
//! (`half`, `float`, `kernel`, `device`). The structure tests lower and emit
//! without a device; the hardware test compares Metal against the sequential
//! oracle (`faber run --device cpu`) and skips without a Metal device.

use crate::package::device::image::DeviceImage;
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use crate::package::with_lowered_package_mir;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn naming_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join("c4-naming")
}

fn naming_image() -> (DeviceImage, Vec<(radix_mir::MirFunctionId, String)>) {
    naming_image_of(&naming_package())
}

fn naming_image_of(package: &Path) -> (DeviceImage, Vec<(radix_mir::MirFunctionId, String)>) {
    let config = Config::default().with_target(Target::MirClif);
    with_lowered_package_mir(&config, package, |lowered| {
        let named = lowered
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
        let (image, omitted, _timing) =
            device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("the image builds");
        assert!(omitted.is_empty(), "every kernel lowers: {omitted:?}");
        (image, named)
    })
    .expect("the package lowers")
}

/// Every specialization of the generic `bump` kernel has its own `k<id>`
/// entry: the entries are unique, each is named from its MIR function id and
/// never from the source spelling, and both are KIR-owned.
#[test]
fn each_kernel_specialization_has_a_unique_entry() {
    let (image, named) = naming_image();
    let unique: BTreeSet<&String> = image.entries.iter().collect();
    assert_eq!(unique.len(), image.entries.len(), "{:?}", image.entries);
    let bumps: Vec<&String> = image
        .kernels
        .iter()
        .filter(|(function, _)| {
            named
                .iter()
                .any(|(id, name)| id == function && name == "bump")
        })
        .map(|(_, unit)| &unit.entry)
        .collect();
    assert_eq!(bumps.len(), 2, "two specializations: {:?}", image.entries);
    assert_ne!(bumps[0], bumps[1], "distinct entries: {bumps:?}");
    for entry in &bumps {
        let digits = entry.strip_prefix('k').unwrap_or("");
        assert!(
            !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()),
            "entry is k<id>: {entry:?}"
        );
        assert!(
            !entry.contains("bump"),
            "entry is source-independent: {entry:?}"
        );
    }
    // The Metal image owns every kernel: KIR prints each entry, so the image carries no text.
    assert!(image.artifact.is_empty());
    for entry in &bumps {
        assert!(image.kir_owned.contains(*entry), "KIR owns {entry:?}");
    }
}

/// Same-named parameters with equal element counts and different shapes
/// (`twice`: 3x8, `thrice`: 4x6) never share a program buffer.
#[test]
fn same_named_equal_count_slots_of_different_shapes_never_share_a_buffer() {
    let (image, named) = naming_image();
    let buffers_of = |name: &str| -> BTreeSet<u32> {
        image
            .kernels
            .iter()
            .filter(|(function, _)| {
                named
                    .iter()
                    .any(|(id, candidate)| id == function && candidate == name)
            })
            .flat_map(|(_, unit)| unit.resources.iter().map(|r| r.buffer.id.0))
            .collect()
    };
    let twice = buffers_of("twice");
    let thrice = buffers_of("thrice");
    assert!(!twice.is_empty() && !thrice.is_empty());
    assert!(twice.is_disjoint(&thrice), "{twice:?} vs {thrice:?}");
}

/// Same-named parameters with the same shape in two different kernels
/// (`twice`, `twice_again`: both `src`/`dst` of 3x8) never share a program
/// buffer: a `SingleRun` program owns each kernel's slots.
#[test]
fn same_named_same_shape_slots_of_different_kernels_never_share_a_buffer() {
    let (image, named) = naming_image();
    let buffers_of = |name: &str| -> BTreeSet<u32> {
        image
            .kernels
            .iter()
            .filter(|(function, _)| {
                named
                    .iter()
                    .any(|(id, candidate)| id == function && candidate == name)
            })
            .flat_map(|(_, unit)| unit.resources.iter().map(|r| r.buffer.id.0))
            .collect()
    };
    let twice = buffers_of("twice");
    let again = buffers_of("twice_again");
    assert_eq!(twice.len(), 2, "{twice:?}");
    assert_eq!(again.len(), 2, "{again:?}");
    assert!(twice.is_disjoint(&again), "{twice:?} vs {again:?}");
}

/// Keyword parameter names never reach the emitted source: no `kw_` spelling
/// and no buffer declared with a bare keyword in the text the Metal printer
/// writes for the package.
#[test]
fn keyword_parameter_names_do_not_reach_the_msl() {
    let msl = crate::package::device::kir_print_test_support::printed_device_text(
        &naming_package(),
        &radix_kir::Target::metal(),
    )
    .expect("the Metal printer writes text");
    assert!(!msl.contains("kw_"), "no mangled spelling in the MSL");
    for word in ["half", "float", "kernel", "device"] {
        for qualifier in ["device const float*", "device float*"] {
            assert!(
                !msl.contains(&format!("{qualifier} {word} ")),
                "{qualifier} {word}"
            );
        }
    }
}

/// One buffer-sharing group: the (kernel name, ordinal among same-named
/// specializations, resource slot) positions bound to one program buffer.
type SlotGroup = BTreeSet<(String, usize, usize)>;

/// The buffer partition of an image by kernel and slot position, with every
/// buffer id and parameter name erased.
fn buffer_partition(
    image: &DeviceImage,
    named: &[(radix_mir::MirFunctionId, String)],
) -> BTreeSet<SlotGroup> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut groups: BTreeMap<u32, SlotGroup> = BTreeMap::new();
    for (function, unit) in &image.kernels {
        let name = named
            .iter()
            .find(|(id, _)| id == function)
            .map(|(_, name)| name.clone())
            .expect("every kernel is named");
        let ordinal = *seen
            .entry(name.clone())
            .and_modify(|n| *n += 1)
            .or_insert(0);
        for (slot, resource) in unit.resources.iter().enumerate() {
            groups
                .entry(resource.buffer.id.0)
                .or_default()
                .insert((name.clone(), ordinal, slot));
        }
    }
    groups.into_values().collect()
}

/// The group that holds `kernel`'s `slot` (first specialization).
fn group_of<'a>(partition: &'a BTreeSet<SlotGroup>, kernel: &str, slot: usize) -> &'a SlotGroup {
    partition
        .iter()
        .find(|group| group.contains(&(kernel.to_owned(), 0, slot)))
        .unwrap_or_else(|| panic!("no buffer for {kernel} slot {slot}"))
}

/// A scratch copy of the naming package with its source text rewritten.
struct ScratchPackage {
    root: PathBuf,
}

impl ScratchPackage {
    fn new(tag: &str, rewrite: impl FnOnce(String) -> String) -> Self {
        let root = std::env::temp_dir().join(format!("nj4-naming-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).expect("scratch dirs");
        let package = naming_package();
        std::fs::copy(package.join("faber.toml"), root.join("faber.toml")).expect("manifest");
        let source = std::fs::read_to_string(package.join("src/main.fab")).expect("source");
        std::fs::write(root.join("src/main.fab"), rewrite(source)).expect("scratch source");
        Self { root }
    }
}

impl Drop for ScratchPackage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Replace `from` by `to` in `source`, asserting `from` occurs exactly once.
fn replace_once(source: String, from: &str, to: &str) -> String {
    assert_eq!(
        source.matches(from).count(),
        1,
        "one occurrence of {from:?}"
    );
    source.replace(from, to)
}

/// The naming source with `twice_again` fed by `twice`'s output (`co`).
fn chained(source: String) -> String {
    replace_once(source, "twice_again(e, mut eo)", "twice_again(co, mut eo)")
}

/// `twice_again` and `thrice` with every parameter renamed.
fn renamed(source: String) -> String {
    let source = replace_once(
        source,
        "kernel twice_again(tensor<f32, [3, 8]> src, mut tensor<f32, [3, 8]> dst) → void {\n    for from src at [i, j] thread lane let v {\n        dst[[i, j]] ← v * 5.0",
        "kernel twice_again(tensor<f32, [3, 8]> in_a, mut tensor<f32, [3, 8]> out_a) → void {\n    for from in_a at [i, j] thread lane let v {\n        out_a[[i, j]] ← v * 5.0",
    );
    replace_once(
        source,
        "kernel thrice(tensor<f32, [4, 6]> src, mut tensor<f32, [4, 6]> dst) → void {\n    for from src at [i, j] thread lane let v {\n        dst[[i, j]] ← v * 3.0",
        "kernel thrice(tensor<f32, [4, 6]> in_b, mut tensor<f32, [4, 6]> out_b) → void {\n    for from in_b at [i, j] thread lane let v {\n        out_b[[i, j]] ← v * 3.0",
    )
}

/// Buffer identity is host value identity: when the host passes `twice`'s
/// output tensor to `twice_again` as its input, the two slots are ONE buffer;
/// `thrice`'s input is a different host value and stays a different buffer.
/// (The shipped package keeps `twice_again` on its own tensor, case 2b; this
/// variant changes only that one call's argument.)
#[test]
fn a_host_chain_joins_the_output_slot_to_the_next_input_slot_by_value() {
    let chain = ScratchPackage::new("chain", chained);
    let (image, named) = naming_image_of(&chain.root);
    let partition = buffer_partition(&image, &named);
    let joined = group_of(&partition, "twice", 1);
    assert!(
        joined.contains(&("twice_again".to_owned(), 0, 0)),
        "{joined:?}"
    );
    assert_eq!(joined.len(), 2, "exactly the chain: {joined:?}");
    let thrice_in = group_of(&partition, "thrice", 0);
    assert!(
        !thrice_in.contains(&("twice_again".to_owned(), 0, 0)),
        "{thrice_in:?}"
    );
    // The chained input is also not the first input of `twice`.
    assert_ne!(group_of(&partition, "twice", 0), joined);
}

/// Renaming parameters changes nothing about the built program but names: the
/// buffer partition by kernel and slot position is equal for the shipped
/// package and its renamed copy, and for the chained variant and its renamed
/// copy.
#[test]
fn renaming_kernel_parameters_keeps_the_buffer_partition() {
    let (base, base_named) = naming_image();
    let base_partition = buffer_partition(&base, &base_named);
    let renamed_pkg = ScratchPackage::new("renamed", renamed);
    let (image, named) = naming_image_of(&renamed_pkg.root);
    assert_eq!(buffer_partition(&image, &named), base_partition);

    let chain = ScratchPackage::new("chain-base", chained);
    let (image, named) = naming_image_of(&chain.root);
    let chain_partition = buffer_partition(&image, &named);
    let both = ScratchPackage::new("chain-renamed", |source| renamed(chained(source)));
    let (image, named) = naming_image_of(&both.root);
    assert_eq!(buffer_partition(&image, &named), chain_partition);
    assert_ne!(
        chain_partition, base_partition,
        "the chain changes the partition"
    );
}
