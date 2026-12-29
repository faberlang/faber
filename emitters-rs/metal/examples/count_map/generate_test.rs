use super::generate;
use crate::recognize::Plan;

fn plans() -> Vec<Plan> {
    [(16, 8), (32, 8), (64, 4), (128, 1)]
        .into_iter()
        .map(|(width, rows)| Plan {
            width,
            rows,
            words: 8,
            stride: 640,
            offsets: [0, 128, 256, 384, 512],
            optional_count: 16,
            pack: 512,
            max_base: width - rows,
        })
        .collect()
}

#[test]
fn valid_schedule_and_runtime_guards() {
    let shader = generate(&plans(), 3).unwrap();
    assert!(shader.contains("kernel void scheduled_counts"));
    assert!(shader.contains("n >= 3u"));
    assert!(shader.contains("ns[c] += popcount(mask)"));
    assert!(shader.contains("hs[c] += popcount(mask & event[k])"));
    // These guards are uniform across the group, before any memory access.
    assert!(shader.contains("g.selector > optional_count"));
    assert!(shader.contains("g.selector != optional_count"));
    assert!(shader.contains("g.offset % axis_tiles != 0u"));
    assert!(shader.contains("g.offset / axis_tiles > max_base"));
    assert!(shader.contains("group >= window / 128u"));
}

#[test]
fn rejects_inconsistent_or_invalid_schema() {
    let mut p = plans();
    p[1].stride += 1;
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    for x in &mut p {
        x.offsets[4] = x.stride;
    }
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    for x in &mut p {
        x.optional_count = 0;
    }
    assert!(generate(&p, 3).is_err());
    assert!(generate(&plans(), 0).is_err());
}

#[test]
fn rejects_widths_and_dispatch_alignment() {
    let mut p = plans();
    p[0].width = 15;
    p[0].max_base = 7;
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    p[1].width = 16;
    p[1].max_base = 8;
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    p[0].rows = 17;
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    p[0].max_base += 1;
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    p[0].width = 4;
    p[0].rows = 4;
    p[0].max_base = 0;
    assert!(generate(&p, 3).is_err());
}

#[test]
fn rejects_overflow_and_cross_product_bound() {
    let mut p = plans();
    for x in &mut p {
        x.pack = u32::MAX;
    }
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    for x in &mut p {
        x.words = u32::MAX;
    }
    assert!(generate(&p, 3).is_err());
    let mut p = plans();
    for x in &mut p {
        x.words = 2048;
        x.pack = 65537;
    }
    assert!(generate(&p, 3).is_err());
}
