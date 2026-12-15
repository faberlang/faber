#[test]
fn browser_compute_facade_exposes_product_assets() {
    let assets =
        crate::program::browser_compute::render_browser_compute(Some(&["app.wasm".into()]))
            .unwrap();
    assert!(assets.page.contains("app.wasm"));
    assert!(assets.entry_export.contains("compute.mjs"));
}
