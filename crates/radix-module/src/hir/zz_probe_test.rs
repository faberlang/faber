#![cfg(test)]

#[test]
fn probe_dangling() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/implendum/implendum.fab");
    let source = std::fs::read_to_string(root).expect("source");
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_dev_locale_root()
            .with_target(crate::codegen::Target::HirRust),
    );
    let analysis = crate::driver::analyze_source(
        &session,
        root,
        &source,
        crate::driver::AnalyzeRequest::default(),
    )
    .expect("analysis");
    println!("report keys: {:?}", analysis.kernel_eligibility.functions.keys().map(|k| k.0).collect::<Vec<_>>());
    let artifact = crate::hir::serialize::from_analyzed(&analysis, "probe", root);
    println!("artifact items: {}", artifact.hir.items.len());
    println!("artifact eligibility keys: {:?}", artifact.kernel_eligibility.functions.iter().map(|(k, _)| k.0).collect::<Vec<_>>());
    for (k, row) in &artifact.kernel_eligibility.functions {
        println!("  key {k:?} status {:?} reasons {} deps {:?}", row.status, row.reasons.len(), row.dependencies.iter().map(|d| d.0).collect::<Vec<_>>());
    }
    let bytes = postcard::to_allocvec(&artifact).expect("serialize");
    match crate::hir::artifact::load_fhir(&bytes) {
        Ok(_) => println!("loaded fine"),
        Err(err) => println!("LOAD ERROR: {err}"),
    }
}
