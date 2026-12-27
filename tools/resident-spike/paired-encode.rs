//! Paired BFAB v1 microbenchmark, staged with the two codecs by compare-bfab.
pub mod after;
pub mod before;
pub mod sexp;
use std::{
    env, fs,
    path::PathBuf,
    time::{Duration, Instant},
};

fn main() {
    let dir = env::args_os().nth(1).expect("snapshot directory");
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .map(|v| v.unwrap().path())
        .filter(|p| p.join("bfab").is_file())
        .collect();
    files.sort();
    assert!(!files.is_empty());
    for pass in 0..2 {
        let mut durations = [Duration::ZERO; 2];
        let mut total = 0;
        for (i, p) in files.iter().enumerate() {
            let text = fs::read_to_string(p.join("compact")).unwrap();
            let tree = sexp::parse(&text).unwrap();
            let original = fs::read(p.join("bfab")).unwrap();
            total += original.len();
            macro_rules! bench {
                ($module:ident,$k:expr) => {{
                    let start = Instant::now();
                    let bytes = $module::encode_sexp_container(&[$module::SexpSectionSpec {
                        name: "hir",
                        tier_schema_version: 1,
                        include_item_index: true,
                        root: &tree,
                    }])
                    .unwrap();
                    durations[$k] += start.elapsed();
                    assert!(
                        bytes == original,
                        "{} differs at {}",
                        stringify!($module),
                        p.display()
                    );
                }};
            }
            if (i + pass) % 2 == 0 {
                bench!(before, 0);
                bench!(after, 1)
            } else {
                bench!(after, 1);
                bench!(before, 0)
            }
        }
        println!(
            "pass={pass} entries={} bytes={total} before={:?} after={:?}",
            files.len(),
            durations[0],
            durations[1]
        );
    }
}
