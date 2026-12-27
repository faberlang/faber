//! Compare independent snapshot runs by case ID, including inconclusive branches.
use std::{env, fs, path::Path};
fn rows(root: &Path, mode: &str) -> Vec<Vec<String>> {
    fs::read_to_string(root.join(mode).join("results.tsv"))
        .unwrap()
        .lines()
        .map(|s| s.split('\t').map(String::from).collect())
        .collect()
}
fn optional(p: &Path) -> Option<Vec<u8>> {
    match fs::read(p) {
        Ok(v) => Some(v),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => panic!("{} {e}", p.display()),
    }
}
fn main() {
    let root = env::args_os().nth(1).unwrap();
    let root = Path::new(&root);
    let memory = rows(root, "memory");
    let compact = rows(root, "compact");
    let bfab = rows(root, "bfab");
    let saved = rows(root, "save");
    for set in [&compact, &bfab, &saved] {
        assert_eq!(memory.len(), set.len())
    }
    println!("id\tfixture\tmemory\tcompact\tbfab\tdifferent_sources\tdifferent_stdout");
    let mut events = [0; 5];
    let mut built = [0; 2];
    let mut all = [0; 3];
    for i in 0..memory.len() {
        let m = &memory[i];
        let c = &compact[i];
        let b = &bfab[i];
        for a in [m, c, b, &saved[i]] {
            assert_eq!(a.len(), 11);
            assert_eq!(m[..2], a[..2]);
        }
        let id = &m[0];
        let mut src = vec![];
        let mut out = vec![];
        let mut verdicts = vec![];
        for (k, row) in [m, c, b].iter().enumerate() {
            all[k] += usize::from(row[5..9].iter().all(|v| v == "pass"));
            verdicts.push(row[5..9].join("/"));
        }
        if c[4..9] != b[4..9] {
            events[0] += 1;
        }
        if m[4..9] != c[4..9] || m[4..9] != b[4..9] {
            events[1] += 1;
        }
        for (k, &lang) in ["c", "go", "isa", "clif"].iter().enumerate() {
            let bytes = |mode: &str, ext: &str| {
                optional(&root.join(mode).join(id).join(format!("{lang}.{ext}")))
            };
            if k < 2 {
                let ext = format!("src.{lang}");
                let orig = bytes("memory", &ext);
                built[k] += usize::from(orig.is_some());
                if orig != bytes("compact", &ext) || orig != bytes("bfab", &ext) {
                    src.push(lang)
                }
            }
            let orig = bytes("memory", "out");
            if orig != bytes("compact", "out") || orig != bytes("bfab", "out") {
                out.push(lang)
            }
        }
        events[2] += src.len();
        events[3] += out.len();
        if !root.join("save").join(id).join("write.tsv").exists() {
            events[4] += 1;
        }
        println!(
            "{id}\t{}\t{}\t{}\t{}",
            m[1],
            verdicts.join("\t"),
            src.join(","),
            out.join(",")
        );
    }
    eprintln!("cases={} four_pass={all:?} built={built:?} codec_deltas={} any_verdict_deltas={} source_deltas={} stdout_deltas={} missing_writes={}",memory.len(),events[0],events[1],events[2],events[3],events[4]);
}
