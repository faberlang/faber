use std::path::Path;

#[test]
fn norma_uses_canonical_imports_and_routes() {
    fn visit(dir: &Path, count: &mut usize) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, count);
            } else if path.extension().is_some_and(|ext| ext == "fab") {
                *count += 1;
                let source = std::fs::read_to_string(&path).unwrap();
                for (index, line) in source.lines().enumerate() {
                    let line = line.trim();
                    if line.starts_with('#') {
                        continue;
                    }
                    assert!(
                        !line.contains("import from \"norma:")
                            && !line.contains("import from 'norma:"),
                        "{}:{}: legacy import",
                        path.display(),
                        index + 1
                    );
                    if let Some((_, rest)) = line.split_once("call '") {
                        let route = rest.split('\'').next().unwrap();
                        let prefix = route.split(':').next().unwrap();
                        assert!(
                            ![
                                "solum",
                                "consolum",
                                "processus",
                                "tempus",
                                "aleator",
                                "caelum",
                                "http",
                                "websocket",
                                "db",
                                "seratura",
                                "package_fs",
                                "machina"
                            ]
                            .contains(&prefix),
                            "{}:{}: legacy route {route}",
                            path.display(),
                            index + 1
                        );
                        if route.starts_with("faber:") && route != "faber:exit" {
                            assert!(
                                faber_leaf::is_route(route),
                                "{}:{}: unknown route {route}",
                                path.display(),
                                index + 1
                            );
                        }
                    }
                }
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/norma/src");
    let mut count = 0;
    visit(&root, &mut count);
    assert!(count > 0, "no Norma sources found");
}
