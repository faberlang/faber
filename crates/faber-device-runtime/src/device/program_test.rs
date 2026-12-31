use super::frontmatter_body_byte_offset;

#[test]
fn frontmatter_body_byte_offset_matches_canonical_split_frontmatter() {
    let shebang_markerless = "#!/usr/bin/env fsh\nmain {}\n";
    assert_eq!(frontmatter_body_byte_offset(shebang_markerless), 19);

    let faber_first = "+++ faber\nmain {}\n";
    assert_eq!(frontmatter_body_byte_offset(faber_first), 10);

    let cases = [
        ("plain", "main {}\n"),
        ("shebang_markerless", shebang_markerless),
        ("faber_first", faber_first),
        (
            "shebang_faber_first",
            "#!/usr/bin/env fsh\n+++ faber\nmain {}\n",
        ),
        (
            "toml_then_faber",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
        ),
        (
            "shebang_toml_then_faber",
            "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
        ),
        ("legacy_bare", "+++\nlocale = \"en\"\n+++\nmain {}\n"),
        (
            "multi_section",
            "+++ toml\nlocale = \"en\"\n\n+++ license MIT\nMIT\n\n+++ faber\nmain {}\n",
        ),
        ("leading_blank_then_faber", "\n+++ faber\nmain {}\n"),
    ];

    for (name, source) in cases {
        let canonical = radix::module::driver::split_frontmatter(source)
            .unwrap_or_else(|err| panic!("split_frontmatter({name}): {err:?}"))
            .body_byte_offset;
        assert_eq!(
            frontmatter_body_byte_offset(source),
            canonical,
            "offset mismatch for case `{name}`"
        );
    }
}
