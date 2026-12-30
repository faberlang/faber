use crate::workspace::{WorkspaceSession, normalize_workspace_path};
use radix_module::driver::Config;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "radix-ide-workspace-{tag}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cross_file_imports_overlays_navigation_and_workspace_symbols() {
    let dir = fresh_temp_dir("multifile");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");

    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .expect("write manifest");

    let math_path = src_dir.join("math.fab");
    let math_source = "\
# Add two numbers together.
@ public
fn add(signed a, signed b) → signed {
    return a + b
}

@ public
class Vec2 {
    let signed x
    let signed y
}
";
    fs::write(&math_path, math_source).expect("write math.fab");

    let main_path = src_dir.join("main.fab");
    let main_source = "\
import from \"./math\" let math

fn use_vec(math.Vec2 v) → signed {
    return math.add(v.x, v.y)
}

main {
    let _ v ← math.Vec2 { x ← 3, y ← 4 }
    let signed ? ← use_vec(v)
}
";
    fs::write(&main_path, main_source).expect("write main.fab");

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, main_analysis) = session.analyze_file(&main_path).expect("analyze main");
    assert!(
        main_analysis.diagnostics.is_empty(),
        "expected clean multi-file package, got {:?}",
        main_analysis.diagnostics
    );

    let canonical_math = normalize_workspace_path(&math_path);
    let canonical_main = normalize_workspace_path(&main_path);

    // 1. Cross-file go-to-definition from `math.add(...)` jumps to `fn add` in math.fab.
    let call_add_byte = main_source.find("math.add").expect("find math.add") + "math.".len();
    let def_loc = session
        .definition(&main_path, call_add_byte)
        .expect("cross-file definition for math.add");
    assert_eq!(def_loc.path, canonical_math);
    assert_eq!(&math_source[def_loc.span.start..def_loc.span.end], "add");

    // 2. Cross-file hover on `math.add` shows provider doc comment and signature.
    let hover = session
        .hover(&main_path, call_add_byte)
        .expect("cross-file hover for math.add");
    assert!(
        hover.markdown.contains("Add two numbers together."),
        "expected provider doc comment in cross-file hover, got:\n{}",
        hover.markdown
    );

    // 3. Cross-file type annotation `math.Vec2` jumps to `class Vec2` in math.fab.
    let type_vec_byte = main_source.find("math.Vec2 v").expect("find math.Vec2") + "math.".len();
    let vec_def = session
        .definition(&main_path, type_vec_byte)
        .expect("cross-file definition for math.Vec2");
    assert_eq!(vec_def.path, canonical_math);
    assert_eq!(&math_source[vec_def.span.start..vec_def.span.end], "Vec2");

    // 4. Cross-file find-references from `fn add` in math.fab finds BOTH math.fab and main.fab!
    let decl_add_byte = math_source.find("fn add").expect("find fn add") + 3;
    let refs = session.references(&math_path, decl_add_byte, true);
    assert_eq!(refs.len(), 2, "expected decl + call site, got {refs:?}");
    assert!(refs.iter().any(|loc| loc.path == canonical_math));
    assert!(refs.iter().any(|loc| loc.path == canonical_main));

    // 5. Workspace symbols finds symbols across both files.
    let hits = session.workspace_symbols("vec");
    assert!(
        hits.iter()
            .any(|h| h.hit.name == "Vec2" && h.path == canonical_math),
        "expected Vec2 from math.fab, got {hits:?}"
    );
    assert!(
        hits.iter()
            .any(|h| h.hit.name == "use_vec" && h.path == canonical_main),
        "expected use_vec from main.fab, got {hits:?}"
    );

    // 6. Unsaved dirty overlay on `math.fab` immediately updates diagnostics in `main.fab`
    //    without writing to disk!
    let broken_math = "\
@ public
fn add(string a, string b) → string {
    return a
}

@ public
class Vec2 {
    let signed x
    let signed y
}
";
    session.set_overlay(&math_path, broken_math.to_owned());
    let (_, updated_main) = session
        .analyze_file(&main_path)
        .expect("re-analyze main against dirty overlay");
    assert!(
        !updated_main.diagnostics.is_empty(),
        "expected type error in main.fab after changing math.add signature in dirty overlay"
    );

    // Clearing the overlay restores clean on-disk checking.
    session.remove_overlay(&math_path);
    let (_, restored_main) = session
        .analyze_file(&main_path)
        .expect("re-analyze main after clearing overlay");
    assert!(
        restored_main.diagnostics.is_empty(),
        "expected clean check after clearing overlay, got {:?}",
        restored_main.diagnostics
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dual_section_authored_import_overlap_and_top_level_module_lookup() {
    let dir = fresh_temp_dir("dual_overlap_and_top_level");
    let src_dir = dir.join("src");
    let docs_dir = dir.join("docs");
    fs::create_dir_all(&src_dir).expect("create src");
    fs::create_dir_all(&docs_dir).expect("create docs");

    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .expect("write faber.toml");

    let other_path = src_dir.join("other.fab");
    let other_src = "\
+++ toml
locale = \"en\"

+++ faber

@ public
fn value() → signed {
    return 99
}
";
    fs::write(&other_path, other_src).expect("write other.fab");

    // Provider defines both a class field `value` and a top-level `@ public fn value()`,
    // plus a `+++ faber test` section with an authored import overlapping `value`.
    let provider_path = src_dir.join("provider.fab");
    let provider_src = "\
+++ toml
locale = \"en\"

+++ faber

@ public
class Holder {
    let signed value
}

@ public
fn value() → signed {
    return 42
}

+++ faber test
import from \"./other\" let { value }

test \"authored import overlap stays clean\" {
    let signed ? ← value()
}
";
    fs::write(&provider_path, provider_src).expect("write provider.fab");

    let consumer_path = src_dir.join("consumer.fab");
    let consumer_src = "\
+++ toml
locale = \"en\"

+++ faber

import from \"./provider\" let provider

@ public
fn main_val() → signed {
    return provider.value()
}
";
    fs::write(&consumer_path, consumer_src).expect("write consumer.fab");

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([dir.as_path()]);

    let (_, provider_analysis) = session
        .analyze_file(&provider_path)
        .expect("analyze provider.fab");
    assert!(
        provider_analysis.diagnostics.is_empty(),
        "expected authored import overlap in +++ faber test to check cleanly, got {:?}",
        provider_analysis.diagnostics
    );

    let (_, consumer_analysis) = session
        .analyze_file(&consumer_path)
        .expect("analyze consumer.fab");
    assert!(
        consumer_analysis.diagnostics.is_empty(),
        "expected consumer.fab to check cleanly, got {:?}",
        consumer_analysis.diagnostics
    );

    let use_byte = consumer_src
        .find("provider.value")
        .expect("find provider.value")
        + "provider.".len();
    let def = session
        .definition(&consumer_path, use_byte)
        .expect("cross-file definition for provider.value");
    let fn_offset = provider_src.find("fn value").expect("find fn value") + "fn ".len();
    assert_eq!(
        def.span.start, fn_offset,
        "provider.value must resolve to top-level `fn value`, not class field `Holder.value`"
    );

    let hover = session
        .hover(&consumer_path, use_byte)
        .expect("cross-file hover for provider.value");
    assert!(
        hover.markdown.contains("fn value() → signed"),
        "expected top-level fn hover, got {}",
        hover.markdown
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dual_section_package_qualified_self_import_keeps_hir_navigation() {
    let dir = fresh_temp_dir("dual_pkg_self_import");
    let pkg_dir = dir.join("demo");
    let src_dir = pkg_dir.join("src");
    fs::create_dir_all(&src_dir).expect("create src");

    fs::write(
        pkg_dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"demo\"\n\n[paths]\nsource = \"src\"\nlibrary_home = \"..\"\n",
    )
    .expect("write faber.toml");

    let muon_path = src_dir.join("muon.fab");
    let muon_src = "\
+++ toml
locale = \"en\"

+++ faber

@ public
class Param<size R, size C> {
    mut tensor<f32, [R, C]> p
}

@ public
kernel bump<size R, size C>(tensor<f32, [R, C]> a, mut tensor<f32, [R, C]> dst) → void {
    for from dst at [r, c] thread lane {
        dst[[r, c]] ← a[[r, c]] + 1.0 ∷ f32
    }
}

@ public
fn step<size R, size C>(mut Param<size R, size C> st, tensor<f32, [R, C]> src) → void {
    bump(src, mut st.p)
}

+++ faber test
import from \"demo:muon\" let muon

fn helper(signed v) → signed {
    return v * 2
}

test \"qualified self import\" {
    let tensor<f32, [2, 2]> a ← tf32[2, 2] {}
    let tensor<f32, [2, 2]> b ← tf32[2, 2] {}
    mut muon.Param<size 2, size 2> st ← muon.Param<size 2, size 2> { p = a }
    let signed ? ← helper(3)
    muon.step(mut st, b)
}
";
    fs::write(&muon_path, muon_src).expect("write muon.fab");

    let mut session =
        WorkspaceSession::new(Config::default(), None).with_roots([pkg_dir.as_path()]);
    let (_, analysis) = session.analyze_file(&muon_path).expect("analyze muon.fab");
    assert!(
        analysis.diagnostics.is_empty(),
        "expected clean dual-section package self-import, got {:?}",
        analysis.diagnostics
    );

    // `helper` in `+++ faber test` must have full HIR detail (not AST fallback `detail: None`).
    let helper_sym = analysis
        .index
        .outline_symbols()
        .iter()
        .find(|s| s.name == "helper")
        .expect("helper in outline");
    assert!(
        helper_sym.detail.is_some(),
        "expected HIR signature detail on test helper, got AST fallback (None)"
    );

    // Hover & go-to-def on `muon.step` inside `+++ faber test` must resolve to `fn step` in `+++ faber`.
    let call_byte = muon_src.find("muon.step").expect("find muon.step") + "muon.".len();
    let hover = session
        .hover(&muon_path, call_byte)
        .expect("hover on muon.step in +++ faber test");
    assert!(
        hover
            .markdown
            .contains("fn step<R, C>(mut Param<R, C> st, tensor<f32, [R, C]> src) → void"),
        "unexpected hover: {}",
        hover.markdown
    );
    let def = session
        .definition(&muon_path, call_byte)
        .expect("definition on muon.step in +++ faber test");
    let step_decl = muon_src.find("fn step").expect("find fn step") + "fn ".len();
    assert_eq!(def.span.start, step_decl);

    // References from `fn step` must include both the declaration and `muon.step` in `+++ faber test`.
    let refs = session.references(&muon_path, step_decl, true);
    assert_eq!(
        refs.len(),
        2,
        "expected declaration + package-qualified self-import call in +++ faber test, got {refs:?}"
    );

    // Workspace symbol search also works on uncached files.
    let mut cold_session =
        WorkspaceSession::new(Config::default(), None).with_roots([pkg_dir.as_path()]);
    let hits = cold_session.workspace_symbols("helper");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].hit.name, "helper");

    let member_hits = cold_session.workspace_symbols("Param.p");
    assert_eq!(member_hits.len(), 1);
    assert_eq!(
        member_hits[0].hit.qualified_name.as_deref(),
        Some("Param.p")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn workspace_symbols_match_cold_and_warm_semantic_indexes() {
    let dir = fresh_temp_dir("symbol-cache");
    let path = dir.join("symbols.fab");
    let source = "\
# Describes the calculation.
fn calculate(signed parameter) → signed {
    let signed local_value ← parameter
    return local_value
}

class Container {
    let signed member
}
";
    fs::write(&path, source).expect("write source");
    let mut warm = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    warm.analyze_file(&path).expect("warm analysis");
    for query in [
        "",
        "calculate",
        "parameter",
        "local_value",
        "Container.member",
        "missing",
    ] {
        let mut cold = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
        let cold_hits = cold.workspace_symbols(query);
        let warm_hits = warm.workspace_symbols(query);
        assert_eq!(cold_hits, warm_hits, "query {query:?}");
        if matches!(
            query,
            "calculate" | "parameter" | "local_value" | "Container.member"
        ) {
            assert!(!cold_hits.is_empty(), "missing semantic symbol for {query}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn workspace_symbols_prefilters_uncached_files() {
    let dir = fresh_temp_dir("symbol-prefilter");
    let matching = dir.join("matching.fab");
    let unrelated = dir.join("unrelated.fab");
    fs::write(&matching, "class Container {\n    let signed member\n}\n").unwrap();
    fs::write(&unrelated, "fn other() {}\n").unwrap();
    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    assert_eq!(session.workspace_symbols("container.MEMBER").len(), 1);
    assert!(session.has_fresh_analysis(&matching));
    assert!(!session.has_fresh_analysis(&unrelated));
    session.workspace_symbols("");
    assert!(session.has_fresh_analysis(&unrelated));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cold_cross_file_references_include_module_without_stem_in_import() {
    let dir = fresh_temp_dir("cold_refs");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let provider = src.join("mod.fab");
    let provider_text = "@ public\nfn add(signed a, signed b) → signed {\n    return a + b\n}\n";
    fs::write(&provider, provider_text).unwrap();
    let first = src.join("first.fab");
    let first_text =
        "import from \"./mod\" let math\n\nmain {\n    let signed ? ← math.add(1, 2)\n}\n";
    fs::write(&first, first_text).unwrap();
    let second = src.join("second.fab");
    let second_text =
        "import from \"./\" let math\n\nmain {\n    let signed ? ← math.add(3, 4)\n}\n";
    fs::write(&second, second_text).unwrap();
    let session = || WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let mut cold = session();
    let refs = cold.references(&provider, provider_text.find("add").unwrap(), true);
    for path in [&provider, &first, &second] {
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(path)),
            "missing {path:?}: {refs:?}"
        );
    }
    let mut cold = session();
    let refs = cold.references(&first, first_text.find("./mod").unwrap(), true);
    assert!(
        refs.iter()
            .any(|r| r.path == normalize_workspace_path(&second)),
        "missing stem-free import: {refs:?}"
    );
    let mut cold = session();
    let refs = cold.references(&first, first_text.find("math.add").unwrap() + 5, true);
    assert!(
        refs.iter()
            .any(|r| r.path == normalize_workspace_path(&second)),
        "missing imported member: {refs:?}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn imported_space_point_members_navigate_to_declarations() {
    let dir = fresh_temp_dir("space-members");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let provider = src.join("domain.fab");
    let provider_text = "@ public\nspace Patch<size Side> {\n    axis size edge ∈ [2, 4]\n    fn samples() → size ∴ edge * edge\n}\n\n@ public\nspace Small = Patch<size 16> { with edge ≼ 4 }\n\n@ public\nclass Other { fn samples() → unsigned { return 7 } }\n\n@ public\nfn local_point(point<Small> p) → unsigned { return p.samples() + p.edge }\n\n@ public\nfn local() → unsigned { let unsigned edge ← 1\n    return edge }\n\n@ private\nspace Hidden { axis size x ∈ [1, 2] }\n";
    fs::write(&provider, provider_text).unwrap();
    let consumer = src.join("main.fab");
    let consumer_text = "import from \"./domain\" let { Patch }\n\nfn read(point<Patch<size 16>> p) → unsigned {\n    let unsigned e ← p.edge\n    return p.samples() + e\n}\n\nmain {}\n";
    fs::write(&consumer, consumer_text).unwrap();
    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, provider_analysis) = session.analyze_file(&provider).unwrap();
    assert!(
        provider_analysis.diagnostics.is_empty(),
        "provider {:?}",
        provider_analysis.diagnostics
    );
    let (_, analysis) = session.analyze_file(&consumer).unwrap();
    assert!(
        !analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        analysis.diagnostics
    );
    for member in ["edge", "samples"] {
        let offset = consumer_text.find(&format!("p.{member}")).unwrap() + 2;
        let location = session.definition(&consumer, offset).expect(member);
        assert_eq!(location.path, normalize_workspace_path(&provider));
        assert_eq!(
            &provider_text[location.span.start..location.span.end],
            member
        );
        assert!(
            session
                .hover(&consumer, offset)
                .unwrap()
                .markdown
                .contains(member)
        );
        let local_offset = provider_text.find(&format!("p.{member}")).unwrap() + 2;
        let local_def = session.definition(&provider, local_offset).expect(member);
        assert_eq!(local_def.path, normalize_workspace_path(&provider));
        assert_eq!(
            &provider_text[local_def.span.start..local_def.span.end],
            member
        );
        assert!(
            session
                .hover(&provider, local_offset)
                .unwrap()
                .markdown
                .contains(member)
        );
        assert!(
            session
                .references(&provider, local_offset, true)
                .iter()
                .any(|r| r.path == normalize_workspace_path(&consumer))
        );
    }
    let qualified = src.join("qualified.fab");
    let qualified_text = "import from \"./domain\" let domain\n\nclass Other { fn samples() → unsigned { return 7 } }\nspace Local { axis size edge ∈ [1, 2] fn samples() → size ∴ edge }\nspace Small = Local { with edge ≼ 2 }\nspace Derived = domain.Patch<size 16> { with edge ≼ 4 }\nfn read(point<domain.Patch<size 16>> p) → unsigned { return p.samples() + p.edge }\nfn imported_derived(point<Derived> z) → unsigned { return z.samples() + z.edge }\nfn local_derived(point<Small> x) → unsigned { return x.samples() + x.edge }\nfn derived(point<domain.Small> q) → unsigned { return q.samples() + q.edge }\nfn other(Other p) → unsigned { return p.samples() }\nmain {}\n";
    fs::write(&qualified, qualified_text).unwrap();
    let (_, analysis) = session.analyze_file(&qualified).unwrap();
    assert!(
        !analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        analysis.diagnostics
    );
    for member in ["edge", "samples"] {
        let offset = qualified_text.find(&format!("p.{member}")).unwrap() + 2;
        let location = session.definition(&qualified, offset).expect(member);
        assert_eq!(location.path, normalize_workspace_path(&provider));
        assert_eq!(
            &provider_text[location.span.start..location.span.end],
            member
        );
        assert!(
            session
                .hover(&qualified, offset)
                .unwrap()
                .markdown
                .contains(member)
        );
        let refs = session.references(&qualified, offset, true);
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(&provider)),
            "{refs:?}"
        );
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(&consumer)),
            "{refs:?}"
        );
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(&qualified)),
            "{refs:?}"
        );
        let decl = provider_text.find(&format!(" {member}")).unwrap() + 1;
        let refs_from_provider = session.references(&provider, decl, true);
        assert!(
            refs_from_provider
                .iter()
                .any(|r| r.path == normalize_workspace_path(&qualified)),
            "{refs_from_provider:?}"
        );
    }
    for member in ["edge", "samples"] {
        let offset = qualified_text.find(&format!("q.{member}")).unwrap() + 2;
        let location = session.definition(&qualified, offset).expect(member);
        assert_eq!(location.path, normalize_workspace_path(&provider));
        assert_eq!(
            &provider_text[location.span.start..location.span.end],
            member
        );
        let refs = session.references(&qualified, offset, true);
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(&consumer)),
            "{refs:?}"
        );
        let decl = provider_text.find(&format!(" {member}")).unwrap() + 1;
        let refs = session.references(&provider, decl, true);
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(&qualified) && r.span.start == offset),
            "{refs:?}"
        );
    }
    for member in ["edge", "samples"] {
        let offset = qualified_text.find(&format!("z.{member}")).unwrap() + 2;
        let location = session.definition(&qualified, offset).expect(member);
        assert_eq!(location.path, normalize_workspace_path(&provider));
        assert_eq!(
            &provider_text[location.span.start..location.span.end],
            member
        );
        assert!(
            session
                .hover(&qualified, offset)
                .unwrap()
                .markdown
                .contains(member)
        );
        assert!(
            session
                .references(&qualified, offset, true)
                .iter()
                .any(|r| r.path == normalize_workspace_path(&consumer))
        );
    }
    let local_space_start = qualified_text.find("space Local {").unwrap();
    for member in ["edge", "samples"] {
        let local_decl = local_space_start
            + qualified_text[local_space_start..]
                .find(&format!(" {member}"))
                .unwrap()
            + 1;
        let offset = qualified_text.find(&format!("x.{member}")).unwrap() + 2;
        let location = session.definition(&qualified, offset).expect(member);
        assert_eq!(location.path, normalize_workspace_path(&qualified));
        assert_eq!(location.span.start, local_decl);
        assert_eq!(
            &qualified_text[location.span.start..location.span.end],
            member
        );
        assert!(
            session
                .hover(&qualified, offset)
                .unwrap()
                .markdown
                .contains(member)
        );
        let refs = session.references(&qualified, offset, true);
        assert!(
            refs.iter()
                .any(|r| r.path == normalize_workspace_path(&qualified)
                    && r.span.start == local_decl),
            "local_derived refs missing Local.{member} decl: {refs:?}"
        );
        assert!(
            refs.iter()
                .all(|r| r.path == normalize_workspace_path(&qualified)),
            "local_derived refs leaked cross-file for {member}: {refs:?}"
        );
    }
    let other_call = qualified_text.rfind("p.samples()").unwrap() + 2;
    let local_edge = provider_text.find("let unsigned edge").unwrap() + "let unsigned ".len();
    let local_refs = session.references(&provider, local_edge, true);
    assert!(
        local_refs
            .iter()
            .all(|r| r.path == normalize_workspace_path(&provider)),
        "{local_refs:?}"
    );
    let other_def = session
        .definition(&qualified, other_call)
        .expect("ordinary method");
    assert_eq!(other_def.path, normalize_workspace_path(&qualified));
    assert_eq!(
        other_def.span.start,
        qualified_text.find("samples()").unwrap()
    );
    let hidden = src.join("hidden.fab");
    fs::write(
        &hidden,
        "import from \"./domain\" let { Hidden }\nmain {}\n",
    )
    .unwrap();
    let (_, hidden_analysis) = session.analyze_file(&hidden).unwrap();
    assert!(
        hidden_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error)
    );
}

#[test]
fn local_derived_space_point_members_navigate_to_declarations() {
    let dir = fresh_temp_dir("local-derived-space-members");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let file = src.join("main.fab");
    let text = "\
space Patch<size Side> {
    axis size edge ∈ [2, 4]
    fn samples() → size ∴ edge * edge
}

space Patches = Patch<size 16>
space Small = Patch<size 16> { with edge ≼ 4 }
space Sub = Patches { with edge ≼ 4 }
space Family<size N> = Patch<size N>
space Chained = Family<size 16>
space RefinedFamily<size N> = Patch<size N> { with edge ≼ 4 }
space RefinedLeaf = RefinedFamily<size 16> { with edge ≽ 2 }

space Plain {
    axis size edge ∈ [1, 2]
    fn samples() → size ∴ edge
}

space PlainAlias = Plain
space PlainSmall = Plain { with edge ≼ 2 }

space Left {
    axis size lx ∈ [1, 2]
    fn left_val() → size ∴ lx
}
space Right {
    axis size rx ∈ [1, 2]
    fn right_val() → size ∴ rx
}
space Both = Left × Right

space Forward = LateBase<size 8>
space LateBase<size Side> {
    axis size edge ∈ [1, 2]
    fn samples() → size ∴ edge
}

fn inspect_patch(point<Patches> bare_p, point<Small> small_p, point<Sub> sub_p, point<Chained> chained_p, point<RefinedLeaf> leaf_p) → unsigned {
    return bare_p.edge + bare_p.samples() + small_p.edge + small_p.samples() + sub_p.edge + sub_p.samples() + chained_p.edge + chained_p.samples() + leaf_p.edge + leaf_p.samples()
}

fn inspect_plain(point<PlainAlias> alias_p, point<PlainSmall> refined_p) → unsigned {
    return alias_p.edge + alias_p.samples() + refined_p.edge + refined_p.samples()
}

fn inspect_both(point<Both> both_p) → unsigned {
    return both_p.lx + both_p.left_val() + both_p.rx + both_p.right_val()
}

fn inspect_forward(point<Forward> fwd_p) → unsigned {
    return fwd_p.edge + fwd_p.samples()
}

main {}
";
    fs::write(&file, text).unwrap();

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, analysis) = session.analyze_file(&file).unwrap();
    assert!(
        !analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        analysis.diagnostics
    );

    let normalized = normalize_workspace_path(&file);
    let groups: &[(&str, &[&str])] = &[
        (
            "space Patch<size Side>",
            &["bare_p.", "small_p.", "sub_p.", "chained_p.", "leaf_p."],
        ),
        ("space Plain {", &["alias_p.", "refined_p."]),
        ("space LateBase<size Side>", &["fwd_p."]),
    ];

    for (base_header, receivers) in groups {
        let base_start = text.find(base_header).expect(base_header);
        let base_slice = &text[base_start..];
        for member in ["edge", "samples"] {
            let member_decl =
                base_start + base_slice.find(&format!(" {member}")).expect("member decl") + 1;
            let member_offsets: Vec<usize> = receivers
                .iter()
                .map(|prefix| text.find(&format!("{prefix}{member}")).unwrap() + prefix.len())
                .collect();

            let refs_from_decl = session.references(&file, member_decl, true);
            for (prefix, &offset) in receivers.iter().zip(&member_offsets) {
                let def = session
                    .definition(&file, offset)
                    .unwrap_or_else(|| panic!("missing definition for {prefix}{member}"));
                assert_eq!(def.path, normalized, "{prefix}{member}");
                assert_eq!(
                    def.span.start, member_decl,
                    "wrong definition span for {prefix}{member}"
                );
                assert_eq!(&text[def.span.start..def.span.end], member);

                let hover = session
                    .hover(&file, offset)
                    .unwrap_or_else(|| panic!("missing hover for {prefix}{member}"));
                assert!(
                    hover.markdown.contains(member),
                    "hover for {prefix}{member} missing name: {}",
                    hover.markdown
                );

                let refs_incl = session.references(&file, offset, true);
                assert!(
                    refs_incl
                        .iter()
                        .any(|r| r.path == normalized && r.span.start == member_decl),
                    "references(true) for {prefix}{member} missing decl: {refs_incl:?}"
                );
                for &other_offset in &member_offsets {
                    assert!(
                        refs_incl
                            .iter()
                            .any(|r| r.path == normalized && r.span.start == other_offset),
                        "references(true) for {prefix}{member} missing sibling ref at {other_offset}: {refs_incl:?}"
                    );
                }

                let refs_excl = session.references(&file, offset, false);
                assert!(
                    !refs_excl
                        .iter()
                        .any(|r| r.path == normalized && r.span.start == member_decl),
                    "references(false) for {prefix}{member} should exclude decl: {refs_excl:?}"
                );

                assert!(
                    refs_from_decl
                        .iter()
                        .any(|r| r.path == normalized && r.span.start == offset),
                    "decl references for {base_header} {member} missing {prefix}{member}: {refs_from_decl:?}"
                );
            }

            // References must not leak to colliding member names declared in other spaces.
            let expected_count = member_offsets.len() + 1;
            let other_decls: Vec<usize> = groups
                .iter()
                .filter(|(h, _)| h != base_header)
                .map(|(h, _)| {
                    let s = text.find(h).unwrap();
                    s + text[s..].find(&format!(" {member}")).unwrap() + 1
                })
                .collect();
            for other_decl in other_decls {
                assert!(
                    !refs_from_decl
                        .iter()
                        .any(|r| r.path == normalized && r.span.start == other_decl),
                    "decl references for {base_header} {member} leaked into another space decl: {refs_from_decl:?}"
                );
            }
            assert!(
                refs_from_decl.len() >= expected_count,
                "expected at least {expected_count} refs for {base_header} {member}, got {refs_from_decl:?}"
            );
        }
    }

    for (base_header, member) in [
        ("space Left {", "lx"),
        ("space Left {", "left_val"),
        ("space Right {", "rx"),
        ("space Right {", "right_val"),
    ] {
        let base_start = text.find(base_header).expect(base_header);
        let decl = base_start + text[base_start..].find(&format!(" {member}")).unwrap() + 1;
        let offset = text.find(&format!("both_p.{member}")).unwrap() + "both_p.".len();
        let def = session
            .definition(&file, offset)
            .unwrap_or_else(|| panic!("missing definition for both_p.{member}"));
        assert_eq!(def.path, normalized);
        assert_eq!(def.span.start, decl);
        assert!(
            session
                .hover(&file, offset)
                .unwrap_or_else(|| panic!("missing hover for both_p.{member}"))
                .markdown
                .contains(member)
        );
        assert!(
            session
                .references(&file, decl, true)
                .iter()
                .any(|r| r.path == normalized && r.span.start == offset)
        );
    }

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn selective_import_local_derived_space_navigates_to_provider_declarations() {
    let dir = fresh_temp_dir("space-selective-derived");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let provider = src.join("domain.fab");
    let provider_text = "@ public\nspace Patch<size Side> {\n    axis size edge ∈ [2, 4]\n    fn samples() → size ∴ edge * edge\n}\n\n@ public\nspace Small = Patch<size 16> { with edge ≼ 4 }\n";
    fs::write(&provider, provider_text).unwrap();
    let consumer = src.join("main.fab");
    let consumer_text = "import from \"./domain\" let { Patch }\nimport from \"./domain\" let { Patch as LocalPatch }\n\nspace Small = Patch<size 16> { with edge ≼ 4 }\nspace Aliased = LocalPatch<size 16> { with edge ≼ 4 }\n\nfn read(point<Small> p, point<Aliased> a) → unsigned {\n    let unsigned e ← p.edge + a.edge\n    return p.samples() + a.samples() + e\n}\n\nmain {}\n";
    fs::write(&consumer, consumer_text).unwrap();

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, consumer_analysis) = session.analyze_file(&consumer).unwrap();
    assert!(
        !consumer_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        consumer_analysis.diagnostics
    );

    for member in ["edge", "samples"] {
        for (prefix, label) in [("p.", "p"), ("a.", "a")] {
            let offset = consumer_text.find(&format!("{prefix}{member}")).unwrap() + prefix.len();
            let location = session.definition(&consumer, offset).expect(label);
            assert_eq!(location.path, normalize_workspace_path(&provider));
            assert_eq!(
                &provider_text[location.span.start..location.span.end],
                member
            );
            assert!(
                session
                    .hover(&consumer, offset)
                    .unwrap()
                    .markdown
                    .contains(member),
                "missing hover for {label}.{member}"
            );
            let refs_from_consumer = session.references(&consumer, offset, true);
            assert!(
                refs_from_consumer
                    .iter()
                    .any(|r| r.path == normalize_workspace_path(&provider)),
                "consumer refs missing provider for {label}.{member}: {refs_from_consumer:?}"
            );
            let decl = provider_text.find(&format!(" {member}")).unwrap() + 1;
            let refs_from_provider = session.references(&provider, decl, true);
            assert!(
                refs_from_provider.iter().any(
                    |r| r.path == normalize_workspace_path(&consumer) && r.span.start == offset
                ),
                "provider refs missing consumer for {label}.{member}: {refs_from_provider:?}"
            );
        }
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn transitive_reexported_derived_space_navigates_to_provider_declarations() {
    let dir = fresh_temp_dir("space-transitive-reexport");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let domain = src.join("domain.fab");
    let domain_text = "@ public\nspace Patch<size Side> {\n    axis size edge ∈ [2, 4]\n    fn samples() → size ∴ edge * edge\n}\n";
    fs::write(&domain, domain_text).unwrap();

    let mid_selective = src.join("mid_selective.fab");
    let mid_selective_text = "import from \"./domain\" let { Patch }\n\n@ public\nspace Small = Patch<size 16> { with edge ≼ 4 }\n\n@ public\nspace Bare = Patch<size 16>\n";
    fs::write(&mid_selective, mid_selective_text).unwrap();

    let mid_namespace = src.join("mid_namespace.fab");
    let mid_namespace_text = "import from \"./domain\" let dom\n\n@ public\nspace Small = dom.Patch<size 16> { with edge ≼ 4 }\n";
    fs::write(&mid_namespace, mid_namespace_text).unwrap();

    let third = src.join("third.fab");
    let third_text = "import from \"./mid_selective\" let { Small, Bare }\nimport from \"./mid_selective\" let sel_mod\nimport from \"./mid_namespace\" let { Small as NsSmall }\nimport from \"./mid_namespace\" let ns_mod\n\nfn read(point<Small> sel_d, point<sel_mod.Small> sel_n, point<Bare> bare_d, point<NsSmall> ns_d, point<ns_mod.Small> ns_n) → unsigned {\n    return sel_d.edge + sel_d.samples() + sel_n.edge + sel_n.samples() + bare_d.edge + bare_d.samples() + ns_d.edge + ns_d.samples() + ns_n.edge + ns_n.samples()\n}\n\nmain {}\n";
    fs::write(&third, third_text).unwrap();

    let domain_norm = normalize_workspace_path(&domain);
    let third_norm = normalize_workspace_path(&third);
    let cases = [
        ("sel_d.", "sel_d"),
        ("sel_n.", "sel_n"),
        ("bare_d.", "bare_d"),
        ("ns_d.", "ns_d"),
        ("ns_n.", "ns_n"),
    ];

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, third_analysis) = session.analyze_file(&third).unwrap();
    assert!(
        !third_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        third_analysis.diagnostics
    );

    for member in ["edge", "samples"] {
        let decl = domain_text.find(&format!(" {member}")).unwrap() + 1;
        for (prefix, label) in cases {
            let offset = third_text.find(&format!("{prefix}{member}")).unwrap() + prefix.len();
            let location = session
                .definition(&third, offset)
                .unwrap_or_else(|| panic!("missing definition for {label}.{member}"));
            assert_eq!(location.path, domain_norm, "{label}.{member}");
            assert_eq!(location.span.start, decl, "{label}.{member}");
            assert_eq!(
                &domain_text[location.span.start..location.span.end],
                member,
                "{label}.{member}"
            );

            let hover = session
                .hover(&third, offset)
                .unwrap_or_else(|| panic!("missing hover for {label}.{member}"));
            assert!(
                hover.markdown.contains(member),
                "hover for {label}.{member} missing '{member}': {}",
                hover.markdown
            );

            let refs_from_third = session.references(&third, offset, true);
            assert!(
                refs_from_third
                    .iter()
                    .any(|r| r.path == domain_norm && r.span.start == decl),
                "third refs missing domain decl for {label}.{member}: {refs_from_third:?}"
            );
            assert!(
                refs_from_third
                    .iter()
                    .any(|r| r.path == third_norm && r.span.start == offset),
                "third refs missing own use site for {label}.{member}: {refs_from_third:?}"
            );

            let refs_from_third_excl = session.references(&third, offset, false);
            assert!(
                !refs_from_third_excl
                    .iter()
                    .any(|r| r.path == domain_norm && r.span.start == decl),
                "references(false) for {label}.{member} should exclude domain decl: {refs_from_third_excl:?}"
            );

            let refs_from_domain = session.references(&domain, decl, true);
            assert!(
                refs_from_domain
                    .iter()
                    .any(|r| r.path == third_norm && r.span.start == offset),
                "domain refs missing {label}.{member}: {refs_from_domain:?}"
            );
        }
    }

    // Verify cold reverse lookup finds re-exported spaces even when intermediate
    // files are uncached and omit the member name (`Bare = Patch<size 16>`).
    let mut cold_session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    for member in ["edge", "samples"] {
        let decl = domain_text.find(&format!(" {member}")).unwrap() + 1;
        let cold_refs = cold_session.references(&domain, decl, true);
        for (prefix, label) in cases {
            let offset = third_text.find(&format!("{prefix}{member}")).unwrap() + prefix.len();
            assert!(
                cold_refs
                    .iter()
                    .any(|r| r.path == third_norm && r.span.start == offset),
                "cold domain refs missing {label}.{member}: {cold_refs:?}"
            );
        }
    }

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn local_derived_space_does_not_shadow_imported_space_navigation() {
    let dir = fresh_temp_dir("space-shadow-derived");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let other = src.join("other.fab");
    let other_text = "@ public\nspace OtherBase {\n    axis size edge ∈ [2, 8]\n    fn samples() → size ∴ edge * edge\n}\n\n@ public\nspace Small = OtherBase { with edge ≼ 6 }\n";
    fs::write(&other, other_text).unwrap();
    let domain = src.join("domain.fab");
    let domain_text = "@ public\nspace Patch<size Side> {\n    axis size edge ∈ [2, 4]\n    fn samples() → size ∴ edge * edge\n}\n\n@ public\nspace Small = Patch<size 16> { with edge ≼ 4 }\n";
    fs::write(&domain, domain_text).unwrap();
    let consumer = src.join("main.fab");
    let consumer_text = "import from \"./other\" let other\nimport from \"./domain\" let dom\n\nspace Local {\n    axis size edge ∈ [1, 2]\n    fn samples() → size ∴ edge\n}\n@ public\nspace Small = Local { with edge ≼ 2 }\n@ public\nspace Derived = dom.Patch<size 16> { with edge ≼ 4 }\n@ public\nspace DerivedSmall = dom.Small { with edge ≼ 3 }\n\nfn read(point<Small> local_pt, point<other.Small> other_pt, point<Derived> dom_pt, point<dom.Small> dom_small_pt, point<DerivedSmall> ds_pt) → unsigned {\n    return local_pt.edge + local_pt.samples() + other_pt.edge + other_pt.samples() + dom_pt.edge + dom_pt.samples() + dom_small_pt.edge + dom_small_pt.samples() + ds_pt.edge + ds_pt.samples()\n}\n\nmain {}\n";
    fs::write(&consumer, consumer_text).unwrap();

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, consumer_analysis) = session.analyze_file(&consumer).unwrap();
    assert!(
        !consumer_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        consumer_analysis.diagnostics
    );

    for member in ["edge", "samples"] {
        let local_offset = consumer_text.find(&format!("local_pt.{member}")).unwrap() + 9;
        let local_def = session
            .definition(&consumer, local_offset)
            .expect("local def");
        assert_eq!(local_def.path, normalize_workspace_path(&consumer));
        assert_eq!(
            &consumer_text[local_def.span.start..local_def.span.end],
            member
        );
        let local_refs = session.references(&consumer, local_offset, true);
        assert!(
            local_refs
                .iter()
                .all(|r| r.path == normalize_workspace_path(&consumer)),
            "local refs leaked outside consumer for {member}: {local_refs:?}"
        );

        let other_offset = consumer_text.find(&format!("other_pt.{member}")).unwrap() + 9;
        let other_def = session
            .definition(&consumer, other_offset)
            .expect("other def");
        assert_eq!(other_def.path, normalize_workspace_path(&other));
        assert_eq!(
            &other_text[other_def.span.start..other_def.span.end],
            member
        );
        assert!(
            session
                .hover(&consumer, other_offset)
                .unwrap()
                .markdown
                .contains(member)
        );
        let other_refs = session.references(&consumer, other_offset, true);
        assert!(
            other_refs
                .iter()
                .any(|r| r.path == normalize_workspace_path(&other)),
            "other refs missing other.fab for {member}: {other_refs:?}"
        );
        assert!(
            !other_refs
                .iter()
                .any(|r| r.path == normalize_workspace_path(&consumer)
                    && r.span.start == local_offset),
            "other refs leaked local_pt.{member}: {other_refs:?}"
        );
        let other_decl = other_text.find(&format!(" {member}")).unwrap() + 1;
        let other_decl_refs = session.references(&other, other_decl, true);
        assert!(
            other_decl_refs
                .iter()
                .any(|r| r.path == normalize_workspace_path(&consumer)
                    && r.span.start == other_offset),
            "other decl refs missing other_pt.{member}: {other_decl_refs:?}"
        );

        for (prefix, label) in [
            ("dom_pt.", "dom_pt"),
            ("dom_small_pt.", "dom_small_pt"),
            ("ds_pt.", "ds_pt"),
        ] {
            let offset = consumer_text.find(&format!("{prefix}{member}")).unwrap() + prefix.len();
            let def = session.definition(&consumer, offset).expect(label);
            assert_eq!(
                def.path,
                normalize_workspace_path(&domain),
                "{label}.{member}"
            );
            assert_eq!(
                &domain_text[def.span.start..def.span.end],
                member,
                "{label}.{member}"
            );
            assert!(
                session
                    .hover(&consumer, offset)
                    .unwrap()
                    .markdown
                    .contains(member),
                "missing hover for {label}.{member}"
            );
            let refs = session.references(&consumer, offset, true);
            assert!(
                refs.iter()
                    .any(|r| r.path == normalize_workspace_path(&domain)),
                "{label} refs missing domain.fab for {member}: {refs:?}"
            );
            let domain_decl = domain_text.find(&format!(" {member}")).unwrap() + 1;
            let domain_decl_refs = session.references(&domain, domain_decl, true);
            assert!(
                domain_decl_refs.iter().any(
                    |r| r.path == normalize_workspace_path(&consumer) && r.span.start == offset
                ),
                "domain decl refs missing {label}.{member}: {domain_decl_refs:?}"
            );
        }
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn local_and_param_references_do_not_leak_colliding_cross_file_members() {
    let dir = fresh_temp_dir("refs-collision-scope");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();

    let provider = src.join("domain.fab");
    let provider_text = "\
@ public
fn edge() → unsigned {
    return 1
}

@ public
space Patch<size Side> {
    axis size edge ∈ [2, 4]
    fn samples() → size ∴ edge * edge
}

@ public
space Small = Patch<size 16> { with edge ≼ 4 }

@ public
class Box {
    let unsigned edge
}

@ public
fn read_param(unsigned edge) → unsigned {
    return edge + 1
}

@ public
fn read_local() → unsigned {
    let unsigned edge ← 2
    return edge + 3
}

@ public
fn read_box(Box b) → unsigned {
    return b.edge
}
";
    fs::write(&provider, provider_text).unwrap();

    let consumer = src.join("main.fab");
    let consumer_text = "\
import from \"./domain\" let dom
import from \"./domain\" let { edge as domain_edge }

@ public
fn edge() → unsigned {
    return 9
}

fn consume(point<dom.Small> p, dom.Box b, unsigned edge) → unsigned {
    return p.edge + b.edge + domain_edge() + edge
}

fn consume_local() → unsigned {
    let unsigned edge ← 5
    return edge
}

main {}
";
    fs::write(&consumer, consumer_text).unwrap();

    let third = src.join("third.fab");
    let third_text = "\
import from \"./main\" let { edge as main_edge }

fn call_main_edge() → unsigned {
    return main_edge()
}
";
    fs::write(&third, third_text).unwrap();

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    for path in [&provider, &consumer, &third] {
        let (_, analysis) = session.analyze_file(path).unwrap();
        assert!(
            !analysis
                .diagnostics
                .iter()
                .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
            "{}: {:?}",
            path.display(),
            analysis.diagnostics
        );
    }

    let provider_norm = normalize_workspace_path(&provider);
    let consumer_norm = normalize_workspace_path(&consumer);
    let third_norm = normalize_workspace_path(&third);

    let provider_fn_decl = provider_text.find("fn edge()").unwrap() + 3;
    let provider_axis_decl = provider_text.find("axis size edge").unwrap() + "axis size ".len();
    let provider_box_decl =
        provider_text.find("let unsigned edge").unwrap() + "let unsigned ".len();
    let provider_param_decl =
        provider_text.find("read_param(unsigned edge").unwrap() + "read_param(unsigned ".len();
    let provider_param_use = provider_text.find("return edge + 1").unwrap() + "return ".len();
    let provider_local_decl =
        provider_text.rfind("let unsigned edge").unwrap() + "let unsigned ".len();
    let provider_local_use = provider_text.find("return edge + 3").unwrap() + "return ".len();
    let provider_box_use = provider_text.find("return b.edge").unwrap() + "return b.".len();

    let consumer_param_decl = consumer_text.find("unsigned edge)").unwrap() + "unsigned ".len();
    let consumer_param_use = consumer_text.find("+ edge\n").unwrap() + 2;
    let consumer_local_decl =
        consumer_text.find("let unsigned edge").unwrap() + "let unsigned ".len();
    let consumer_point_edge = consumer_text.find("p.edge").unwrap() + 2;
    let consumer_domain_edge_call = consumer_text.find("domain_edge()").unwrap();

    // 1. Provider parameter `edge` reports only its own declaration and use.
    let provider_param_refs = session.references(&provider, provider_param_decl, true);
    assert!(
        provider_param_refs.iter().all(|r| r.path == provider_norm
            && (r.span.start == provider_param_decl || r.span.start == provider_param_use)),
        "provider param leaked unrelated refs: {provider_param_refs:?}"
    );
    assert!(
        provider_param_refs
            .iter()
            .any(|r| r.span.start == provider_param_use),
        "provider param missing its own use: {provider_param_refs:?}"
    );

    // 2. Provider local `edge` reports only its own declaration and use.
    let provider_local_refs = session.references(&provider, provider_local_decl, true);
    assert!(
        provider_local_refs.iter().all(|r| r.path == provider_norm
            && (r.span.start == provider_local_decl || r.span.start == provider_local_use)),
        "provider local leaked unrelated refs: {provider_local_refs:?}"
    );
    assert!(
        provider_local_refs
            .iter()
            .any(|r| r.span.start == provider_local_use),
        "provider local missing its own use: {provider_local_refs:?}"
    );

    // 3. Consumer parameter `edge` excludes third.fab's import of main.fab's `fn edge()`
    //    and excludes domain.fab's space axis, class field, and top-level `fn edge()`.
    let consumer_param_refs = session.references(&consumer, consumer_param_decl, true);
    assert!(
        consumer_param_refs.iter().all(|r| r.path == consumer_norm
            && (r.span.start == consumer_param_decl || r.span.start == consumer_param_use)),
        "consumer param leaked unrelated refs: {consumer_param_refs:?}"
    );
    assert!(
        consumer_param_refs
            .iter()
            .any(|r| r.span.start == consumer_param_use),
        "consumer param missing its own use: {consumer_param_refs:?}"
    );

    // 4. Consumer local `edge` also excludes third.fab and domain.fab.
    let consumer_local_refs = session.references(&consumer, consumer_local_decl, true);
    assert!(
        consumer_local_refs
            .iter()
            .all(|r| r.path == consumer_norm && r.span.start != consumer_param_decl),
        "consumer local leaked unrelated refs: {consumer_local_refs:?}"
    );
    assert!(
        !consumer_local_refs.iter().any(|r| r.path == third_norm),
        "consumer local leaked third.fab refs: {consumer_local_refs:?}"
    );

    // 5. References from imported top-level `domain_edge()` only match provider's top-level
    //    `fn edge()` and its cross-file uses, NOT Patch.edge, Box.edge, or param/local `edge`.
    let domain_edge_refs = session.references(&consumer, consumer_domain_edge_call, true);
    assert!(
        domain_edge_refs
            .iter()
            .any(|r| r.path == provider_norm && r.span.start == provider_fn_decl),
        "imported fn edge missing provider decl: {domain_edge_refs:?}"
    );
    assert!(
        domain_edge_refs
            .iter()
            .any(|r| r.path == consumer_norm && r.span.start == consumer_domain_edge_call),
        "imported fn edge missing consumer call: {domain_edge_refs:?}"
    );
    for forbidden in [
        provider_axis_decl,
        provider_box_decl,
        provider_box_use,
        provider_param_decl,
        provider_param_use,
        provider_local_decl,
        provider_local_use,
    ] {
        assert!(
            !domain_edge_refs
                .iter()
                .any(|r| r.path == provider_norm && r.span.start == forbidden),
            "imported fn edge leaked provider span {forbidden}: {domain_edge_refs:?}"
        );
    }

    // 6. References from imported derived-space axis `p.edge` keep Patch.edge cross-file lookup
    //    while excluding Box.edge, top-level `fn edge()`, and all param/local `edge`.
    let point_edge_refs = session.references(&consumer, consumer_point_edge, true);
    assert!(
        point_edge_refs
            .iter()
            .any(|r| r.path == provider_norm && r.span.start == provider_axis_decl),
        "p.edge missing provider axis decl: {point_edge_refs:?}"
    );
    assert!(
        point_edge_refs
            .iter()
            .any(|r| r.path == consumer_norm && r.span.start == consumer_point_edge),
        "p.edge missing consumer use: {point_edge_refs:?}"
    );
    for forbidden in [
        provider_fn_decl,
        provider_box_decl,
        provider_box_use,
        provider_param_decl,
        provider_local_decl,
    ] {
        assert!(
            !point_edge_refs
                .iter()
                .any(|r| r.path == provider_norm && r.span.start == forbidden),
            "p.edge leaked provider span {forbidden}: {point_edge_refs:?}"
        );
    }

    // 7. References from provider's `Box.edge` exclude Patch.edge, top-level `fn edge()`,
    //    and all param/local `edge`.
    let box_edge_refs = session.references(&provider, provider_box_decl, true);
    assert!(
        box_edge_refs
            .iter()
            .any(|r| r.path == provider_norm && r.span.start == provider_box_use),
        "Box.edge missing provider use: {box_edge_refs:?}"
    );
    for forbidden in [
        provider_fn_decl,
        provider_axis_decl,
        provider_param_decl,
        provider_local_decl,
    ] {
        assert!(
            !box_edge_refs
                .iter()
                .any(|r| r.path == provider_norm && r.span.start == forbidden),
            "Box.edge leaked provider span {forbidden}: {box_edge_refs:?}"
        );
    }
    assert!(
        !box_edge_refs
            .iter()
            .any(|r| r.path == consumer_norm && r.span.start == consumer_point_edge),
        "Box.edge leaked consumer p.edge: {box_edge_refs:?}"
    );

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn binary_space_point_members_navigate_to_declaring_space() {
    let dir = fresh_temp_dir("space-binary-members");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let provider = src.join("domain.fab");
    let provider_text = "@ public\nspace Patch {\n    axis size edge ∈ [2, 4, 8]\n    axis size channels ∈ [1, 2]\n    fn samples() → size ∴ edge * channels\n}\n\n@ public\nspace A = Patch { with edge ≼ 4 }\n\n@ public\nspace B = Patch { with channels ≡ 1 }\n";
    fs::write(&provider, provider_text).unwrap();

    let consumer = src.join("main.fab");
    let consumer_text = "import from \"./domain\" let domain\n\nspace LocalA = domain.Patch { with edge ≼ 4 }\nspace LocalB = domain.Patch { with channels ≡ 1 }\n\nspace Extra {\n    axis size tag ∈ [1, 2]\n    fn extra_val() → size ∴ tag\n}\n\nspace ConflictOne {\n    axis size edge ∈ [1, 2]\n    axis size only_left ∈ [1, 2]\n    fn samples() → size ∴ edge\n}\n\nspace ConflictTwo {\n    axis size edge ∈ [1, 2]\n    fn samples() → size ∴ edge\n}\n\nspace OnlyRight {\n    axis size right_only ∈ [1, 2]\n}\n\nfn read_union(point<LocalA ∪ LocalB> u) → unsigned { return u.edge + u.samples() }\nfn read_inter(point<LocalA ∩ LocalB> i) → unsigned { return i.edge + i.samples() }\nfn read_diff(point<LocalA ∖ LocalB> d) → unsigned { return d.edge + d.samples() }\nfn read_prod(point<LocalA × Extra> pr) → unsigned { return pr.edge + pr.samples() + pr.tag + pr.extra_val() }\nfn read_nested(point<(LocalA ∪ LocalB) × Extra> n) → unsigned { return n.edge + n.samples() + n.tag + n.extra_val() }\nfn read_imported_pair(point<domain.A ∪ domain.B> imp) → unsigned { return imp.edge + imp.samples() }\nfn read_conflict(point<ConflictOne ∪ ConflictTwo> bad) → unsigned { return bad.edge + bad.samples() }\nfn read_conflict_chain(point<(ConflictOne ∪ ConflictTwo) ∪ ConflictOne> ch) → unsigned { return ch.edge + ch.samples() }\nfn read_partial(point<ConflictOne ∪ OnlyRight> pt) → unsigned { return pt.only_left }\n\nmain {}\n";
    fs::write(&consumer, consumer_text).unwrap();

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, provider_analysis) = session.analyze_file(&provider).unwrap();
    assert!(
        !provider_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "provider {:?}",
        provider_analysis.diagnostics
    );
    let (_, consumer_analysis) = session.analyze_file(&consumer).unwrap();
    let e2030_count = consumer_analysis
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E2030"))
        .count();
    assert!(
        e2030_count <= 4,
        "unexpected E2030 on compatible LocalA/LocalB binary types: {:?}",
        consumer_analysis.diagnostics
    );

    let provider_norm = normalize_workspace_path(&provider);
    let consumer_norm = normalize_workspace_path(&consumer);
    let extra_tag_decl = consumer_text.find("axis size tag").unwrap() + "axis size ".len();
    let extra_val_decl = consumer_text.find("fn extra_val()").unwrap() + "fn ".len();

    for recv in ["u", "i", "d", "pr", "n"] {
        for member in ["edge", "samples"] {
            let needle = format!("{recv}.{member}");
            let offset = consumer_text.find(&needle).unwrap() + recv.len() + 1;
            let loc = session
                .definition(&consumer, offset)
                .unwrap_or_else(|| panic!("expected definition for {needle}"));
            assert_eq!(loc.path, provider_norm, "{needle}");
            assert_eq!(
                &provider_text[loc.span.start..loc.span.end],
                member,
                "{needle}"
            );
        }
    }

    for recv in ["pr", "n"] {
        let tag_needle = format!("{recv}.tag");
        let tag_offset = consumer_text.find(&tag_needle).unwrap() + recv.len() + 1;
        let tag_loc = session
            .definition(&consumer, tag_offset)
            .unwrap_or_else(|| panic!("expected definition for {tag_needle}"));
        assert_eq!(tag_loc.path, consumer_norm, "{tag_needle}");
        assert_eq!(tag_loc.span.start, extra_tag_decl, "{tag_needle}");

        let val_needle = format!("{recv}.extra_val");
        let val_offset = consumer_text.find(&val_needle).unwrap() + recv.len() + 1;
        let val_loc = session
            .definition(&consumer, val_offset)
            .unwrap_or_else(|| panic!("expected definition for {val_needle}"));
        assert_eq!(val_loc.path, consumer_norm, "{val_needle}");
        assert_eq!(val_loc.span.start, extra_val_decl, "{val_needle}");
    }

    // Relative-imported derived spaces without recorded SpaceMemberOrigin stay
    // unresolved rather than guessing a defining space; verify exact provider
    // or None here so a future origin-preserving interface snapshot flips cleanly.
    for (needle, label) in [
        ("imp.edge", "imported derived union axis without origin"),
        (
            "imp.samples",
            "imported derived union method without origin",
        ),
    ] {
        let offset = consumer_text.find(needle).unwrap() + needle.find('.').unwrap() + 1;
        if let Some(loc) = session.definition(&consumer, offset) {
            assert_eq!(loc.path, provider_norm, "{label}");
            assert_eq!(
                &provider_text[loc.span.start..loc.span.end],
                &needle[needle.find('.').unwrap() + 1..],
                "{label}"
            );
        }
    }

    for (needle, label) in [
        ("bad.edge", "conflicting union axis"),
        ("bad.samples", "conflicting union method"),
        ("ch.edge", "nested conflicting union axis"),
        ("ch.samples", "nested conflicting union method"),
        ("pt.only_left", "one-sided union axis"),
    ] {
        let offset = consumer_text.find(needle).unwrap() + needle.find('.').unwrap() + 1;
        assert_eq!(
            session.definition(&consumer, offset),
            None,
            "{label} must not resolve to an arbitrary owner"
        );
    }

    for member in ["edge", "samples"] {
        let decl = provider_text.find(&format!(" {member}")).unwrap() + 1;
        let refs = session.references(&provider, decl, true);
        for recv in ["u", "i", "d", "pr", "n"] {
            let needle = format!("{recv}.{member}");
            let offset = consumer_text.find(&needle).unwrap() + recv.len() + 1;
            assert!(
                refs.iter()
                    .any(|r| r.path == consumer_norm && r.span.start == offset),
                "missing cross-file reference for {needle}: {refs:?}"
            );
        }
    }

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn space_reference_example_checks() {
    let source = include_str!("../../../corpus/reference/keyword/spatium/spatium.fab");
    let session = WorkspaceSession::new(Config::default(), None);
    let analysis = session.inspect_ephemeral_source("spatium.fab", source);
    assert!(
        !analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "{:?}",
        analysis.diagnostics
    );
}

#[test]
fn ascription_namespace_fallback_covers_qualified_ambiguous_local_and_no_match() {
    let dir = fresh_temp_dir("ascribe_ns_fallback");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .expect("write faber.toml");

    let alpha_path = src_dir.join("alpha.fab");
    let alpha_src = "\
@ public
fn num() → signed {
    return 7
}
";
    fs::write(&alpha_path, alpha_src).expect("write alpha.fab");

    let beta_path = src_dir.join("beta.fab");
    let beta_src = "\
@ public
class BoxB {
    let signed value
}
";
    fs::write(&beta_path, beta_src).expect("write beta.fab");

    let gamma_path = src_dir.join("gamma.fab");
    let gamma_src = "\
@ public
fn unused() → signed {
    return 1
}
";
    fs::write(&gamma_path, gamma_src).expect("write gamma.fab");

    let consumer_path = src_dir.join("consumer.fab");
    let consumer_src = "\
import from \"./alpha\" let alpha
import from \"./beta\" let beta
import from \"./gamma\" let gamma

class LocalBox {
    let signed value
}

@ public
fn use_qualified() → beta.BoxB {
    let _ q ← { value ← 1 } ∷ beta.BoxB
    return q
}

@ public
fn use_ambiguous() → beta.BoxB {
    let _ amb ← { value ← alpha.num() } ∷ beta.BoxB
    return amb
}

@ public
fn use_local() → LocalBox {
    let _ loc ← { value ← 2 } ∷ LocalBox
    return loc
}
";
    fs::write(&consumer_path, consumer_src).expect("write consumer.fab");

    // Separate file where `BoxB` is aliased selectively and `gamma` is imported as a namespace
    // that does not appear in the ascription prefix, exercising the `find_map -> None` path.
    let no_match_path = src_dir.join("no_match.fab");
    let no_match_src = "\
import from \"./beta\" let { BoxB as AliasBox }
import from \"./gamma\" let gamma

@ public
fn wrap(signed BoxB) → AliasBox {
    let _ ? ← gamma.unused()
    return { value ← BoxB } ∷ AliasBox
}
";
    fs::write(&no_match_path, no_match_src).expect("write no_match.fab");

    let canonical_alpha = normalize_workspace_path(&alpha_path);
    let canonical_beta = normalize_workspace_path(&beta_path);
    let canonical_gamma = normalize_workspace_path(&gamma_path);
    let canonical_consumer = normalize_workspace_path(&consumer_path);

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, consumer_analysis) = session
        .analyze_file(&consumer_path)
        .expect("analyze consumer.fab");
    assert!(
        !consumer_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "expected no errors in consumer.fab, got {:?}",
        consumer_analysis.diagnostics
    );

    // 1. Qualified ascription records both namespace (`beta`) and type (`BoxB`) external refs.
    let q_expr = consumer_src
        .find("{ value ← 1 } ∷ beta.BoxB")
        .expect("find qualified ascription");
    let q_ns_start = q_expr + "{ value ← 1 } ∷ ".len();
    let q_type_start = q_ns_start + "beta.".len();
    let beta_ns_refs = consumer_analysis
        .index
        .external_refs_to(&canonical_beta, None);
    let beta_box_refs = consumer_analysis
        .index
        .external_refs_to(&canonical_beta, Some("BoxB"));
    assert!(
        beta_ns_refs.iter().any(|s| s.start == q_ns_start),
        "expected beta namespace ref at {q_ns_start}, got {beta_ns_refs:?}"
    );
    assert!(
        beta_box_refs.iter().any(|s| s.start == q_type_start),
        "expected BoxB external ref at {q_type_start}, got {beta_box_refs:?}"
    );

    // 2. Ambiguous prefix: both `alpha` and `beta` appear before `BoxB` in `expr.span`.
    // Preserves BTreeMap iteration order (`alpha` precedes `beta`).
    let amb_expr = consumer_src
        .find("{ value ← alpha.num() } ∷ beta.BoxB")
        .expect("find ambiguous ascription");
    let amb_alpha_start = amb_expr + "{ value ← ".len();
    let amb_type_start = amb_expr + "{ value ← alpha.num() } ∷ beta.".len();
    let alpha_ns_refs = consumer_analysis
        .index
        .external_refs_to(&canonical_alpha, None);
    let alpha_box_refs = consumer_analysis
        .index
        .external_refs_to(&canonical_alpha, Some("BoxB"));
    assert!(
        alpha_ns_refs.iter().any(|s| s.start == amb_alpha_start),
        "expected alpha namespace ref at {amb_alpha_start}, got {alpha_ns_refs:?}"
    );
    assert!(
        alpha_box_refs.iter().any(|s| s.start == amb_type_start),
        "expected BTreeMap-order fallback to record BoxB ref under alpha at {amb_type_start}, got {alpha_box_refs:?}"
    );

    // 3. Local resolution records no external refs for `LocalBox` and resolves locally.
    assert!(
        consumer_analysis
            .index
            .external_refs_to(&canonical_alpha, Some("LocalBox"))
            .is_empty()
    );
    assert!(
        consumer_analysis
            .index
            .external_refs_to(&canonical_beta, Some("LocalBox"))
            .is_empty()
    );
    assert!(
        consumer_analysis
            .index
            .external_refs_to(&canonical_gamma, None)
            .iter()
            .all(|s| s.start < consumer_src.find("class LocalBox").unwrap()),
        "unrelated gamma namespace must not be attributed to any ascription"
    );

    let local_decl = consumer_src
        .find("class LocalBox")
        .expect("find class LocalBox")
        + "class ".len();
    let local_type_start = consumer_src
        .find("{ value ← 2 } ∷ LocalBox")
        .expect("find local ascription")
        + "{ value ← 2 } ∷ ".len();
    let local_def = session
        .definition(&consumer_path, local_type_start)
        .expect("local definition for LocalBox");
    assert_eq!(local_def.path, canonical_consumer);
    assert_eq!(local_def.span.start, local_decl);

    // 4. No-match fallback records zero `gamma` external refs for the aliased `BoxB` ascription.
    let (_, no_match_analysis) = session
        .analyze_file(&no_match_path)
        .expect("analyze no_match.fab");
    assert!(
        !no_match_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "expected no errors in no_match.fab, got {:?}",
        no_match_analysis.diagnostics
    );
    let nm_box_start = no_match_src
        .find("value ← BoxB")
        .expect("find BoxB in no_match")
        + "value ← ".len();
    let nm_gamma_box_refs = no_match_analysis
        .index
        .external_refs_to(&canonical_gamma, Some("BoxB"));
    assert!(
        nm_gamma_box_refs.is_empty(),
        "expected no gamma ref for BoxB when gamma is absent from prefix, got {nm_gamma_box_refs:?}"
    );
    let nm_gamma_ns_refs = no_match_analysis
        .index
        .external_refs_to(&canonical_gamma, None);
    assert!(
        nm_gamma_ns_refs.iter().all(|s| s.end <= nm_box_start),
        "expected no gamma namespace ref attributed to the no-match ascription at {nm_box_start}, got {nm_gamma_ns_refs:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nested_space_point_members_navigate_across_qualified_and_selective_imports() {
    let dir = fresh_temp_dir("space-nested-members");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .unwrap();

    let provider = src.join("topology.fab");
    let provider_text = "\
@ public
space Worker {
    axis size team ∈ 0‥4
    axis size slot ∈ 0‥8
    with team ≢ 2
    fn key() → size ∴ team * 8 + slot
}

@ public
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> target ∈ Worker
    with sender.team ≡ target.team
    with sender.key() ≢ target.key()
}
";
    fs::write(&provider, provider_text).unwrap();

    let qualified_consumer = src.join("qualified.fab");
    let qualified_text = "\
import from \"./topology\" let topo

fn check(point<topo.Link> link) → unsigned {
    return link.sender.team + link.sender.key() + link.target.team
}

main {}
";
    fs::write(&qualified_consumer, qualified_text).unwrap();

    let selective_consumer = src.join("selective.fab");
    let selective_text = "\
import from \"./topology\" let { Link }

fn check(point<Link> link) → unsigned {
    return link.sender.team + link.sender.key() + link.target.team
}

main {}
";
    fs::write(&selective_consumer, selective_text).unwrap();

    let mut session = WorkspaceSession::new(Config::default(), None).with_roots([&dir]);
    let (_, provider_analysis) = session.analyze_file(&provider).unwrap();
    assert!(
        !provider_analysis
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "provider diagnostics: {:?}",
        provider_analysis.diagnostics
    );

    let provider_norm = normalize_workspace_path(&provider);
    let worker_team_decl = provider_text.find("axis size team").unwrap() + "axis size ".len();
    let worker_key_decl = provider_text.find("fn key()").unwrap() + "fn ".len();
    let link_sender_decl =
        provider_text.find("axis point<Worker> sender").unwrap() + "axis point<Worker> ".len();

    for (label, path, text) in [
        ("qualified", &qualified_consumer, qualified_text),
        ("selective", &selective_consumer, selective_text),
    ] {
        let (_, analysis) = session.analyze_file(path).unwrap();
        assert!(
            !analysis
                .diagnostics
                .iter()
                .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
            "{label} diagnostics: {:?}",
            analysis.diagnostics
        );

        let sender_off = text.find("link.sender.team").unwrap() + "link.".len();
        let sender_loc = session
            .definition(path, sender_off)
            .unwrap_or_else(|| panic!("{label}: expected definition for link.sender"));
        assert_eq!(sender_loc.path, provider_norm, "{label} link.sender path");
        assert_eq!(
            sender_loc.span.start, link_sender_decl,
            "{label} link.sender span"
        );

        let team_off = text.find("link.sender.team").unwrap() + "link.sender.".len();
        let team_loc = session
            .definition(path, team_off)
            .unwrap_or_else(|| panic!("{label}: expected definition for link.sender.team"));
        assert_eq!(
            team_loc.path, provider_norm,
            "{label} link.sender.team path"
        );
        assert_eq!(
            team_loc.span.start, worker_team_decl,
            "{label} link.sender.team span"
        );

        let key_off = text.find("link.sender.key()").unwrap() + "link.sender.".len();
        let key_loc = session
            .definition(path, key_off)
            .unwrap_or_else(|| panic!("{label}: expected definition for link.sender.key()"));
        assert_eq!(
            key_loc.path, provider_norm,
            "{label} link.sender.key() path"
        );
        assert_eq!(
            key_loc.span.start, worker_key_decl,
            "{label} link.sender.key() span"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
