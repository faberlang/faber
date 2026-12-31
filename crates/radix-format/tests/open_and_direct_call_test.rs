//! Formatting/conversion round-trip and Cranelift JIT execution coverage for
//! `open '<route>' [(opener)]` (`aperi`) and direct-return `call '<route>' [(opener)]` (`ad`).

use radix_format::reemit_faber;
use radix_module::driver::{Config, FormatStyle, ModuleCompileRequest, Session, compile};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use radix_module::{ClifEngine, Output, Target};

fn load_pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack")
}

fn reemit_once(source: &str, from_locale: &str, to_locale: &str, style: FormatStyle) -> String {
    let from_pack = load_pack(from_locale);
    let to_pack = load_pack(to_locale);
    let config = Config::default()
        .with_resolved_locale_pack(from_pack)
        .with_format_style(style);
    let session = Session::new(config);
    let result = reemit_faber(&session, &to_pack, "open-direct-call-probe.fab", source);
    assert!(
        result.success(),
        "reemit failed ({from_locale} -> {to_locale}, {style:?}): {:?}\n--- source ---\n{source}",
        result.diagnostics
    );
    result.output.expect("reemit output").code
}

#[test]
fn open_and_direct_call_roundtrip_across_styles_and_locales() {
    let en_source = r#"class VolumeSpace {
    let signed available
}

fn open(string path) → string {
    return path
}

answer '@demo/fs:volume_space' (string path) external → VolumeSpace

answer '@demo/fs:read_text' (string path) external → string ∪ none

answer '@demo/hud:show' (string msg) external → void

answer '@demo/num:stream' (signed n) generator → signed {
    yield n
}

fn probe(string path) → string ∪ none {
    let string p ← open(path)
    call '@demo/hud:show' (p) ⊥ pass
    let channel<signed, int> ch ← open '@demo/num:stream' (3)
    let list<signed> ? ← ch ↦ list<signed>
    return call '@demo/fs:read_text' (p) ⊥ null
}

main {
    let VolumeSpace ? ← call '@demo/fs:volume_space' ("/")
    call '@demo/hud:show' ("boot")
}
"#;

    let preserved = reemit_once(en_source, "en", "en", FormatStyle::Preserve);
    assert_eq!(preserved, en_source);

    let la = reemit_once(en_source, "en", "la", FormatStyle::Preserve);
    assert!(la.contains("aperi '@demo/num:stream' (3)"), "{la}");
    assert!(la.contains("ad '@demo/hud:show' (p) ⊥ tacet"), "{la}");
    assert!(la.contains("ad '@demo/fs:volume_space' (\"/\")"), "{la}");
    assert!(!la.contains("↦ VolumeSpace"), "{la}");

    let back = reemit_once(&la, "la", "en", FormatStyle::Preserve);
    assert_eq!(back, en_source);

    let canonical = reemit_once(en_source, "en", "en", FormatStyle::Canonical);
    let canonical_twice = reemit_once(&canonical, "en", "en", FormatStyle::Canonical);
    assert_eq!(canonical, canonical_twice);
    let collapsed = canonical.split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(
        reemit_once(&collapsed, "en", "en", FormatStyle::Canonical),
        canonical
    );

    let compact = reemit_once(&canonical, "en", "en", FormatStyle::Compact);
    assert_eq!(
        reemit_once(&compact, "en", "en", FormatStyle::Compact),
        compact
    );
}

#[test]
fn direct_call_and_open_execute_classes_optionals_void_recovery_and_streams_on_clif_jit() {
    let source = r#"
class VolumeSpace {
    let string label
    let signed available
}

fn open(string label) → string {
    return label
}

answer '@demo/fs:volume_space' (string label) → VolumeSpace {
    return VolumeSpace { label ← label, available ← 512 }
}

answer '@demo/fs:volumes' () → list<VolumeSpace> {
    return [
        VolumeSpace { label ← "/", available ← 512 },
        VolumeSpace { label ← "/data", available ← 1024 }
    ]
}

answer '@demo/fs:read_text' (string key) → string ∪ none ⇥ string {
    if key ≡ "boom" {
        throw "io fault"
    }
    if key ≡ "missing" {
        return null
    }
    return "text:§0"(key)
}

answer '@demo/hud:show' (string msg) → void ⇥ string {
    if msg ≡ "fail" {
        throw "hud fault"
    }
}

answer '@demo/num:count_to' (signed limit) generator → signed {
    for inclusive limit let i {
        yield i
    }
}

fn safe_hud(string msg) → void {
    call '@demo/hud:show' (msg) ⊥ pass
}

fn safe_read(string key) → string ∪ none {
    return call '@demo/fs:read_text' (key) ⊥ null
}

main {
    let string root ← open("/")
    let VolumeSpace space ← call '@demo/fs:volume_space' (root)
    assert space.label ≡ "/"
    assert space.available ≡ 512

    let list<VolumeSpace> all_vols ← call '@demo/fs:volumes'
    assert all_vols.length() ≡ 2
    assert all_vols[1].available ≡ 1024

    let string ∪ none ok_val ← safe_read("readme")
    let string ∪ none miss_val ← safe_read("missing")
    let string ∪ none rec_val ← safe_read("boom")
    assert (ok_val coalesce "none") ≡ "text:readme"
    assert miss_val ⊨ none
    assert rec_val ⊨ none

    call '@demo/hud:show' ("direct")
    safe_hud("ok")
    safe_hud("fail")

    let channel<signed, int> stream ← open '@demo/num:count_to' (3)
    let list<signed> nums ← stream ↦ list<signed>
    assert nums.length() ≡ 4
    assert nums[3] ≡ 3
}
"#;
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(
                radix_module::installed_clif_runtime().unwrap().clone(),
            )),
    );
    let result = compile(
        &session,
        "direct-call-and-open.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        result.success(),
        "compile diagnostics: {:?}",
        result.diagnostics
    );
    let Some(Output::ClifJit(output)) = result.output else {
        panic!("JIT compilation failed: {:?}", result.diagnostics);
    };
    let mut status = None;
    unsafe {
        (radix_module::installed_clif_host_ops()
            .expect("host ops")
            .run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((output.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
}
