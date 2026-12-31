use radix_browser_compute::wasm_glue::*;
use radix_module::diagnostics::DiagnosticId;
use std::fs;

fn leb(mut n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (n & 127) as u8;
        n >>= 7;
        out.push(byte | if n != 0 { 128 } else { 0 });
        if n == 0 {
            return out;
        }
    }
}

fn string(s: &str) -> Vec<u8> {
    let mut out = leb(s.len());
    out.extend(s.as_bytes());
    out
}

fn section(wasm: &mut Vec<u8>, id: u8, contents: &[u8]) {
    wasm.push(id);
    wasm.extend(leb(contents.len()));
    wasm.extend(contents);
}

// A real binary import section, plus exports needed by memory and callback seams.
fn fixture(module: &str, field: &str, params: &[u8], results: &[u8], kind: u8) -> Vec<u8> {
    let mut wasm = b"\0asm\x01\0\0\0".to_vec();
    let mut ty = vec![1, 0x60];
    ty.extend(leb(params.len()));
    ty.extend(params);
    ty.extend(leb(results.len()));
    ty.extend(results);
    section(&mut wasm, 1, &ty);
    let mut import = vec![1];
    import.extend(string(module));
    import.extend(string(field));
    import.push(kind);
    if kind == 0 {
        import.push(0);
    } else {
        import.extend([0, 1]);
    }
    section(&mut wasm, 2, &import);
    section(&mut wasm, 4, &[1, 0x70, 0, 1]);
    section(&mut wasm, 5, &[1, 0, 1]);
    let mut exports = vec![2];
    exports.extend(string("memory"));
    exports.extend([2, 0]);
    exports.extend(string("faber_callables"));
    exports.extend([1, 0]);
    section(&mut wasm, 7, &exports);
    wasm
}

#[test]
fn wasm_glue_inventory_and_seam() {
    let i = 0x7f;
    let f = 0x7c;
    for (name, params, results) in [
        ("dom.scope", vec![i], vec![i]),
        ("dom.text_set", vec![i, i], vec![]),
        ("canvas2d.context", vec![i], vec![i]),
        ("canvas2d.fill_rect", vec![i, f, f, f, f], vec![]),
        ("audio.context", vec![], vec![i]),
        ("audio.play", vec![i, i, i], vec![]),
        ("audio.on_ended", vec![i, i], vec![]),
    ] {
        for module in ["pagina", "tela", "web"] {
            let bytes = fixture(module, name, &params, &results, 0);
            let glue = generate_browser_glue(&bytes, "a\" b.wasm").unwrap();
            assert_eq!(glue, generate_browser_glue(&bytes, "a\" b.wasm").unwrap());
            assert!(glue.starts_with(BROWSER_HOST));
            assert!(glue.contains("encodeURIComponent(\"a\\\" b.wasm\")"));
        }
        assert!(generate_browser_glue(&fixture("web", name, &[f], &[], 0), "a.wasm").is_err());
    }
    for fragment in [
        "texts.read(selH)",
        "handles.get(nodeH, \"seam\")",
        "canvas.getContext('2d')",
        "ctx.fillRect",
        "new Float64Array",
        "getChannelData(0).set(samples)",
        "table.get(id - 1)",
        "source.onended",
    ] {
        let expected = fragment;
        assert!(
            generate_browser_glue(b"\0asm\x01\0\0\0", "x.wasm")
                .unwrap()
                .contains(expected),
            "{expected}"
        );
    }
    let (_, host) = BROWSER_HOST.split_once("  const rtV1 = {").unwrap();
    let (host, _) = host.split_once("  // --- Aggregate").unwrap();
    let mut count = 0;
    for line in host.lines() {
        if let Some(name) = line
            .strip_prefix("    ")
            .and_then(|l| l.split_once('('))
            .map(|x| x.0)
            .filter(|n| n.starts_with("__faber_rt_v1_"))
        {
            count += 1;
            assert!(runtime_row(name), "{name}");
            assert!(
                generate_browser_glue(&fixture("faber_rt_v1", name, &[], &[], 0), "x.wasm").is_ok(),
                "{name}"
            );
        }
    }
    assert!(count > 50);
    for (module, name, kind) in [
        ("faber_rt_v1", "__faber_rt_v1_not_real", 0),
        ("faber_aggregate", "struct_", 0),
        ("faber_aggregate", "field_i32_to_bogus", 0),
        ("faber_external", "callback", 0),
        ("other", "foo", 0),
        ("web", "dom.nope", 0),
        ("web", "dom.scope", 2),
    ] {
        let error =
            generate_browser_glue(&fixture(module, name, &[i], &[i], kind), "a.wasm").unwrap_err();
        assert_eq!(
            error.diagnostic_id,
            Some(DiagnosticId::WasmBrowserGlueUnresolvedImport)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "module" && a.value == module)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "field" && a.value == name)
        );
    }
    for name in [
        "genus_id",
        "struct_1",
        "field_i32_to_f64",
        "set_field_i32_i64",
    ] {
        assert!(
            generate_browser_glue(&fixture("faber_aggregate", name, &[], &[], 0), "x.wasm").is_ok()
        );
    }
    assert!(generate_browser_glue(b"\0asm\x01", "x.wasm").is_err());
    assert!(generate_browser_glue(b"\0asm\x01\0\0\0", "../evil.wasm").is_err());
    let mut no_exports = fixture("web", "audio.play", &[i, i, i], &[], 0);
    // Strip the known final export section, keeping a structurally valid module.
    let export_size = 2 + 1 + (1 + "memory".len() + 2) + (1 + "faber_callables".len() + 2);
    no_exports.truncate(no_exports.len() - export_size);
    let error = generate_browser_glue(&no_exports, "x.wasm").unwrap_err();
    assert_eq!(
        error.diagnostic_id,
        Some(DiagnosticId::WasmBrowserGlueUnresolvedImport)
    );
    let mut no_table = fixture("web", "audio.on_ended", &[i, i], &[], 0);
    no_table.truncate(no_table.len() - export_size);
    assert_eq!(
        generate_browser_glue(&no_table, "x.wasm")
            .unwrap_err()
            .diagnostic_id,
        Some(DiagnosticId::WasmBrowserGlueUnresolvedImport)
    );
}

#[test]
fn wasm_glue_product_and_refusal() {
    use faber_cli::package::{build_wasm_browser_product, read_manifest};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("src")).unwrap();
    let entry = root.join("src/main.fab");
    fs::write(&entry, "main {}\n").unwrap();
    let manifest = root.join("faber.toml");
    fs::write(&manifest, "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nentry = \"main.fab\"\n[build]\ntarget = \"wasm\"\nkind = \"bin\"\n[product]\nkind = \"browser-app\"\nemit = \"wasm\"\nout = \"dist\"\ntemplates = \"pages\"\nstyles = \"styles\"\npublic = \"public\"\n").unwrap();
    let product = read_manifest(&manifest).unwrap().product.unwrap();
    let build = |bytes: &[u8]| {
        build_wasm_browser_product(root, &entry, &product, |_, out| {
            fs::write(out, bytes).unwrap();
            Ok(())
        })
    };
    let error = build(&fixture("unknown", "scope", &[0x7f], &[0x7f], 0)).unwrap_err();
    assert_eq!(
        error.diagnostic_id,
        Some(DiagnosticId::WasmBrowserGlueUnresolvedImport)
    );
    assert!(!root.join("dist").exists());
    let good = b"\0asm\x01\0\0\0";
    let published = build(good).unwrap();
    assert!(published.glue_path.ends_with("generated/wasm/browser.mjs"));
    let glue = fs::read(&published.glue_path).unwrap();
    assert!(
        String::from_utf8_lossy(&fs::read(&published.esm_entry).unwrap()).contains("loadFaber")
    );
    assert!(
        String::from_utf8_lossy(&fs::read(published.out_dir.join("product.json")).unwrap())
            .contains("generated/wasm/browser.mjs")
    );
    for (module, name) in [("unknown", "scope"), ("web", "dom.unknown")] {
        let err = build(&fixture(module, name, &[0x7f], &[0x7f], 0)).unwrap_err();
        assert_eq!(
            err.diagnostic_id,
            Some(DiagnosticId::WasmBrowserGlueUnresolvedImport)
        );
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "module" && a.value == module)
        );
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "field" && a.value == name)
        );
        assert_eq!(fs::read(&published.glue_path).unwrap(), glue);
        assert_eq!(fs::read(&published.wasm_module).unwrap(), good);
        assert!(
            fs::read_dir(root).unwrap().all(|e| !e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp"))
        );
    }
}

fn seam_guest_fixture() -> Vec<u8> {
    wat::parse_str(
        r##"(module
      (import "faber_rt_v1" "__faber_rt_v1_text_from_mem" (func $text (param i32 i32) (result i32)))
      (import "web" "dom.scope" (func $scope (param i32) (result i32)))
      (import "web" "dom.text_set" (func $set (param i32 i32)))
      (import "web" "canvas2d.context" (func $canvas (param i32) (result i32)))
      (import "web" "canvas2d.fill_rect" (func $rect (param i32 f64 f64 f64 f64)))
      (import "web" "audio.context" (func $audio (result i32)))
      (import "web" "audio.play" (func $play (param i32 i32 i32)))
      (import "web" "audio.on_ended" (func $ended (param i32 i32)))
      (memory (export "memory") 1)
      (table (export "faber_callables") 1 funcref)
      (elem (i32.const 0) $callback)
      (data (i32.const 0) "#canvashello")
      (global $node (mut i32) (i32.const 0))
      (global $ctx (mut i32) (i32.const 0))
      (global $audio_ctx (mut i32) (i32.const 0))
      (global $called (export "called") (mut i32) (i32.const 0))
      (func $callback (global.set $called (i32.add (global.get $called) (i32.const 1))))
      (func (export "setup")
        (global.set $node (call $scope (call $text (i32.const 0) (i32.const 7))))
        (global.set $ctx (call $canvas (global.get $node)))
        (global.set $audio_ctx (call $audio)))
      (func (export "draw")
        (call $set (global.get $node) (call $text (i32.const 7) (i32.const 5)))
        (call $rect (global.get $ctx) (f64.const 1) (f64.const 2) (f64.const 3) (f64.const 4)))
      (func (export "play")
        (call $ended (global.get $audio_ctx) (i32.const 1))
        (call $play (global.get $audio_ctx) (i32.const 16) (i32.const 2)))
      (func (export "bad_callback") (call $ended (global.get $audio_ctx) (i32.const 0)))
      (func (export "bad_handle") (call $set (i32.const 999) (i32.const 0)))
      (func (export "bad_slice") (call $play (global.get $audio_ctx) (i32.const 17) (i32.const 2)))
    )"##,
    )
    .unwrap()
}

#[test]
#[ignore = "toolchain test: spawns node; run with the toolchain runner"]
fn wasm_glue_seam_node_smoke() {
    use std::process::Command;
    if Command::new("node").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let binary = seam_guest_fixture();
    fs::write(dir.path().join("fixture.wasm"), &binary).unwrap();
    fs::write(
        dir.path().join("browser.mjs"),
        generate_browser_glue(&binary, "fixture.wasm").unwrap(),
    )
    .unwrap();
    fs::write(dir.path().join("smoke.mjs"), r#"
import { browserSeams, instantiateFaber } from './browser.mjs';
import { readFile } from 'node:fs/promises';
const node = { textContent: '', getContext(kind) { return this.context = { kind, fillRect(...args) { this.args = args; } }; } };
let source, copied;
class AudioContext {
  constructor() { this.sampleRate = 48000; this.destination = {}; }
  createBuffer(channels, length, rate) {
    if (channels !== 1 || rate !== 48000) throw Error('buffer shape');
    return { getChannelData: () => copied = new Float32Array(length) };
  }
  createBufferSource() { return source = { connect() {}, start() {} }; }
}
const fake = { AudioContext, document: { querySelector: s => { if (s !== '#canvas') throw Error('selector'); return node; } } };
const result = instantiateFaber(await readFile(new URL('./fixture.wasm', import.meta.url)), { seams: browserSeams(fake) });
if (!(result.instance instanceof WebAssembly.Instance)) throw Error('instance');
const guest = result.exports;
guest.setup();
// The context and node handles must survive separate guest calls and allocations.
guest.draw();
node.textContent = '';
guest.draw();
if (node.textContent !== 'hello') throw Error('text');
// Return the same context object to observe the actual browser call.
if (node.context.args.join() !== '1,2,3,4') throw Error('canvas');
const samples = new Float64Array(guest.memory.buffer, 16, 2);
samples.set([0.25, 0.5]);
guest.play();
samples[0] = 0;
if (copied[0] !== 0.25 || copied[1] !== 0.5) throw Error('borrow escaped');
source.onended();
if (guest.called.value !== 1) throw Error('guest callback');
for (const fn of [guest.bad_callback, guest.bad_handle, guest.bad_slice]) {
  let rejected = false;
  try { fn(); } catch { rejected = true; }
  if (!rejected) throw Error('invalid ABI input accepted');
}
"#).unwrap();
    assert!(
        Command::new("node")
            .arg(dir.path().join("smoke.mjs"))
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn wasm_glue_seam_fixture_and_non_browser_isolation() {
    use crate::emit::compile_package_clif;
    use radix_module::{codegen::Target, driver::Config};

    let dir = tempfile::tempdir().unwrap();
    fs::create_dir(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"isolation\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(dir.path().join("src/main.fab"), "main { }\n").unwrap();
    let seams = crate::test_support::test_mir_seams();
    let compile = || {
        compile_package_clif(
            &Config::default().with_target(Target::MirClif),
            dir.path(),
            &seams,
        )
    };
    let before = compile();
    assert!(before.output.is_some(), "{:?}", before.diagnostics);
    let binary = seam_guest_fixture();
    let glue = generate_browser_glue(&binary, "fixture.wasm").unwrap();
    assert_eq!(
        glue,
        generate_browser_glue(&binary, "fixture.wasm").unwrap()
    );
    let after = compile();
    let (
        Some(radix_module::Output::ClifObject(before)),
        Some(radix_module::Output::ClifObject(after)),
    ) = (before.output, after.output)
    else {
        panic!("expected CLIF object output");
    };
    assert_eq!(
        before.bytes, after.bytes,
        "browser generation must not affect ordinary object emission"
    );
    assert!(!dir.path().join("browser.mjs").exists());
}

#[test]
fn emitter_runtime_imports_are_accepted_by_browser_glue() {
    let source = include_str!("../../../emitters/wasm/src/module_builder.fab");
    let mut names = std::collections::BTreeSet::new();
    for part in source.split('"') {
        if part.starts_with("__faber_rt_v1_")
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            names.insert(part);
        }
    }
    assert!(names.len() > 290);
    for name in names {
        assert!(
            generate_browser_glue(&fixture("faber_rt_v1", name, &[], &[], 0), "x.wasm").is_ok(),
            "{name}"
        );
    }
}
