use super::*;

// ---------------------------------------------------------------------------
// G10 WEB1 — tela framework package contract
// ---------------------------------------------------------------------------

/// Lock a consumer app against a `tela` provider (web-mig U2):
/// the `WebController` annotation contract and the DOM `Scope` genus come
/// from `tela:web` / `tela:dom`.
fn write_tela_consumer_app(app: &Path, lib: &Path, entry_body: &str) {
    fs::create_dir_all(app.join("src")).expect("app src");
    let interface_root = lib.join("src");
    fs::write(
        app.join("faber.toml"),
        r#"[package]
name = "g10-tela-app"
version = "0.1.0"

[paths]
entry = "main.fab"

[reader]
locale = "en"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"

[dependencies]
tela = "0.1.0"
"#,
    )
    .expect("app manifest");
    fs::write(
        app.join("faber.lock"),
        format!(
            r#"
[[package]]
name = "tela"
version = "0.1.0"
source = "path"
package_root = "{package_root}"
kind = "lib"
target_language = "ts"
target_triple = "browser"
target_manifest = ""
interface_root = "{interface_root}"
artifact = ""
crate = "tela"
rustc = ""
"#,
            package_root = lib.display(),
            interface_root = interface_root.display(),
        ),
    )
    .expect("lock");
    fs::write(app.join("src/main.fab"), entry_body).expect("entry");
}

/// Write a minimal `tela` provider package: the `WebController` annotation
/// contract (`tela:web`) and the DOM surface (`tela:dom`) with a TS binding
/// shim. Consumer fixtures lock this package as `tela`, so origin verification
/// runs against the tela provider identity without a live tela or faber-web
/// checkout.
///
/// Public marks: `WebController`, `Scope`, `Element`, `FrameState`,
/// `SubmitOptions`, `scope`, `require`, `text_set`, `on_submit`, `on_frame`.
/// That is the post-U1 tela public set these fixtures need. Live tela in this
/// packet (pre-U1) marks only `Scope` + `WebController`; the extra marks here
/// are the documented delta, not a byte-mirror of the checkout.
fn write_synthetic_tela_lib(lib: &Path) {
    fs::create_dir_all(lib.join("src")).expect("lib src");
    fs::create_dir_all(lib.join("bindings")).expect("lib bindings");
    fs::create_dir_all(lib.join("runtime")).expect("lib runtime");
    fs::write(
        lib.join("faber.toml"),
        r#"[package]
name = "tela"
version = "0.1.0"

[library]
provider = "tela"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["ts"]

[target.ts]
bindings = "bindings/ts.toml"

[reader]
locale = "en"
"#,
    )
    .expect("tela manifest");
    fs::write(
        lib.join("src/web.fab"),
        r#"+++
locale = "en"
+++

# tela:web fixture — the WebController annotation contract (en surface,
# mirroring tela/src/web.fab's shape for the tela provider).

@ public
@ annotation { target = fn }
class WebController {
    mut string selector
}
"#,
    )
    .expect("web.fab");
    fs::write(
        lib.join("runtime/web.ts"),
        "export function webNoop(): void {}\n",
    )
    .expect("web shim");
    fs::write(
        lib.join("src/dom.fab"),
        r#"+++
locale = "en"
+++

# tela:dom fixture — the DOM surface (en), mirroring tela/src/dom.fab's
# shape for the symbols these product tests import.

@ public
class Scope {
    mut string selector = ""
}

@ public
class Element {
    mut string selector = ""
}

@ public
class FrameState {
    mut int frame = 0
    mut f32 time_ms = 0.0
    mut f32 delta_ms = 0.0
}

@ public
class SubmitOptions {
    mut bool prevent_default = true
}

class Subscription {
    mut int id = 0
}

type SubmitHandler = (Element) → void

type FrameHandler = (FrameState) → void

@ public
fn scope(string selector) → Scope {
    return Scope { selector = selector }
}

@ public
fn require(Scope scope, string selector) → Element {
    return Element { selector = selector }
}

@ public
fn text_set(Element element, string value) → void {
    print element
    print value
}

@ public
fn on_submit(Element element, SubmitOptions options, SubmitHandler handler) → Subscription {
    print element
    print options
    print handler
    return Subscription { id = 0 }
}

@ public
fn on_frame(FrameHandler handler) → Subscription {
    print handler
    return Subscription { id = 0 }
}
"#,
    )
    .expect("dom.fab");
    fs::write(
        lib.join("bindings/ts.toml"),
        r#"[shim]
path = "runtime/dom.ts"

[shims.web]
path = "runtime/web.ts"

[functions."tela:web.noop"]
symbol = "webNoop"

[functions."tela:dom.scope"]
symbol = "webDomScope"

[functions."tela:dom.require"]
symbol = "webDomRequire"

[functions."tela:dom.text_set"]
symbol = "webDomTextSet"

[functions."tela:dom.on_submit"]
symbol = "webDomOnSubmit"

[functions."tela:dom.on_frame"]
symbol = "webDomOnFrame"
"#,
    )
    .expect("ts.toml");
    fs::write(
        lib.join("runtime/dom.ts"),
        r"export type WebDomScope = { readonly root: ParentNode; readonly selector: string };
export type WebDomElement = { readonly selector: string };
export type WebDomEvent = { readonly kind: string };
export type WebDomFrameState = { readonly frame: number };
export type WebDomResizeState = { readonly width: number };
export type WebDomKeyboardState = { readonly key: string };
export type WebDomPointerState = { readonly x: number };
export type WebDomFocusState = { readonly focused: boolean };
export type WebDomPointerLockState = { readonly locked: boolean };
export type WebDomSubscription = { unsubscribe(): void };
export type WebDomSubmitOptions = { readonly prevent_default: boolean };
export type WebDomFetchRequest = { readonly url: string };
export type WebDomFetchResponse = { readonly status: number };
export type WebDomEventHandler = (event: WebDomEvent) => void;
export type WebDomInputHandler = (element: WebDomElement, value: string) => void;
export type WebDomSubmitHandler = (form: WebDomElement) => void;
export type WebDomFrameHandler = (state: WebDomFrameState) => void;
export type WebDomResizeHandler = (state: WebDomResizeState) => void;
export type WebDomKeyboardHandler = (state: WebDomKeyboardState) => void;
export type WebDomPointerHandler = (state: WebDomPointerState) => void;
export type WebDomFocusHandler = (state: WebDomFocusState) => void;
export type WebDomPointerLockHandler = (state: WebDomPointerLockState) => void;

export function webDomScope(selector: string): WebDomScope {
    return { root: globalThis.document, selector };
}

export function webDomRequire(scope: WebDomScope, selector: string): WebDomElement {
    return { selector };
}

export function webDomTextSet(element: WebDomElement, value: string): void {
    void element;
    void value;
}

export function webDomOnSubmit(
    form: WebDomElement,
    options: WebDomSubmitOptions,
    handler: WebDomSubmitHandler,
): WebDomSubscription {
    void form;
    void options;
    void handler;
    return { unsubscribe() {} };
}

export function webDomOnFrame(handler: WebDomFrameHandler): WebDomSubscription {
    void handler;
    return { unsubscribe() {} };
}
",
    )
    .expect("dom shim");
}

/// Import only `tela:web` and define a local `Scope` for shadowing tests.
fn write_tela_consumer_app_with_only_web_import(app: &Path, lib: &Path) {
    write_tela_consumer_app(
        app,
        lib,
        r##"
import from "tela:web" web

class Scope {
    mut string selector = ""
}

@ WebController { selector = "#shell" }
fn shell(Scope scope) → void {}
"##,
    );
}

#[test]
fn g10_web1_tela_package_exports_controller_contract() {
    let root = test_temp_dir("g10-web1-tela-contract");
    let lib = root.join("tela");
    write_synthetic_tela_lib(&lib);

    let package = analyze_with_faber_seams(&Config::default(), &lib).expect("analyze tela package");
    let unit = package
        .nodes
        .values()
        .find(|unit| unit.path.ends_with("web.fab"))
        .expect("web.fab unit");
    let export = unit
        .file_interface
        .exports
        .get("WebController")
        .expect("WebController export");
    let FileExportKind::Struct(strukt) = &export.kind else {
        panic!("WebController must be a struct export");
    };
    let contract = strukt
        .annotation_contract
        .as_ref()
        .expect("WebController must carry annotation_contract");
    // Annotation contracts store the Latin identity surface (`functio` /
    // `textus`), even when the package is authored in en.
    assert_eq!(contract.target, "functio");
    assert_eq!(contract.fields.len(), 1);
    assert_eq!(contract.fields[0].name, "selector");
    assert_eq!(contract.fields[0].ty, "textus");
    let identity = contract
        .qualified_identity
        .as_ref()
        .expect("WebController identity must be qualified");
    assert_eq!(identity.provider, "package");
    assert_eq!(identity.package.as_deref(), Some("tela"));
    assert_eq!(identity.export_name, "WebController");
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web2_product_static_assets_are_deterministic_and_manifested() {
    let dir = test_temp_dir("g10-web2-static-assets");
    write_browser_product_manifest(&dir, r"");
    write_static_asset_roots(&dir);
    fs::write(dir.join("pages/index.html"), "<main>Hello</main>\n").expect("page");
    fs::write(dir.join("styles/site.css"), "main { color: red; }\n").expect("style");
    fs::write(dir.join("public/logo.svg"), "<svg/>\n").expect("public");

    let manifest = read_manifest(&dir.join("faber.toml")).expect("manifest");
    let first = build_browser_product_static_assets(&dir, manifest.product.as_ref().unwrap())
        .expect("first static build");
    let first_manifest = fs::read_to_string(&first.manifest_path).expect("first manifest");
    let first_assets = first
        .assets
        .iter()
        .map(|asset| {
            (
                asset.kind,
                asset
                    .output
                    .strip_prefix(&first.out_dir)
                    .unwrap()
                    .to_path_buf(),
                asset.sha256.clone(),
            )
        })
        .collect::<Vec<_>>();

    let second = build_browser_product_static_assets(&dir, manifest.product.as_ref().unwrap())
        .expect("second static build");
    let second_manifest = fs::read_to_string(&second.manifest_path).expect("second manifest");
    let second_assets = second
        .assets
        .iter()
        .map(|asset| {
            (
                asset.kind,
                asset
                    .output
                    .strip_prefix(&second.out_dir)
                    .unwrap()
                    .to_path_buf(),
                asset.sha256.clone(),
            )
        })
        .collect::<Vec<_>>();

    assert_eq!(first_manifest, second_manifest);
    assert_eq!(first_assets, second_assets);
    assert!(first.out_dir.join("pages/index.html").is_file());
    assert!(first.out_dir.join("styles/site.css").is_file());
    assert!(first.out_dir.join("public/logo.svg").is_file());
    assert!(first_manifest.contains("pages/index.html"));
    assert!(first_manifest.contains("styles/site.css"));
    assert!(first_manifest.contains("public/logo.svg"));
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web2_product_static_assets_fail_closed_on_missing_root_collision_and_stale_output() {
    let missing = test_temp_dir("g10-web2-missing-root");
    write_browser_product_manifest(&missing, r"");
    fs::create_dir_all(missing.join("pages")).expect("pages");
    fs::create_dir_all(missing.join("styles")).expect("styles");
    let manifest = read_manifest(&missing.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(&missing, manifest.product.as_ref().unwrap())
        .expect_err("missing public root fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_asset_root_missing")
    );

    let collision = test_temp_dir("g10-web2-collision");
    write_browser_product_manifest(
        &collision,
        r#"
templates = "pages"
styles = "pages"
public = "public"
"#,
    );
    write_static_asset_roots(&collision);
    fs::write(
        collision.join("pages/shared.txt"),
        "same source, same output\n",
    )
    .expect("shared");
    let manifest = read_manifest(&collision.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(&collision, manifest.product.as_ref().unwrap())
        .expect_err("duplicate output fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_asset_collision")
    );

    let stale = test_temp_dir("g10-web2-stale-output");
    write_browser_product_manifest(&stale, r"");
    write_static_asset_roots(&stale);
    fs::write(stale.join("pages/index.html"), "ok\n").expect("page");
    fs::create_dir_all(stale.join("dist/pages")).expect("dist pages");
    fs::write(stale.join("dist/pages/old.html"), "stale\n").expect("stale");
    let manifest = read_manifest(&stale.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(&stale, manifest.product.as_ref().unwrap())
        .expect_err("stale output fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_stale_output")
    );

    // Manifest path collides with a planned asset output → fail closed.
    let manifest_collision = test_temp_dir("g10-web2-manifest-collision");
    fs::write(
        manifest_collision.join("faber.toml"),
        r#"[package]
name = "web2-manifest-collision"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "pages"
styles = "styles"
public = "public"
assets_manifest = "pages/index.html"
"#,
    )
    .expect("manifest");
    write_static_asset_roots(&manifest_collision);
    fs::write(
        manifest_collision.join("pages/index.html"),
        "manifest will overwrite me\n",
    )
    .expect("colliding asset");
    let manifest = read_manifest(&manifest_collision.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(
        &manifest_collision,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("manifest/asset collision fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );

    // Controllers-json path collides with a planned asset output → fail closed.
    // Regression for auditor-1 block_ship on b0c0e3d: the manifest collision
    // guard existed, but controllers_json was unchecked.
    let controllers_collision = test_temp_dir("g10-web2-controllers-collision");
    fs::write(
        controllers_collision.join("faber.toml"),
        r#"[package]
name = "web2-controllers-collision"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "pages"
styles = "styles"
public = "public"
controllers_json = "pages/index.html"
"#,
    )
    .expect("manifest");
    write_static_asset_roots(&controllers_collision);
    fs::write(
        controllers_collision.join("pages/index.html"),
        "controllers will overwrite me\n",
    )
    .expect("colliding asset");
    let manifest = read_manifest(&controllers_collision.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(
        &controllers_collision,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("controllers_json/asset collision fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );

    // Controllers-json path equals assets-manifest path → fail closed.
    let self_collision = test_temp_dir("g10-web2-output-self-collision");
    fs::write(
        self_collision.join("faber.toml"),
        r#"[package]
name = "web2-output-self-collision"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "pages"
styles = "styles"
public = "public"
assets_manifest = "shared.json"
controllers_json = "shared.json"
"#,
    )
    .expect("manifest");
    write_static_asset_roots(&self_collision);
    let manifest = read_manifest(&self_collision.join("faber.toml")).expect("manifest");
    let err =
        build_browser_product_static_assets(&self_collision, manifest.product.as_ref().unwrap())
            .expect_err("generated output self-collision fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );

    // Static asset inside generated directory (faber-ts) → fail closed.
    // Regression for auditor-1 block_ship 272ca15: equality-only collision
    // check did not reject static assets whose output lands inside a
    // generated directory. The generated `faber-ts/` owns its subtree, so any
    // planned static asset at `dist/faber-ts/**` must collide.
    let generated_dir_collision = test_temp_dir("g10-web2-generated-dir-collision");
    fs::write(
        generated_dir_collision.join("faber.toml"),
        r#"[package]
name = "web2-generated-dir-collision"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "faber-ts"
styles = "styles"
public = "public"
"#,
    )
    .expect("manifest");
    fs::create_dir_all(generated_dir_collision.join("faber-ts")).expect("faber-ts source");
    fs::create_dir_all(generated_dir_collision.join("styles")).expect("styles");
    fs::create_dir_all(generated_dir_collision.join("public")).expect("public");
    fs::write(
        generated_dir_collision.join("faber-ts/main.ts"),
        "STATIC MAIN TS SENTINEL\n",
    )
    .expect("static inside generated dir");
    let manifest = read_manifest(&generated_dir_collision.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(
        &generated_dir_collision,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("static asset inside generated directory fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );

    // Static asset inside generated directory (faber-esm) → fail closed.
    let esm_collision = test_temp_dir("g10-web2-esm-dir-collision");
    fs::write(
        esm_collision.join("faber.toml"),
        r#"[package]
name = "web2-esm-dir-collision"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "pages"
styles = "styles"
public = "faber-esm"
"#,
    )
    .expect("manifest");
    fs::create_dir_all(esm_collision.join("pages")).expect("pages");
    fs::create_dir_all(esm_collision.join("styles")).expect("styles");
    fs::create_dir_all(esm_collision.join("faber-esm")).expect("faber-esm source");
    fs::write(esm_collision.join("faber-esm/polyfill.js"), "export {}\n")
        .expect("static inside generated dir");
    let manifest = read_manifest(&esm_collision.join("faber.toml")).expect("manifest");
    let err =
        build_browser_product_static_assets(&esm_collision, manifest.product.as_ref().unwrap())
            .expect_err("static asset inside generated esm directory fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );
}

fn write_browser_product_manifest(root: &Path, product_overrides: &str) {
    fs::write(
        root.join("faber.toml"),
        format!(
            r#"[package]
name = "web2-static"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
assets_manifest = "faber-assets.json"
{product_overrides}
"#
        ),
    )
    .expect("manifest");
}

fn write_static_asset_roots(root: &Path) {
    fs::create_dir_all(root.join("pages")).expect("pages");
    fs::create_dir_all(root.join("styles")).expect("styles");
    fs::create_dir_all(root.join("public")).expect("public");
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web2_product_wasm_reservations_are_exclusive_and_fail_closed() {
    let wasm_only = test_temp_dir("g10-web2-wasm-only-reservation");
    write_browser_product_manifest(
        &wasm_only,
        r#"
[product.wasm]
source = "modules"
"#,
    );
    write_static_asset_roots(&wasm_only);
    let manifest = read_manifest(&wasm_only.join("faber.toml")).expect("manifest");
    build_browser_product_static_assets(&wasm_only, manifest.product.as_ref().unwrap())
        .expect("wasm-only reservation preflights without an ancestor self-collision");

    let both = test_temp_dir("g10-web2-shaders-and-wasm-reservation");
    write_browser_product_manifest(
        &both,
        r#"
[product.shaders]
source = "shaders"

[product.wasm]
source = "modules"
"#,
    );
    write_static_asset_roots(&both);
    let manifest = read_manifest(&both.join("faber.toml")).expect("manifest");
    build_browser_product_static_assets(&both, manifest.product.as_ref().unwrap())
        .expect("shader reservation owns wasm subtree without reserving an ancestor twice");

    let collision = test_temp_dir("g10-web2-wasm-static-collision");
    write_browser_product_manifest(
        &collision,
        r#"
public = "generated/wasm"

[product.wasm]
source = "modules"
"#,
    );
    fs::create_dir_all(collision.join("pages")).expect("pages");
    fs::create_dir_all(collision.join("styles")).expect("styles");
    fs::create_dir_all(collision.join("generated/wasm")).expect("public wasm path");
    fs::write(collision.join("generated/wasm/user.wasm"), b"static")
        .expect("static wasm-path asset");
    let manifest = read_manifest(&collision.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(&collision, manifest.product.as_ref().unwrap())
        .expect_err("static assets cannot occupy generated wasm subtree");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );

    let glue_collision = test_temp_dir("g10-web2-wasm-glue-static-collision");
    write_browser_product_manifest(
        &glue_collision,
        r#"
public = "generated/wasm"

[product.wasm]
source = "modules"
"#,
    );
    fs::create_dir_all(glue_collision.join("pages")).expect("pages");
    fs::create_dir_all(glue_collision.join("styles")).expect("styles");
    fs::create_dir_all(glue_collision.join("generated/wasm")).expect("wasm dir");
    fs::write(glue_collision.join("generated/wasm/compute.mjs"), b"static")
        .expect("static loader-path asset");
    let manifest = read_manifest(&glue_collision.join("faber.toml")).expect("manifest");
    let err =
        build_browser_product_static_assets(&glue_collision, manifest.product.as_ref().unwrap())
            .expect_err("static assets cannot overwrite generated loader");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_output_collision")
    );

    let stale_unconfigured = test_temp_dir("g10-web2-wasm-stale-unconfigured");
    write_browser_product_manifest(&stale_unconfigured, "");
    write_static_asset_roots(&stale_unconfigured);
    fs::create_dir_all(stale_unconfigured.join("dist/generated")).expect("generated dir");
    fs::write(stale_unconfigured.join("dist/generated/wasm"), b"stale").expect("stale wasm leaf");
    let manifest = read_manifest(&stale_unconfigured.join("faber.toml")).expect("manifest");
    let err = build_browser_product_static_assets(
        &stale_unconfigured,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("unconfigured wasm output is stale");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_stale_output")
    );

    let stale_sibling = test_temp_dir("g10-web2-wasm-stale-sibling");
    write_browser_product_manifest(
        &stale_sibling,
        r#"
[product.wasm]
source = "modules"
"#,
    );
    write_static_asset_roots(&stale_sibling);
    fs::create_dir_all(stale_sibling.join("dist/generated")).expect("generated dir");
    fs::write(stale_sibling.join("dist/generated/x"), b"stale").expect("stale sibling leaf");
    let manifest = read_manifest(&stale_sibling.join("faber.toml")).expect("manifest");
    let err =
        build_browser_product_static_assets(&stale_sibling, manifest.product.as_ref().unwrap())
            .expect_err("wasm reservation does not own sibling generated files");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_stale_output")
    );

    let stale_owned = test_temp_dir("g10-web2-wasm-stale-owned");
    write_browser_product_manifest(
        &stale_owned,
        r#"
[product.wasm]
source = "modules"
"#,
    );
    write_static_asset_roots(&stale_owned);
    fs::create_dir_all(stale_owned.join("dist/generated/wasm")).expect("generated wasm dir");
    fs::write(stale_owned.join("dist/generated/wasm/old.wasm"), b"stale")
        .expect("owned subtree file");
    let manifest = read_manifest(&stale_owned.join("faber.toml")).expect("manifest");
    build_browser_product_static_assets(&stale_owned, manifest.product.as_ref().unwrap())
        .expect("reserved wasm directory owns its subtree");
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn g10_web3_builds_controllers_json_and_browser_esm() {
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("tsc not found on PATH; skipping WEB3 browser ESM test");
        return;
    }
    let root = test_temp_dir("g10-web3-browser-esm");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "[data-faber=shell]" }
#[cfg(feature = "hir-ts")]
fn shell(d.Scope scope) → void {
  print d.require(scope, "button")
}
"#,
    );
    write_static_asset_roots(&app);
    fs::write(
        app.join("pages/index.html"),
        "<main data-faber=shell></main>\n",
    )
    .expect("page");

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let build = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect("browser product build");

    let controllers = fs::read_to_string(&build.controllers_json).expect("controllers.json");
    assert!(controllers.contains("\"selector\": \"[data-faber=shell]\""));
    assert!(controllers.contains("\"module\": \"./main.js\""));
    assert!(build.esm_entry.is_file());
    let esm = fs::read_to_string(&build.esm_entry).expect("esm entry");
    assert!(esm.contains("./main.js"));
    assert!(esm.contains("export function mountControllers"));
    assert!(esm.contains("failures.push"));
    assert!(esm.contains("disposeCleanup"));
    assert!(!esm.contains("loadCompute"));
    assert!(!build.out_dir.join("generated/wasm").exists());
    let ambient = fs::read_to_string(build.out_dir.join("faber-ts/faber-browser-ambient.d.ts"))
        .expect("ambient browser declarations");
    assert!(ambient.contains("export class FrameState"));
    assert!(ambient.contains("on_frame(handler: FrameHandler): Subscription"));
    assert_eq!(build.controllers.len(), 1);

    let second = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect("browser product rebuild");
    assert_eq!(
        fs::read_to_string(&second.controllers_json).unwrap(),
        controllers
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web3_rejects_duplicate_mount_and_invalid_selector() {
    let root = test_temp_dir("g10-web3-controller-rejects");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let dup = root.join("dup");
    write_tela_consumer_app(
        &dup,
        &lib,
        r##"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "#shell" }
fn one(d.Scope scope) → void {}

@ WebController { selector = "#shell" }
#[cfg(feature = "hir-ts")]
fn two(d.Scope scope) → void {}
"##,
    );
    write_static_asset_roots(&dup);
    let manifest = read_manifest(&dup.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &dup,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("duplicate mount fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_duplicate_mount")
    );

    let invalid = root.join("invalid");
    write_tela_consumer_app(
        &invalid,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "main shell" }
#[cfg(feature = "hir-ts")]
fn shell(d.Scope scope) → void {}
"#,
    );
    write_static_asset_roots(&invalid);
    let manifest = read_manifest(&invalid.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &invalid,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("invalid static selector fails closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_invalid_static_selector")
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web3_rejects_local_web_controller_shadowing() {
    // Package defines its own @annotatio WebController locally — no web:web import.
    // Controller discovery must reject the unqualified origin.
    let root = test_temp_dir("g10-web3-local-controller");
    fs::create_dir_all(root.join("src")).expect("src");
    write_static_asset_roots(&root);
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "local-controller"
version = "0.1.0"

[paths]
entry = "main.fab"

[reader]
locale = "la"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
"#,
    )
    .expect("manifest");
    fs::write(
        root.join("src/main.fab"),
        r##"
@ annotatio
genus WebController {
    varia textus selector
}

genus Scope {
    varia textus selector = ""
}

@ WebController { selector = "#shell" }
functio shell(Scope scope) → vacuum {}
"##,
    )
    .expect("entry");
    let manifest = read_manifest(&root.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &root,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("local WebController must fail closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_controller_unqualified_origin")
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web3_rejects_local_scope_shadowing() {
    // Package imports tela:web legitimately for WebController, but defines its
    // own Scope genus locally instead of importing tela:dom Scope.
    let root = test_temp_dir("g10-web3-local-scope");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app_with_only_web_import(&app, &lib);
    write_static_asset_roots(&app);
    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("local Scope must fail closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_invalid_controller_signature")
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web3_rejects_missing_controllers() {
    // Package imports tela:web legitimately but declares no `@ WebController`
    // function at all — controller discovery must fail closed with
    // `product_controller_missing` rather than emitting an empty browser
    // product.
    let root = test_temp_dir("g10-web3-missing-controllers");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

#[cfg(feature = "hir-ts")]
fn helper(d.Scope scope) → void {
  print d.require(scope, "button")
}
"#,
    );
    write_static_asset_roots(&app);
    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("browser product without WebController functions must fail closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_controller_missing")
    );
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn g10_web3_builds_tela_origin_controllers_json_and_browser_esm() {
    // web-mig U2: a consumer that imports `tela:web` / `tela:dom` (instead of
    // `web:web` / `web:dom`) must be accepted as a controller origin and
    // build a browser product that produces `controllers.json`.
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("tsc not found on PATH; skipping tela-origin browser ESM test");
        return;
    }
    let root = test_temp_dir("g10-web3-tela-origin-esm");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "[data-faber=shell]" }
#[cfg(feature = "hir-ts")]
fn shell(d.Scope scope) → void {}
"#,
    );
    write_static_asset_roots(&app);
    fs::write(
        app.join("pages/index.html"),
        "<main data-faber=shell></main>\n",
    )
    .expect("page");

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let build = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect("tela-origin browser product build");

    let controllers = fs::read_to_string(&build.controllers_json).expect("controllers.json");
    assert!(controllers.contains("\"selector\": \"[data-faber=shell]\""));
    assert!(controllers.contains("\"module\": \"./main.js\""));
    assert!(build.esm_entry.is_file());
    let tela_web_js = build.out_dir.join("faber-esm/tela-web.js");
    assert!(
        tela_web_js.is_file(),
        "Tela web module missing: {}",
        tela_web_js.display()
    );
    assert!(
        fs::read_to_string(tela_web_js)
            .expect("tela web module")
            .contains("webNoop")
    );
    assert_eq!(build.controllers.len(), 1);
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web3_rejects_local_web_controller_shadowing_with_tela_import() {
    // web-mig U2: a tela-importing package that defines its own local
    // `@ annotation WebController` (instead of importing the `tela:web`
    // contract) must still fail closed — the tela-origin acceptance must not
    // weaken the no-local-shadowing rejection.
    let root = test_temp_dir("g10-web3-tela-local-controller");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r##"
import from "tela:dom" d

@ annotation { target = fn }
class WebController {
    mut string selector
}

@ WebController { selector = "#shell" }
#[cfg(feature = "hir-ts")]
fn shell(d.Scope scope) → void {}
"##,
    );
    write_static_asset_roots(&app);
    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("local WebController must fail closed in a tela-importing package");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_controller_unqualified_origin")
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn g10_web3_rejects_missing_controllers_with_tela_import() {
    // web-mig U2: a package imports tela:web + tela:dom legitimately but
    // declares no `@ WebController` function at all — controller discovery
    // must still fail closed with `product_controller_missing`.
    let root = test_temp_dir("g10-web3-tela-missing-controllers");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

#[cfg(feature = "hir-ts")]
fn helper(d.Scope scope) → void {}
"#,
    );
    write_static_asset_roots(&app);
    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("browser product without WebController functions must fail closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_controller_missing")
    );
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn g10_web3_rewrites_unresolved_def_controller_typescript() {
    // Imported nominal types (e.g. `dom.FrameState`, `dom.SubmitOptions`) have
    // no DefId in the consuming unit's name table, so Radix's TS printer emits
    // the `unresolved_def` sentinel in type positions and `new unresolved_def()`
    // for struct construction. `adapt_controller_typescript` must rewrite those
    // to `any` / `{}` so the emitted controller module passes `tsc`.
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("tsc not found on PATH; skipping WEB3 unresolved_def test");
        return;
    }
    let root = test_temp_dir("g10-web3-unresolved-def");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r##"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "#frame-demo" }
fn frame_controller(d.Scope scope) → void {
  let d.Element status ← d.require(scope, ".frame-status")
  print d.on_frame((d.FrameState frame) → void ∴ d.text_set(status, "frame-seen"))
}

@ WebController { selector = "#submit-demo" }
#[cfg(feature = "hir-ts")]
fn submit_controller(d.Scope scope) → void {
  let d.Element form ← d.require(scope, ".submit-form")
  print d.on_submit(form, d.SubmitOptions { prevent_default = true }, (d.Element el) → void ∴ d.text_set(el, "submitted"))
}
"##,
    );
    write_static_asset_roots(&app);

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let build = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect("browser product build with unresolved_def rewrites (tsc must pass)");

    let main_ts = fs::read_to_string(build.out_dir.join("faber-ts/main.ts"))
        .expect("emitted controller module");
    assert!(
        !main_ts.contains("unresolved_def"),
        "adapted controller TypeScript must not contain unresolved_def:\n{main_ts}"
    );
    assert!(
        main_ts.contains("export function frame_controller("),
        "controller export rewrite must survive adaptation:\n{main_ts}"
    );
    assert_eq!(build.controllers.len(), 2);
}

// ---------------------------------------------------------------------------
// FBR-P2-005: atomic browser product publication (Stage 3)
// ---------------------------------------------------------------------------

#[cfg(feature = "hir-ts")]
fn assert_no_product_staging_temps(app: &Path, out_name: &str) {
    let prefix_tmp = format!(".{out_name}.faber.tmp-");
    let prefix_old = format!(".{out_name}.faber.old-");
    for entry in fs::read_dir(app).expect("read app dir").flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        assert!(
            !(name.starts_with(&prefix_tmp) || name.starts_with(&prefix_old)),
            "leftover product staging directory `{name}`"
        );
    }
}

#[cfg(feature = "hir-ts")]
fn sample_web_app() -> (TestDir, PathBuf) {
    let root = test_temp_dir("g10-web3-transaction");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "[data-faber=shell]" }
fn shell(d.Scope scope) → void {
  print d.require(scope, "button")
}
"#,
    );
    write_static_asset_roots(&app);
    fs::write(
        app.join("pages/index.html"),
        "<main data-faber=shell></main>\n",
    )
    .expect("page");
    (root, app)
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn g10_web3_failed_rebuild_keeps_previous_product_usable() {
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("tsc not found on PATH; skipping WEB3 failure-injection test");
        return;
    }
    let (_root, app) = sample_web_app();
    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let product = manifest.product.as_ref().expect("product");
    let build = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        product,
    )
    .expect("first product build");
    let first_controllers = fs::read_to_string(&build.controllers_json).expect("controllers");
    assert!(build.esm_entry.is_file());

    // Inject a failure after each major build stage; the previous product must
    // remain complete and usable, and no partial new product may appear.
    for stage in 1..=6 {
        inject_product_failure_at(stage);
        let err = build_browser_product(
            &Config::default().with_target(Target::HirTypeScript),
            &app,
            product,
        )
        .expect_err("injected failure must abort the product build");
        assert!(
            diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(&err, "issue", "product_injected_failure"),
            "stage {stage}: unexpected error: {err:?}"
        );
        let controllers_after = fs::read_to_string(&build.controllers_json).expect("controllers");
        assert_eq!(
            controllers_after, first_controllers,
            "previous product changed at stage {stage}"
        );
        assert!(
            build.esm_entry.is_file(),
            "previous esm entry lost at stage {stage}"
        );
        let product_json =
            fs::read_to_string(build.out_dir.join("product.json")).expect("product.json");
        assert!(
            product_json.contains("\"version\": 1"),
            "previous product manifest lost at stage {stage}"
        );
        assert_no_product_staging_temps(&app, "dist");
    }
    inject_product_failure_at(0);

    // A clean rebuild after the injected failures still succeeds and swaps.
    let rebuilt = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        product,
    )
    .expect("rebuild after reset");
    assert_eq!(
        fs::read_to_string(&rebuilt.controllers_json).expect("controllers"),
        first_controllers
    );
    assert_no_product_staging_temps(&app, "dist");
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn g10_web3_wasm_glue_publication_and_rollback() {
    let (_root, app) = sample_web_app();
    fs::create_dir_all(app.join("modules")).unwrap();
    fs::write(app.join("modules/a.wasm"), b"first").unwrap();
    fs::write(app.join("modules/b.wasm"), b"second").unwrap();
    #[cfg(unix)]
    let non_utf8 = {
        use std::os::unix::ffi::OsStringExt;
        let name = std::ffi::OsString::from_vec(b"bad\xff.wasm".to_vec());
        fs::write(app.join("modules").join(&name), b"non-utf8").unwrap();
        name
    };
    let mut manifest = read_manifest(&app.join("faber.toml")).unwrap();
    let product = manifest.product.as_mut().unwrap();
    product.wasm = Some(crate::package::manifest::ManifestProductWasm {
        source: "modules".into(),
    });
    let config = Config::default().with_target(Target::HirTypeScript);
    let build = build_browser_product(&config, &app, product).expect("wasm product");
    let glue = build.out_dir.join("generated/wasm");
    let entry = fs::read_to_string(&build.esm_entry).unwrap();
    #[cfg(unix)]
    assert_eq!(fs::read(glue.join(non_utf8)).unwrap(), b"non-utf8");
    assert!(entry.contains("../generated/wasm/compute.mjs"));
    let loader = fs::read_to_string(glue.join("compute.mjs")).unwrap();
    assert!(loader.contains(r#"["a.wasm","b.wasm"]"#));
    assert!(loader.contains("if (!modules.has(name)) throw"));
    let worklet = fs::read_to_string(glue.join("worklet.mjs")).unwrap();
    assert!(worklet.contains("instantiateFaber(options.processorOptions.module"));
    assert!(worklet.contains("type: 'ready'"));
    assert!(worklet.contains("type: 'error'"));
    assert!(loader.contains("processorOptions: { module }"));
    assert!(
        fs::read_to_string(glue.join("browser.mjs"))
            .unwrap()
            .contains("export function instantiateFaber")
    );
    let identity = fs::read_to_string(build.out_dir.join("product.json")).unwrap();
    assert!(identity.contains("generated/wasm/compute.mjs"));
    assert!(identity.contains("wasm-glue"));
    fs::write(app.join("modules/a.wasm"), b"changed").unwrap();
    inject_product_failure_at(5);
    let result = build_browser_product(&config, &app, product);
    inject_product_failure_at(0);
    let error = result.expect_err("injected failure after wasm assets");
    assert!(
        diagnostic_has_id(&error, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&error, "issue", "product_injected_failure")
    );
    assert_eq!(fs::read(glue.join("a.wasm")).unwrap(), b"first");
    assert_eq!(
        fs::read_to_string(glue.join("worklet.mjs")).unwrap(),
        worklet
    );
    assert_eq!(
        fs::read_to_string(build.out_dir.join("product.json")).unwrap(),
        identity
    );
    assert_no_product_staging_temps(&app, "dist");
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn g10_web3_first_build_failure_leaves_no_partial_product() {
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("tsc not found on PATH; skipping WEB3 failure-injection test");
        return;
    }
    let (_root, app) = sample_web_app();
    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let product = manifest.product.as_ref().expect("product");

    for stage in 1..=6 {
        inject_product_failure_at(stage);
        let err = build_browser_product(
            &Config::default().with_target(Target::HirTypeScript),
            &app,
            product,
        )
        .expect_err("injected failure must abort the product build");
        assert!(
            diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(&err, "issue", "product_injected_failure")
        );
        // No final output directory may appear for a failed first build.
        assert!(
            !app.join("dist").exists(),
            "partial product directory leaked at stage {stage}"
        );
        assert_no_product_staging_temps(&app, "dist");
    }
    inject_product_failure_at(0);
}

#[test]
fn g10_web1_imported_web_controller_survives_package_graph_extract() {
    let root = test_temp_dir("g10-web-imported-controller");
    let lib = root.join("tela-lib");
    write_synthetic_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r#"
import from "tela:web" web
import from "tela:dom" d

@ WebController { selector = "[data-faber=shell]" }
fn shell(d.Scope scope) → void {
  print d.require(scope, "button")
}

main {
  shell(d.scope("[data-faber=shell]"))
}
"#,
    );

    let package =
        analyze_with_faber_seams(&Config::default(), &app).expect("analyze web app package graph");
    let entry = package.entry_node().expect("entry unit");
    let application = entry
        .analysis
        .annotation_contracts
        .applications()
        .next()
        .expect("imported WebController contract application");
    assert_eq!(
        entry.analysis.interner.resolve(application.family),
        "WebController"
    );
    let contract = entry
        .analysis
        .annotation_contracts
        .registry
        .get(application.contract_id)
        .expect("imported WebController contract");
    assert_eq!(
        entry.analysis.interner.resolve(contract.name),
        "WebController"
    );
    assert_eq!(contract.fields.len(), 1);
    assert_eq!(
        entry.analysis.interner.resolve(contract.fields[0].name),
        "selector"
    );
}

#[cfg(feature = "hir-ts")]
fn write_interactive_tela_lib(lib: &Path) {
    fs::create_dir_all(lib.join("src")).expect("lib src");
    fs::create_dir_all(lib.join("bindings")).expect("lib bindings");
    fs::create_dir_all(lib.join("runtime")).expect("lib runtime");
    fs::write(
        lib.join("faber.toml"),
        r#"[package]
name = "tela"
version = "0.1.0"

[library]
provider = "tela"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["ts"]

[target.ts]
bindings = "bindings/ts.toml"

[reader]
locale = "en"
"#,
    )
    .expect("tela manifest");
    fs::write(
        lib.join("src/web.fab"),
        r#"+++
locale = "en"
+++

@ public
@ annotation { target = fn }
class WebController {
    mut string selector
}
"#,
    )
    .expect("web.fab");
    fs::write(
        lib.join("runtime/web.ts"),
        "export function webNoop(): void {}\n",
    )
    .expect("web shim");
    fs::write(
        lib.join("src/dom.fab"),
        r#"+++
locale = "en"
+++

@ public
class Scope {
    mut string selector = ""
}

@ public
class Element {
    mut string selector = ""
}

@ public
class DomEvent {
    mut string kind = ""
}

@ public
class Subscription {
    mut int id = 0
}

@ public
type EventHandler = (DomEvent) capture → void

@ public
fn require(Scope scope, string selector) → Element {
    return Element { selector = selector }
}

@ public
fn text_set(Element element, string value) → void {
    print element
    print value
}

@ public
fn on(Element element, string event_name, EventHandler handler) → Subscription {
    print element
    print event_name
    print handler
    return Subscription { id = 0 }
}
"#,
    )
    .expect("dom.fab");
    fs::write(
        lib.join("bindings/ts.toml"),
        r#"[shim]
path = "runtime/dom.ts"

[shims.web]
path = "runtime/web.ts"

[functions."tela:web.noop"]
symbol = "webNoop"

[functions."tela:dom.require"]
symbol = "webDomRequire"

[functions."tela:dom.text_set"]
symbol = "webDomTextSet"

[functions."tela:dom.on"]
symbol = "webDomOn"
"#,
    )
    .expect("ts.toml");
    fs::write(
        lib.join("runtime/dom.ts"),
        r#"export type WebDomScope = { readonly root: ParentNode; readonly selector: string };
export type WebDomElement = Element;
export type WebDomEvent = { readonly kind: string };
export type WebDomSubscription = { dispose(): void };
export type WebDomEventHandler = (event: WebDomEvent) => void;

export function webDomRequire(scope: WebDomScope, selector: string): WebDomElement {
    const found = scope.root.querySelector(selector);
    if (found === null) {
        throw new Error(`missing element: ${selector}`);
    }
    return found;
}

export function webDomTextSet(element: WebDomElement, value: string): void {
    element.textContent = value;
}

export function webDomOn(
    element: WebDomElement,
    eventName: string,
    handler: WebDomEventHandler,
): WebDomSubscription {
    const listener = () => handler({ kind: eventName });
    element.addEventListener(eventName, listener);
    return {
        dispose() {
            element.removeEventListener(eventName, listener);
        },
    };
}
"#,
    )
    .expect("dom shim");
}

#[cfg(feature = "hir-ts")]
#[test]
fn browser_app_refuses_node_only_leaf_by_name() {
    let root = test_temp_dir("browser-app-refuses-node-leaf");
    let lib = root.join("tela-lib");
    write_interactive_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r##"
import from "tela:web" web
import from "tela:dom" dom

@ WebController { selector = "#reader" }
fn reader(dom.Scope scope) → void {
    let string ? ← call 'solum:lege' ("/etc/hosts") ↦ string
}
"##,
    );
    write_static_asset_roots(&app);

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("browser product must refuse Node-only fs leaf by name");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "leaf_unsupported_on_target_not_yet")
            && diagnostic_has_arg(&err, "leaf", "fs")
            && diagnostic_has_arg(&err, "host", "browser"),
        "unexpected diagnostic: {err:?}"
    );
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn browser_app_counter_controller_ships_browser_runtime_and_runs() {
    if Command::new("tsc").arg("--version").output().is_err()
        || Command::new("node").arg("--version").output().is_err()
    {
        eprintln!("tsc or node not found on PATH; skipping browser counter controller test");
        return;
    }
    let root = test_temp_dir("browser-app-counter-controller");
    let lib = root.join("tela-lib");
    write_interactive_tela_lib(&lib);
    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r##"
import from "tela:dom"
import from "tela:web"

class Counter {
    mut int count
}

@ WebController { selector = "#counter-app" }
fn counter_controller(dom.Scope scope) → list<dom.Subscription> {
    let dom.Element button ← dom.require(scope, "button")
    let dom.Element label ← dom.require(scope, ".count")
    let Counter state ← Counter { count ← 0 }
    dom.text_set(label, "0")
    let dom.Subscription clicks ← dom.on(button, "click", fn (dom.DomEvent ?) capture → void {
        state.count ← state.count + 1
        dom.text_set(label, "§"(state.count))
    })
    return [clicks]
}
"##,
    );
    write_static_asset_roots(&app);
    fs::write(
        app.join("pages/index.html"),
        "<div id=\"counter-app\"><button>+</button><span class=\"count\"></span></div>\n",
    )
    .expect("page");

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let build = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect("counter browser-app build must succeed");

    let main_js =
        fs::read_to_string(build.out_dir.join("faber-esm/main.js")).expect("read main.js");
    assert!(
        main_js.contains("./faber-runtime/index.js"),
        "main.js must import shipped relative runtime:\n{main_js}"
    );
    assert!(
        !main_js.contains("\"@faber/runtime\""),
        "main.js must not leave bare @faber/runtime specifier:\n{main_js}"
    );

    let runtime_dir = build.out_dir.join("faber-esm/faber-runtime");
    assert!(runtime_dir.join("index.js").is_file());
    assert!(
        !fs::symlink_metadata(&runtime_dir)
            .expect("runtime dir metadata")
            .file_type()
            .is_symlink(),
        "shipped browser runtime must be plain files, not a symlink"
    );
    for forbidden in [
        "node.js",
        "leaf/index.js",
        "leaf/fs.js",
        "leaf/process.js",
        "leaf/process_worker.js",
        "leaf/tcp.js",
        "leaf/tcp_worker.js",
        "leaf/http.js",
        "leaf/websocket.js",
        "leaf/websocket_worker.js",
    ] {
        assert!(
            !runtime_dir.join(forbidden).exists(),
            "Node-only runtime module `{forbidden}` must not ship in browser-app"
        );
    }

    // Copy ONLY `faber-esm/` into an isolated directory with no `node_modules`
    // and execute `faber-browser.js` with `globalThis.process` removed to prove
    // it loads and runs with zero Node dependencies.
    let isolated = test_temp_dir("browser-app-counter-isolated");
    fn copy_dir_recursive(src: &Path, dst: &Path) {
        fs::create_dir_all(dst).expect("mkdir");
        for entry in fs::read_dir(src).expect("read_dir") {
            let entry = entry.expect("dir entry");
            let from = entry.path();
            let to = dst.join(entry.file_name());
            if entry.file_type().expect("type").is_dir() {
                copy_dir_recursive(&from, &to);
            } else {
                fs::copy(&from, &to).expect("copy");
            }
        }
    }
    let isolated_esm = isolated.join("faber-esm");
    copy_dir_recursive(&build.out_dir.join("faber-esm"), &isolated_esm);
    fs::write(isolated.join("package.json"), "{\"type\":\"module\"}\n").expect("esm marker");

    let runner = isolated.join("verify.mjs");
    fs::write(
        &runner,
        r##"const originalProcess = globalThis.process;
const stdoutWrite = originalProcess.stdout.write.bind(originalProcess.stdout);
const consoleErrors = [];
const originalConsoleError = globalThis.console.error;
globalThis.console.error = (...args) => {
    consoleErrors.push(args.map(String).join(" "));
};
// Hide Node's process global before importing the browser bundle.
Object.defineProperty(globalThis, "process", { value: undefined, configurable: true, writable: true });

const makeElement = () => {
    const listeners = new Map();
    return {
        textContent: "",
        addEventListener(name, fn) {
            const list = listeners.get(name) ?? [];
            list.push(fn);
            listeners.set(name, list);
        },
        removeEventListener(name, fn) {
            const list = listeners.get(name) ?? [];
            listeners.set(name, list.filter((item) => item !== fn));
        },
        dispatch(name) {
            for (const fn of [...(listeners.get(name) ?? [])]) {
                fn({});
            }
        },
    };
};

const button = makeElement();
const label = makeElement();
const container = {
    querySelector(sel) {
        if (sel === "button") return button;
        if (sel === ".count") return label;
        return null;
    },
};
const doc = {
    querySelector(sel) {
        return sel === "#counter-app" ? container : null;
    },
};

const { mountControllers } = await import("./faber-esm/faber-browser.js");
const runtime = mountControllers(doc);
if (runtime.failures.length !== 0) {
    throw new Error("mount failures: " + JSON.stringify(runtime.failures));
}
const observed = [label.textContent];
button.dispatch("click");
observed.push(label.textContent);
button.dispatch("click");
observed.push(label.textContent);
runtime.dispose();
button.dispatch("click");
observed.push(label.textContent);
globalThis.console.error = originalConsoleError;
if (consoleErrors.length !== 0) {
    throw new Error("unexpected console.error during browser load/mount: " + JSON.stringify(consoleErrors));
}
stdoutWrite(observed.join(",") + "\n");
"##,
    )
    .expect("write runner");

    let output = Command::new("node")
        .arg(&runner)
        .current_dir(&isolated)
        .output()
        .expect("run isolated browser ESM verification");
    assert!(
        output.status.success(),
        "isolated browser ESM execution failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "0,1,2,2");
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns tsc; run with scripta/toolchain-tests"]
fn browser_app_fails_when_emitted_module_imports_unshipped_module() {
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("tsc not found on PATH; skipping unshipped import check test");
        return;
    }
    let root = test_temp_dir("browser-app-unshipped-import");
    let lib = root.join("tela-lib");
    write_interactive_tela_lib(&lib);
    // Inject a type-checked import into the binding shim that points to a
    // module declared ambiently rather than shipped in `faber-esm`.
    let dom_shim_path = lib.join("runtime/dom.ts");
    let mut dom_shim = fs::read_to_string(&dom_shim_path).expect("read dom shim");
    dom_shim = format!(
        "// @ts-ignore: simulate a runtime import missing from the published bundle\nimport {{ ghost }} from \"./unshipped-helper.js\";\nvoid ghost;\n{dom_shim}"
    );
    fs::write(&dom_shim_path, dom_shim).expect("write dom shim");

    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r##"
import from "tela:dom"
import from "tela:web"

@ WebController { selector = "#app" }
fn app(dom.Scope scope) → void {
    let dom.Element el ← dom.require(scope, "button")
    dom.text_set(el, "hi")
}
"##,
    );
    write_static_asset_roots(&app);

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let err = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect_err("emitted module importing an unshipped file must fail the browser-app build");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "product_missing_browser_import")
            && diagnostic_has_arg(&err, "specifier", "./unshipped-helper.js"),
        "unexpected diagnostic: {err:?}"
    );
}

#[cfg(feature = "hir-ts")]
#[test]
#[ignore = "toolchain test: spawns node, tsc; run with scripta/toolchain-tests"]
fn browser_app_controller_with_library_modules_loads_without_console_error() {
    if Command::new("tsc").arg("--version").output().is_err()
        || Command::new("node").arg("--version").output().is_err()
    {
        eprintln!("tsc or node not found on PATH; skipping browser library module test");
        return;
    }
    let root = test_temp_dir("browser-app-library-modules");
    let lib = root.join("tela-lib");
    write_interactive_tela_lib(&lib);
    // Add non-binding library modules mirroring tela's validate/tela/browser
    // graph, and remove the synthetic web shim route so tela:web is emitted as
    // an ordinary library module too.
    fs::write(
        lib.join("bindings/ts.toml"),
        r#"[shim]
path = "runtime/dom.ts"

[functions."tela:dom.require"]
symbol = "webDomRequire"

[functions."tela:dom.text_set"]
symbol = "webDomTextSet"

[functions."tela:dom.on"]
symbol = "webDomOn"
"#,
    )
    .expect("rewrite ts.toml without web binding");
    fs::write(
        lib.join("src/validate.fab"),
        r#"+++
locale = "en"
+++

@ public
fn non_empty(string value) → bool {
    return value ≢ ""
}
"#,
    )
    .expect("write validate.fab");
    fs::write(
        lib.join("src/tela.fab"),
        r#"+++
locale = "en"
+++

import from "tela:validate" validate

@ public
class View {
    mut string content = ""
}

@ public
fn text_view(string value) → View {
    if ¬validate.non_empty(value) {
        return View { content ← "(empty)" }
    }
    return View { content ← value }
}
"#,
    )
    .expect("write tela.fab");
    fs::write(
        lib.join("src/browser.fab"),
        r#"+++
locale = "en"
+++

import from "tela:dom" dom
import from "tela:tela" tela

@ public
fn show(dom.Element region, tela.View view) → void {
    dom.text_set(region, view.content)
}
"#,
    )
    .expect("write browser.fab");

    let app = root.join("app");
    write_tela_consumer_app(
        &app,
        &lib,
        r##"
import from "tela:dom"
import from "tela:web"
import from "tela:tela"
import from "tela:browser"

class Counter {
    mut int count
}

@ WebController { selector = "#counter-app" }
fn counter_controller(dom.Scope scope) → list<dom.Subscription> {
    let dom.Element button ← dom.require(scope, "button")
    let dom.Element label ← dom.require(scope, ".count")
    let Counter state ← Counter { count ← 0 }
    browser.show(label, tela.text_view("0"))
    let dom.Subscription clicks ← dom.on(button, "click", fn (dom.DomEvent ?) capture → void {
        state.count ← state.count + 1
        browser.show(label, tela.text_view("§"(state.count)))
    })
    return [clicks]
}
"##,
    );
    write_static_asset_roots(&app);
    fs::write(
        app.join("pages/index.html"),
        "<div id=\"counter-app\"><button>+</button><span class=\"count\"></span></div>\n",
    )
    .expect("page");

    let manifest = read_manifest(&app.join("faber.toml")).expect("manifest");
    let build = build_browser_product(
        &Config::default().with_target(Target::HirTypeScript),
        &app,
        manifest.product.as_ref().unwrap(),
    )
    .expect("browser-app build with non-binding library modules must succeed");

    for module in [
        "main.js",
        "tela-validate.js",
        "tela-tela.js",
        "tela-browser.js",
        "tela-web.js",
    ] {
        let js = fs::read_to_string(build.out_dir.join("faber-esm").join(module))
            .unwrap_or_else(|err| panic!("read emitted {module}: {err}"));
        assert!(
            !js.contains("no entry function"),
            "{module} must not emit no-entry script trailer:\n{js}"
        );
        assert!(
            !js.contains("process.exitCode"),
            "{module} must not reference process.exitCode:\n{js}"
        );
    }

    let isolated = test_temp_dir("browser-app-library-modules-isolated");
    fn copy_dir_recursive(src: &Path, dst: &Path) {
        fs::create_dir_all(dst).expect("mkdir");
        for entry in fs::read_dir(src).expect("read_dir") {
            let entry = entry.expect("dir entry");
            let from = entry.path();
            let to = dst.join(entry.file_name());
            if entry.file_type().expect("type").is_dir() {
                copy_dir_recursive(&from, &to);
            } else {
                fs::copy(&from, &to).expect("copy");
            }
        }
    }
    copy_dir_recursive(
        &build.out_dir.join("faber-esm"),
        &isolated.join("faber-esm"),
    );
    fs::write(isolated.join("package.json"), "{\"type\":\"module\"}\n").expect("esm marker");

    let runner = isolated.join("verify.mjs");
    fs::write(
        &runner,
        r##"const originalProcess = globalThis.process;
const stdoutWrite = originalProcess.stdout.write.bind(originalProcess.stdout);
const consoleErrors = [];
const originalConsoleError = globalThis.console.error;
globalThis.console.error = (...args) => {
    consoleErrors.push(args.map(String).join(" "));
};
Object.defineProperty(globalThis, "process", { value: undefined, configurable: true, writable: true });

const makeElement = () => {
    const listeners = new Map();
    return {
        textContent: "",
        addEventListener(name, fn) {
            const list = listeners.get(name) ?? [];
            list.push(fn);
            listeners.set(name, list);
        },
        removeEventListener(name, fn) {
            const list = listeners.get(name) ?? [];
            listeners.set(name, list.filter((item) => item !== fn));
        },
        dispatch(name) {
            for (const fn of [...(listeners.get(name) ?? [])]) {
                fn({});
            }
        },
    };
};

const button = makeElement();
const label = makeElement();
const container = {
    querySelector(sel) {
        if (sel === "button") return button;
        if (sel === ".count") return label;
        return null;
    },
};
const doc = {
    querySelector(sel) {
        return sel === "#counter-app" ? container : null;
    },
};

const { mountControllers } = await import("./faber-esm/faber-browser.js");
const runtime = mountControllers(doc);
if (runtime.failures.length !== 0) {
    throw new Error("mount failures: " + JSON.stringify(runtime.failures));
}
const observed = [label.textContent];
button.dispatch("click");
observed.push(label.textContent);
runtime.dispose();
globalThis.console.error = originalConsoleError;
if (consoleErrors.length !== 0) {
    throw new Error("unexpected console.error during browser load/mount: " + JSON.stringify(consoleErrors));
}
stdoutWrite(observed.join(",") + "\n");
"##,
    )
    .expect("write runner");

    let output = Command::new("node")
        .arg(&runner)
        .current_dir(&isolated)
        .output()
        .expect("run isolated browser library verification");
    assert!(
        output.status.success(),
        "isolated browser ESM execution failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "0,1");
}
