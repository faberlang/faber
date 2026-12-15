use crate::input_shape::{
    check_locale_without_package_error, diagnostics_locale_without_package_error,
    locale_supports_input, locale_without_package_error, verify_input_is_package_shaped,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempPlainFile {
    path: PathBuf,
}

impl TempPlainFile {
    fn new() -> Self {
        let mut path = std::env::temp_dir();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        path.push(format!("faber-input-shape-{nonce}"));
        let _ = std::fs::write(&path, "temp");
        Self { path }
    }

    fn input(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempPlainFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[test]
fn verify_input_is_package_shaped_accepts_faber_manifest_and_dirs() {
    assert!(verify_input_is_package_shaped(
        &[env!("CARGO_MANIFEST_DIR").to_owned()],
        false
    ));
    assert!(verify_input_is_package_shaped(
        &["faber.toml".to_owned()],
        false
    ));
    assert!(verify_input_is_package_shaped(
        &["pkg/faber.toml".to_owned()],
        false
    ));
}

#[test]
fn verify_input_is_package_shaped_rejects_stdin_and_single_source_files() {
    assert!(!verify_input_is_package_shaped(&["-".to_owned()], false));
    assert!(!verify_input_is_package_shaped(&["-".to_owned()], true));
    assert!(!verify_input_is_package_shaped(
        &["main.fab".to_owned()],
        false
    ));
    assert!(!verify_input_is_package_shaped(
        &["main.txt".to_owned()],
        false
    ));
    let file = TempPlainFile::new();
    assert!(!verify_input_is_package_shaped(&[file.input()], false));
    assert!(!verify_input_is_package_shaped(&[file.input()], true));
}

#[test]
fn verify_input_is_package_shaped_accepts_missing_extensionless_package_paths() {
    assert!(verify_input_is_package_shaped(
        &["missing-package".to_owned()],
        false
    ));
}

#[test]
fn reader_locale_accepts_cargo_manifest_dir() {
    assert!(locale_supports_input(
        &[env!("CARGO_MANIFEST_DIR").to_owned()],
        false
    ));
}

#[test]
fn reader_locale_accepts_faber_toml() {
    assert!(locale_supports_input(&["faber.toml".to_owned()], false));
}

#[test]
fn reader_locale_accepts_nested_faber_toml() {
    assert!(locale_supports_input(&["pkg/faber.toml".to_owned()], false));
}

#[test]
fn reader_locale_accepts_missing_package() {
    assert!(locale_supports_input(
        &["missing-package".to_owned()],
        false
    ));
}

#[test]
fn reader_locale_accepts_fab_entry() {
    assert!(locale_supports_input(&["main.fab".to_owned()], false));
}

#[test]
fn diagnostics_locale_gate_accepts_stdin_and_fab_entry() {
    assert_eq!(
        diagnostics_locale_without_package_error(Some("th-TH"), &["-".to_owned()], false),
        None
    );
    assert_eq!(
        diagnostics_locale_without_package_error(Some("th-TH"), &["main.fab".to_owned()], false),
        None
    );
}

#[test]
fn diagnostics_locale_gate_rejects_unsupported_input_shape() {
    assert_eq!(
        diagnostics_locale_without_package_error(Some("th-TH"), &["main.txt".to_owned()], false),
        Some(
            "--diagnostics-locale th-TH requires a package path or .fab entry file (or stdin)"
                .to_owned()
        )
    );
}

#[test]
fn reader_locale_rejects_stdin() {
    assert!(!locale_supports_input(&["-".to_owned()], false));
}

#[test]
fn reader_locale_rejects_txt() {
    assert!(!locale_supports_input(&["main.txt".to_owned()], false));
}

#[test]
fn reader_locale_rejects_plain_file() {
    let file = TempPlainFile::new();
    assert!(!locale_supports_input(&[file.input()], false));
}

#[test]
fn reader_locale_rejects_multiple_inputs() {
    assert!(!locale_supports_input(
        &["main.fab".to_owned(), "other.fab".to_owned()],
        false
    ));
}

const READER_LOCALE_ERROR: &str = "--locale la requires a package path or .fab entry file";

#[test]
fn reader_locale_with_package_accepts_fab_entry() {
    assert_eq!(
        locale_without_package_error(Some("la"), &["main.fab".to_owned()], false),
        None
    );
}

#[test]
fn reader_locale_with_package_accepts_faber_toml() {
    assert_eq!(
        locale_without_package_error(Some("la"), &["faber.toml".to_owned()], false),
        None
    );
}

#[test]
fn reader_locale_with_package_accepts_nested_toml() {
    assert_eq!(
        locale_without_package_error(Some("la"), &["pkg/faber.toml".to_owned()], false),
        None
    );
}

#[test]
fn reader_locale_with_package_accepts_missing_package() {
    assert_eq!(
        locale_without_package_error(Some("la"), &["missing-package".to_owned()], false),
        None
    );
}

#[test]
fn reader_locale_without_package_rejects_txt() {
    assert_eq!(
        locale_without_package_error(Some("la"), &["main.txt".to_owned()], false),
        Some(READER_LOCALE_ERROR.to_owned())
    );
}

#[test]
fn reader_locale_without_package_rejects_plain_file() {
    let file = TempPlainFile::new();
    assert_eq!(
        locale_without_package_error(Some("la"), &[file.input()], false),
        Some(READER_LOCALE_ERROR.to_owned())
    );
}

#[test]
fn check_reader_locale_accepts_stdin() {
    assert_eq!(
        check_locale_without_package_error(Some("la"), &["-".to_owned()], false),
        None
    );
    assert_eq!(
        check_locale_without_package_error(Some("la"), &["-".to_owned()], true),
        None
    );
}

#[test]
fn check_reader_locale_still_rejects_non_entry_files() {
    assert_eq!(
        check_locale_without_package_error(Some("la"), &["main.txt".to_owned()], false),
        Some(READER_LOCALE_ERROR.to_owned())
    );
}

#[test]
fn reader_locale_without_package_rejects_stdin() {
    assert_eq!(
        locale_without_package_error(Some("la"), &["-".to_owned()], true),
        Some(READER_LOCALE_ERROR.to_owned())
    );
}

#[test]
fn reader_locale_without_package_rejects_multiple_inputs() {
    assert_eq!(
        locale_without_package_error(
            Some("la"),
            &["main.fab".to_owned(), "other.fab".to_owned()],
            false
        ),
        Some(READER_LOCALE_ERROR.to_owned())
    );
}

#[test]
fn reader_locale_none_returns_none() {
    assert_eq!(
        locale_without_package_error(None, &["main.fab".to_owned()], false),
        None
    );
}
