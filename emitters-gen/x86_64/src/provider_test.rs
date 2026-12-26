use super::{PLUGIN, is_available};
use faber_emitter_api::{
    EmitterError, EmitterOptions, EmitterRequest, InProcessEmitter, OptMode, OutputFormat,
};

#[test]
fn target_name_and_availability_match_cfg() {
    assert_eq!(PLUGIN.target(), "x86_64");
    assert_eq!(is_available(), cfg!(faber_generated_x86_64));
    assert_eq!(PLUGIN.supports_sealed_ir(), cfg!(faber_generated_x86_64));
}

#[cfg(not(faber_generated_x86_64))]
#[test]
fn unavailable_stub_reports_missing_stage1_emitter() {
    let caps_err = PLUGIN
        .capabilities_json()
        .expect_err("stub capabilities should fail");
    let exec_err = PLUGIN
        .execute(EmitterRequest::emit_document("(lir (schema 1))"))
        .expect_err("stub execute should fail");
    assert_eq!(caps_err, exec_err);
    let EmitterError::Refusal(refusal) = caps_err else {
        panic!("expected structured refusal, got {caps_err:?}");
    };
    assert_eq!(refusal.status, 69);
    assert_eq!(refusal.kind, "refusal");
    assert_eq!(refusal.category, "unavailable");
    assert_eq!(refusal.issue, "missing_stage1_emitter");
    assert_eq!(refusal.target, "x86_64");
    assert_eq!(refusal.shape, "build");
}

#[cfg(faber_generated_x86_64)]
mod generated_tests {
    use super::*;
    use radix_lir::{
        Block, BlockHint, BlockId, CallConv, Entry, EntryKind, FuncId, Function, Inst, IntBinOp,
        Op, Program, Sig, Term, Ty, ValId, sexp,
    };
    use std::path::Path;

    fn add_program() -> Program {
        Program {
            name: "add_demo".to_owned(),
            data: vec![],
            imports: vec![],
            entries: vec![Entry {
                name: "add_i64".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            }],
            functions: vec![Function {
                id: FuncId(0),
                name: "add_i64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            }],
        }
    }

    #[test]
    fn capabilities_json_advertises_x86_64_lir() {
        let json = PLUGIN.capabilities_json().expect("capabilities json");
        assert!(json.contains("\"target\": \"x86_64\""));
        assert!(json.contains("\"tier\": \"lir\""));
        assert!(json.contains("\"output_extension\": \"o\""));
    }

    #[test]
    fn sealed_and_document_produce_identical_object_and_assembly_bytes() {
        let program = add_program();
        let document = sexp::format_section_canonical(&program);

        for arch in ["x86_64-unknown-linux-gnu", "x86_64", "amd64"] {
            for opt in [OptMode::None, OptMode::Basic] {
                for format in [OutputFormat::Default, OutputFormat::Asm] {
                    let options = EmitterOptions {
                        arch: Some(arch.to_owned()),
                        opt: Some(opt),
                        output_format: format,
                        ..EmitterOptions::default()
                    };
                    let sealed = PLUGIN
                        .execute(
                            EmitterRequest::emit_sealed_ir(&program).with_options(options.clone()),
                        )
                        .expect("sealed emit succeeds");
                    let doc = PLUGIN
                        .execute(EmitterRequest::emit_document(&document).with_options(options))
                        .expect("document emit succeeds");
                    assert_eq!(
                        sealed, doc,
                        "sealed vs document mismatch for arch={arch} opt={opt:?} format={format:?}"
                    );
                    assert!(!sealed.bytes.is_empty());
                    if format == OutputFormat::Default {
                        assert_eq!(&sealed.bytes[..4], b"\x7fELF");
                        assert_eq!(u16::from_le_bytes([sealed.bytes[18], sealed.bytes[19]]), 62);
                    } else {
                        let asm = String::from_utf8(sealed.bytes).expect("utf8 assembly");
                        assert!(asm.contains("add_i64"));
                    }
                }
            }
        }
    }

    #[test]
    fn sealed_and_document_refusals_match() {
        let program = add_program();
        let document = sexp::format_section_canonical(&program);

        let foreign_opts = EmitterOptions {
            arch: Some("aarch64-apple-darwin".to_owned()),
            ..EmitterOptions::default()
        };
        assert_eq!(
            PLUGIN
                .execute(
                    EmitterRequest::emit_sealed_ir(&program).with_options(foreign_opts.clone())
                )
                .expect_err("foreign arch sealed"),
            PLUGIN
                .execute(EmitterRequest::emit_document(&document).with_options(foreign_opts))
                .expect_err("foreign arch doc"),
        );

        let bad_fmt = EmitterOptions {
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        };
        assert_eq!(
            PLUGIN
                .execute(EmitterRequest::emit_sealed_ir(&program).with_options(bad_fmt.clone()))
                .expect_err("json format sealed"),
            PLUGIN
                .execute(EmitterRequest::emit_document(&document).with_options(bad_fmt))
                .expect_err("json format doc"),
        );

        assert!(
            PLUGIN
                .execute(EmitterRequest::build_sealed_ir(&program))
                .is_err()
        );
        assert!(
            PLUGIN
                .execute(EmitterRequest::emit_package_dir(Path::new(".")))
                .is_err()
        );
        assert!(
            PLUGIN
                .execute(EmitterRequest::emit_sealed_ir(&42_i64))
                .is_err()
        );

        // COFF container refusal (#1569) passes LIR validation and refuses identically in pipeline.
        let coff_opts = EmitterOptions {
            arch: Some("x86_64-pc-windows-msvc".to_owned()),
            ..EmitterOptions::default()
        };
        assert_eq!(
            PLUGIN
                .execute(EmitterRequest::emit_sealed_ir(&program).with_options(coff_opts.clone()))
                .expect_err("coff sealed"),
            PLUGIN
                .execute(EmitterRequest::emit_document(&document).with_options(coff_opts))
                .expect_err("coff doc"),
        );

        // Authored linker sections pass radix_lir validation and refuse identically in pipeline.
        let mut sectioned = add_program();
        sectioned.functions[0].section = Some(".custom".to_owned());
        let sectioned_doc = sexp::format_section_canonical(&sectioned);
        for format in [OutputFormat::Default, OutputFormat::Asm] {
            let options = EmitterOptions {
                output_format: format,
                ..EmitterOptions::default()
            };
            assert_eq!(
                PLUGIN
                    .execute(
                        EmitterRequest::emit_sealed_ir(&sectioned).with_options(options.clone())
                    )
                    .expect_err("sectioned sealed"),
                PLUGIN
                    .execute(EmitterRequest::emit_document(&sectioned_doc).with_options(options))
                    .expect_err("sectioned doc"),
            );
        }

        let mut invalid = add_program();
        invalid.entries[0].func = FuncId(99);
        let invalid_doc = sexp::format_section_canonical(&invalid);
        let sealed_invalid = PLUGIN
            .execute(EmitterRequest::emit_sealed_ir(&invalid))
            .expect_err("invalid lir sealed");
        let doc_invalid = PLUGIN
            .execute(EmitterRequest::emit_document(&invalid_doc))
            .expect_err("invalid lir doc");
        match (sealed_invalid, doc_invalid) {
            (EmitterError::Refusal(s), EmitterError::Refusal(d)) => {
                assert_eq!(s.status, d.status);
                assert_eq!(s.kind, d.kind);
                assert_eq!(s.category, d.category);
                assert_eq!(s.issue, d.issue);
                assert_eq!(s.target, d.target);
                assert_eq!(s.shape, d.shape);
            }
            (other_s, other_d) => {
                panic!("expected matching Refusal variants, got {other_s:?} vs {other_d:?}")
            }
        }
    }
}
