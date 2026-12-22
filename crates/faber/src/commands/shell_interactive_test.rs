//! Unit tests for the interactive paste-first `fsh` / `faber shell` sandbox.

use super::shell_interactive::{
    InputEvent, InteractiveSession, MetaCommand, PASTE_END, PASTE_START, PasteDecoder, PasteMode,
    SessionStep, SnippetRunner, classify_snippet, parse_meta_command, prepare_test_source,
    snippet_declares_frontmatter_locale, split_shell_words, strip_markdown_fences,
};
use std::io::{self, Read};
use std::path::PathBuf;

/// Reader that yields at most `chunk_size` bytes per `read()` call to stress-test streaming
/// escape-sequence and UTF-8 boundaries.
struct ChunkedReader<'a> {
    data: &'a [u8],
    offset: usize,
    chunk_size: usize,
}

impl<'a> ChunkedReader<'a> {
    fn new(data: &'a [u8], chunk_size: usize) -> Self {
        Self {
            data,
            offset: 0,
            chunk_size,
        }
    }
}

impl Read for ChunkedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.offset >= self.data.len() {
            return Ok(0);
        }
        let remaining = self.data.len() - self.offset;
        let take = remaining.min(buf.len()).min(self.chunk_size);
        buf[..take].copy_from_slice(&self.data[self.offset..self.offset + take]);
        self.offset += take;
        Ok(take)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RecordedCall {
    Snippet {
        source: String,
        mode: PasteMode,
        locale_override: Option<String>,
        args: Vec<String>,
    },
    Test {
        source: String,
    },
}

#[derive(Default)]
struct RecordingRunner {
    calls: Vec<RecordedCall>,
    next_exit: i32,
}

impl SnippetRunner for RecordingRunner {
    fn run_snippet(
        &mut self,
        source: &str,
        mode: PasteMode,
        locale_override: Option<&str>,
        args: &[String],
    ) -> Result<i32, String> {
        self.calls.push(RecordedCall::Snippet {
            source: source.to_owned(),
            mode,
            locale_override: locale_override.map(str::to_owned),
            args: args.to_vec(),
        });
        Ok(self.next_exit)
    }

    fn run_test(&mut self, source: &str) -> Result<i32, String> {
        self.calls.push(RecordedCall::Test {
            source: source.to_owned(),
        });
        Ok(self.next_exit)
    }
}

#[test]
fn strip_markdown_fences_handles_fenced_and_plain_snippets() {
    let fenced = "\n```faber\nmain {\n    print \"hi\"\n}\n```\n\n";
    assert_eq!(
        strip_markdown_fences(fenced),
        "main {\n    print \"hi\"\n}\n"
    );

    let plain_fence = "```\r\nlet signed x ← 1\r\nprint x\r\n```";
    assert_eq!(
        strip_markdown_fences(plain_fence),
        "let signed x ← 1\nprint x\n"
    );

    let four_ticks = "````fab\nprint \"nested ``` ok\"\n````";
    assert_eq!(
        strip_markdown_fences(four_ticks),
        "print \"nested ``` ok\"\n"
    );

    let unfenced = "\n  print 1 + 2\n";
    assert_eq!(strip_markdown_fences(unfenced), "  print 1 + 2\n");

    let empty_fence = "```faber\n```\n";
    assert_eq!(strip_markdown_fences(empty_fence), "");
}

#[test]
fn classify_snippet_distinguishes_wrap_raw_and_test_only_across_locales() {
    // Bare English statements wrap in `main`.
    assert_eq!(
        classify_snippet("let signed x ← 2 + 3\nprint x\n", "en"),
        PasteMode::Wrap
    );
    assert_eq!(
        classify_snippet("# comment\nprint \"hi\"\n", "en"),
        PasteMode::Wrap
    );

    // Complete English programs run raw.
    assert_eq!(
        classify_snippet("main {\n    print \"hi\"\n}\n", "en"),
        PasteMode::Raw
    );
    assert_eq!(
        classify_snippet("# header comment\nmain {\n    print 1\n}\n", "en"),
        PasteMode::Raw
    );
    assert_eq!(
        classify_snippet(
            "import from \"norma:process\"\nmain {\n    print 1\n}\n",
            "en"
        ),
        PasteMode::Raw
    );
    assert_eq!(
        classify_snippet(
            "fn double(signed x) → signed {\n    return x * 2\n}\nmain {\n    print double(2)\n}\n",
            "en"
        ),
        PasteMode::Raw
    );
    assert_eq!(
        classify_snippet(
            "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    print 1\n}\n",
            "en"
        ),
        PasteMode::Raw
    );

    // Program with BOTH `main` and `+++ faber test` runs `main` on paste (user can type `:test`).
    assert_eq!(
        classify_snippet(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    print 1\n}\n\n+++ faber test\ntest \"ok\" {\n    assert true\n}\n",
            "en"
        ),
        PasteMode::Raw
    );

    // Test-only snippets auto-dispatch to `faber test`.
    assert_eq!(
        classify_snippet(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn add(signed a, signed b) → signed {\n    return a + b\n}\n\n+++ faber test\ntest \"add\" {\n    assert add(1, 2) ≡ 3\n}\n",
            "en"
        ),
        PasteMode::TestOnly
    );
    assert_eq!(
        classify_snippet(
            "describe \"math\" {\n    test \"ok\" {\n        assert 1 + 1 ≡ 2\n    }\n}\n",
            "en"
        ),
        PasteMode::TestOnly
    );

    // Non-English locales (Latin and Simplified Chinese).
    assert_eq!(
        classify_snippet("scribe \"salve\"\n", "la"),
        PasteMode::Wrap
    );
    assert_eq!(
        classify_snippet("incipit {\n    scribe \"salve\"\n}\n", "la"),
        PasteMode::Raw
    );
    assert_eq!(
        classify_snippet("写入 \"你好\"\n", "zh-Hans"),
        PasteMode::Wrap
    );
    assert_eq!(
        classify_snippet("入口 {\n    写入 \"你好\"\n}\n", "zh-Hans"),
        PasteMode::Raw
    );

    // Frontmatter `locale = "la"` recognized even while active session locale is `en`.
    let la_frontmatter =
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {\n    scribe \"salve\"\n}\n";
    assert!(snippet_declares_frontmatter_locale(la_frontmatter));
    assert_eq!(classify_snippet(la_frontmatter, "en"), PasteMode::Raw);
    assert!(!snippet_declares_frontmatter_locale(
        "main {\n    print 1\n}\n"
    ));
}

#[test]
fn prepare_test_source_prepends_locale_header_only_when_needed() {
    assert_eq!(
        prepare_test_source("test \"a\" {\n    assert true\n}\n", "en"),
        "test \"a\" {\n    assert true\n}\n"
    );
    assert_eq!(
        prepare_test_source("proba \"a\" {\n    adfirma verum\n}\n", "la"),
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nproba \"a\" {\n    adfirma verum\n}\n"
    );
    let structured_no_header = "+++ faber\n@ publica\nfunctio f() → signatus { redde 1 }\n\n+++ faber test\nproba \"f\" { adfirma f() ≡ 1 }\n";
    assert_eq!(
        prepare_test_source(structured_no_header, "la"),
        format!("+++ toml\nlocale = \"la\"\n\n{structured_no_header}")
    );
    let toml_without_locale =
        "+++ toml\nname = \"demo\"\n\n+++ faber test\nproba \"a\" { adfirma verum }\n";
    assert_eq!(
        prepare_test_source(toml_without_locale, "la"),
        "+++ toml\nlocale = \"la\"\nname = \"demo\"\n\n+++ faber test\nproba \"a\" { adfirma verum }\n"
    );
    let shebang_without_locale =
        "#!/usr/bin/env fsh\n+++ faber test\nproba \"a\" { adfirma verum }\n";
    assert_eq!(
        prepare_test_source(shebang_without_locale, "la"),
        "#!/usr/bin/env fsh\n+++ toml\nlocale = \"la\"\n\n+++ faber test\nproba \"a\" { adfirma verum }\n"
    );
    let implicit_with_test = "@ publica\nfunctio f() → signatus { redde 1 }\n\n+++ faber test\nproba \"f\" { adfirma f() ≡ 1 }\n";
    assert_eq!(
        prepare_test_source(implicit_with_test, "la"),
        format!("+++ toml\nlocale = \"la\"\n\n+++ faber\n{implicit_with_test}")
    );
    let already_has_header =
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nproba \"a\" {\n    adfirma verum\n}\n";
    assert_eq!(
        prepare_test_source(already_has_header, "la"),
        already_has_header
    );
}

#[test]
fn parse_meta_command_and_shell_words() {
    assert_eq!(parse_meta_command("print 1"), None);
    assert_eq!(parse_meta_command(":help"), Some(MetaCommand::Help));
    assert_eq!(parse_meta_command(":?"), Some(MetaCommand::Help));
    assert_eq!(parse_meta_command(":quit"), Some(MetaCommand::Quit));
    assert_eq!(parse_meta_command(":q"), Some(MetaCommand::Quit));
    assert_eq!(parse_meta_command(":test"), Some(MetaCommand::Test));
    assert_eq!(parse_meta_command(":paste"), Some(MetaCommand::PasteStart));
    assert_eq!(parse_meta_command(":locale"), Some(MetaCommand::LocaleShow));
    assert_eq!(
        parse_meta_command(":locale zh-Hans"),
        Some(MetaCommand::LocaleSet("zh-Hans".to_owned()))
    );
    assert_eq!(
        parse_meta_command(":rerun --flag \"two words\" 'a b'"),
        Some(MetaCommand::Rerun(vec![
            "--flag".to_owned(),
            "two words".to_owned(),
            "a b".to_owned(),
        ]))
    );
    assert_eq!(
        parse_meta_command(":save \"my script.fab\""),
        Some(MetaCommand::Save(PathBuf::from("my script.fab")))
    );
    assert!(matches!(
        parse_meta_command(":save"),
        Some(MetaCommand::UsageError(_))
    ));
    assert_eq!(
        parse_meta_command(":bogus"),
        Some(MetaCommand::Unknown("bogus".to_owned()))
    );
    assert_eq!(
        split_shell_words("a \"b c\" d\\ e"),
        vec!["a".to_owned(), "b c".to_owned(), "d e".to_owned()]
    );
}

#[test]
fn paste_decoder_handles_chunked_bracketed_paste_utf8_and_editing() {
    let mut stream = Vec::new();
    // 1. Bracketed paste with Unicode glyphs, CRLF, and a non-end escape sequence inside.
    stream.extend_from_slice(PASTE_START);
    stream.extend_from_slice(
        "let signed x ← 42\r\nprint \"→ \x1b[31m≡\x1b[0m\"\rprint «ok»".as_bytes(),
    );
    stream.extend_from_slice(PASTE_END);
    // 2. Typed command with arrow key (ignored) + backspace over multi-byte char + Enter.
    stream.extend_from_slice(b":loca\x1b[A\xc3\xa9\x7fle la\r\n");
    // 3. Ctrl-C interrupt.
    stream.push(0x03);
    // 4. Ctrl-D on empty line -> EOF.
    stream.push(0x04);

    // Feed 1 byte at a time to stress every escape-sequence and UTF-8 boundary.
    let mut reader = ChunkedReader::new(&stream, 1);
    let mut decoder = PasteDecoder::new();
    let mut echo = Vec::new();

    assert_eq!(
        decoder
            .read_event(&mut reader, Some(&mut echo))
            .expect("paste event"),
        InputEvent::Paste("let signed x ← 42\nprint \"→ \x1b[31m≡\x1b[0m\"\nprint «ok»".to_owned())
    );
    assert_eq!(
        decoder
            .read_event(&mut reader, Some(&mut echo))
            .expect("line event"),
        InputEvent::Line(":locale la".to_owned())
    );
    assert_eq!(
        decoder
            .read_event(&mut reader, Some(&mut echo))
            .expect("interrupt event"),
        InputEvent::Interrupt
    );
    assert_eq!(
        decoder
            .read_event(&mut reader, Some(&mut echo))
            .expect("eof event"),
        InputEvent::Eof
    );
}

#[test]
fn interactive_session_paste_rerun_save_test_locale_and_manual_paste() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut session = InteractiveSession::new("fsh", "en");
    let mut runner = RecordingRunner::default();
    let mut out = Vec::new();
    let mut err = Vec::new();

    // 1. Pasting fenced bare statements strips fences and runs wrapped in `en`.
    let step = session.handle_event(
        InputEvent::Paste("```faber\nlet signed n ← 7\nprint n\n```".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(step, SessionStep::Continue);
    assert_eq!(session.last_snippet(), Some("let signed n ← 7\nprint n\n"));
    assert_eq!(
        runner.calls.last(),
        Some(&RecordedCall::Snippet {
            source: "let signed n ← 7\nprint n\n".to_owned(),
            mode: PasteMode::Wrap,
            locale_override: Some("en".to_owned()),
            args: Vec::new(),
        })
    );

    // 2. `:rerun` forwards arguments verbatim.
    let step = session.handle_event(
        InputEvent::Line(":rerun --count 3 \"hello world\"".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(step, SessionStep::Continue);
    assert_eq!(
        runner.calls.last(),
        Some(&RecordedCall::Snippet {
            source: "let signed n ← 7\nprint n\n".to_owned(),
            mode: PasteMode::Wrap,
            locale_override: Some("en".to_owned()),
            args: vec![
                "--count".to_owned(),
                "3".to_owned(),
                "hello world".to_owned(),
            ],
        })
    );

    // 3. Pasting a Latin frontmatter shebang snippet leaves `locale_override` as `None`.
    let shebang_la = "#!/usr/bin/env fsh\n+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {\n    scribe \"salve\"\n}\n";
    session.handle_event(
        InputEvent::Paste(shebang_la.to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(
        runner.calls.last(),
        Some(&RecordedCall::Snippet {
            source: shebang_la.to_owned(),
            mode: PasteMode::Raw,
            locale_override: None,
            args: Vec::new(),
        })
    );

    // 4. `:save` writes the snippet and marks `#!` scripts executable on Unix.
    let saved = temp.path().join("saved-tool");
    session.handle_event(
        InputEvent::Line(format!(":save {}", saved.display())),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(
        std::fs::read_to_string(&saved).expect("read saved"),
        shebang_la
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&saved)
            .expect("meta")
            .permissions()
            .mode();
        assert_ne!(mode & 0o111, 0, "shebang script should be executable");
    }

    // 5. `:locale la` switches default locale; invalid locale is rejected without clobbering.
    session.handle_event(
        InputEvent::Line(":locale la".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(session.locale(), "la");
    assert_eq!(session.prompt(), "fsh[la]> ");

    session.handle_event(
        InputEvent::Line(":locale nope".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(session.locale(), "la");
    assert!(String::from_utf8_lossy(&err).contains("unknown locale `nope`"));

    // 6. `:test` on last snippet invokes `run_test`.
    session.handle_event(
        InputEvent::Line(":test".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(
        runner.calls.last(),
        Some(&RecordedCall::Test {
            source: shebang_la.to_owned(),
        })
    );

    // 7. Manual `:paste` mode accumulates lines until `:run` and respects non-zero exit code.
    runner.next_exit = 42;
    session.handle_event(
        InputEvent::Line(":paste".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(session.prompt(), "...> ");
    session.handle_event(
        InputEvent::Line("scribe \"manual\"".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    session.handle_event(
        InputEvent::Line(":run".to_owned()),
        &mut out,
        &mut err,
        &mut runner,
    );
    assert_eq!(
        runner.calls.last(),
        Some(&RecordedCall::Snippet {
            source: "scribe \"manual\"\n".to_owned(),
            mode: PasteMode::Wrap,
            locale_override: Some("la".to_owned()),
            args: Vec::new(),
        })
    );
    assert!(String::from_utf8_lossy(&err).contains("[exit 42]"));

    // 8. `:quit` exits cleanly.
    assert_eq!(
        session.handle_event(
            InputEvent::Line(":quit".to_owned()),
            &mut out,
            &mut err,
            &mut runner
        ),
        SessionStep::Exit
    );
}
