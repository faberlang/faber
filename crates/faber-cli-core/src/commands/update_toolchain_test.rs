use super::*;

#[test]
fn extract_bundled_emitters_installs_only_valid_emitter_members() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut tar_bytes = Vec::new();
    {
        let encoder = flate2::write::GzEncoder::new(&mut tar_bytes, flate2::Compression::fast());
        let mut builder = tar::Builder::new(encoder);
        for (path, body) in [
            ("bin/faber", b"faber-bin".as_slice()),
            ("emitters/faber-emit-rust", b"rust-emitter".as_slice()),
            ("emitters/faber-emit-metal", b"metal-emitter".as_slice()),
            ("emitters/not-an-emitter", b"ignored".as_slice()),
            ("emitters/sub/faber-emit-bad", b"ignored".as_slice()),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(body.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(&mut header, path, body)
                .expect("append");
        }
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gz");
    }

    let emitters_dir = temp.path().join("emitters");
    let count = extract_bundled_emitters(&tar_bytes, &emitters_dir).expect("extract emitters");
    assert_eq!(count, 2);
    assert_eq!(
        fs::read(emitters_dir.join("faber-emit-rust")).expect("read rust"),
        b"rust-emitter"
    );
    assert_eq!(
        fs::read(emitters_dir.join("faber-emit-metal")).expect("read metal"),
        b"metal-emitter"
    );
    assert!(!emitters_dir.join("not-an-emitter").exists());
    assert!(!emitters_dir.join("sub").exists());
}
