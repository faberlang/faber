use super::*;

#[test]
fn text_join_writes_header_and_parts_without_alignment_casts() {
    let arena = crate::test_arena_ptr();
    let parts = [
        text_new(arena, b"sal"),
        text_new(arena, b""),
        text_new(arena, "ve 🌍".as_bytes()),
    ];
    let joined = unsafe { __faber_clif_v1_text_join(arena, 3, parts.as_ptr()) };
    assert_eq!(unsafe { text_bytes(joined) }, "salve 🌍".as_bytes());
}

#[test]
fn text_list_join_handles_empty_unicode_and_separators() {
    let arena = crate::test_arena_ptr();
    let separator = text_new(arena, " 🌍 ".as_bytes());
    let items: Vec<_> = ["α", "", "β"]
        .iter()
        .map(|s| (TAG_TEXT, text_new(arena, s.as_bytes()) as i64))
        .collect();
    let list = list_new_from(arena, &items);
    let joined = unsafe { __faber_clif_v1_text_join_list(arena, list, separator) };
    assert_eq!(unsafe { text_bytes(joined) }, "α 🌍  🌍 β".as_bytes());
    let empty = list_new_from(arena, &[]);
    let joined = unsafe { __faber_clif_v1_text_join_list(arena, empty, separator) };
    assert_eq!(unsafe { text_bytes(joined) }, b"");
    let no_separator = text_new(arena, b"");
    let joined = unsafe { __faber_clif_v1_text_join_list(arena, list, no_separator) };
    assert_eq!(unsafe { text_bytes(joined) }, "αβ".as_bytes());
}

#[test]
fn text_module_has_no_clippy_suppressions() {
    assert!(!include_str!("text.rs").contains("clippy::"));
}

fn make_mixed_multichunk_string() -> String {
    // > 4096 scalars spanning:
    //   Chunk 0 (0..1024): pure ASCII (tests per-chunk ASCII fast path in ChunkIndex)
    //   Chunk 1 (1024..2048): Faber glyphs + accented Latin ("αé…‥∞")
    //   Chunk 2 (2048..3072): 4-byte emoji ("🌍🦊")
    //   Chunk 3 (3072..4096): pure ASCII again
    //   Trailing partial chunk (4096..4500): mixed CJK + ASCII ("漢a")
    let mut s = String::new();
    for i in 0..1024 {
        s.push(char::from(b'a' + (i % 26) as u8));
    }
    let fab_glyphs = ['α', 'é', '…', '‥', '∞'];
    for i in 0..1024 {
        s.push(fab_glyphs[i % fab_glyphs.len()]);
    }
    let emojis = ['🌍', '🦊'];
    for i in 0..1024 {
        s.push(emojis[i % emojis.len()]);
    }
    for i in 0..1024 {
        s.push(char::from(b'A' + (i % 26) as u8));
    }
    for i in 0..404 {
        s.push(if i % 2 == 0 { '漢' } else { 'z' });
    }
    s
}

#[test]
fn swar_count_utf8_scalars_matches_chars_count_across_alignments() {
    let samples = [
        "",
        "a",
        "hello!",
        "12345678",
        "123456789",
        "aé漢字🌍🦊…‥∞",
        "01234567é漢字🌍abcdef",
    ];
    for base in samples {
        for pad in 0..=16 {
            let mut s = "x".repeat(pad);
            s.push_str(base);
            let (count, is_ascii) = count_utf8_scalars(s.as_bytes());
            assert_eq!(count, s.chars().count(), "pad={pad} base={base:?}");
            assert_eq!(is_ascii, s.is_ascii(), "pad={pad} base={base:?}");
        }
    }
}

#[test]
fn small_empty_and_single_ascii_handles_do_zero_arena_allocations() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let long_bytes = "a".repeat(200);
    let long = text_new(arena_ptr, long_bytes.as_bytes());
    let mixed = text_new(arena_ptr, "aé漢字🌍".repeat(20).as_bytes());

    let before = arena.allocations();
    let empty_a = text_new(arena_ptr, b"");
    let empty_slice = unsafe { __faber_clif_v1_text_slice(arena_ptr, long, 5, 5) };
    let empty_from = unsafe { __faber_clif_v1_text_slice_from(arena_ptr, long, 200) };
    let empty_bytes = unsafe { __faber_clif_v1_text_slice_bytes(arena_ptr, long, 10, 10) };
    assert_eq!(arena.allocations(), before);
    for h in [empty_a, empty_slice, empty_from, empty_bytes] {
        assert_eq!(unsafe { text_bytes(h) }, b"");
    }

    let before = arena.allocations();
    let ch_a = text_new(arena_ptr, b"Z");
    let slice_1 = unsafe { __faber_clif_v1_text_slice(arena_ptr, long, 10, 11) };
    let slice_1_bytes = unsafe { __faber_clif_v1_text_slice_bytes(arena_ptr, long, 10, 11) };
    let idx_ascii = unsafe { __faber_clif_v1_text_index(arena_ptr, long, 10) };
    let idx_mixed_ascii = unsafe { __faber_clif_v1_text_index(arena_ptr, mixed, 0) };
    assert_eq!(arena.allocations(), before);
    assert_eq!(unsafe { text_bytes(ch_a) }, b"Z");
    assert_eq!(unsafe { text_bytes(slice_1) }, b"a");
    assert_eq!(unsafe { text_bytes(slice_1_bytes) }, b"a");
    assert_eq!(unsafe { text_bytes(idx_ascii) }, b"a");
    assert_eq!(unsafe { text_bytes(idx_mixed_ascii) }, b"a");
}

#[test]
fn model_a_zero_copy_views_and_small_inline_copy_boundaries() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let source_str = make_mixed_multichunk_string();
    let expected_chars: Vec<char> = source_str.chars().collect();
    assert_eq!(expected_chars.len(), 4500);

    let handle = text_new(arena_ptr, source_str.as_bytes());
    let parent_bytes = unsafe { text_bytes(handle) };
    let parent_start = parent_bytes.as_ptr() as usize;
    let parent_end = parent_start + parent_bytes.len();
    assert_eq!(unsafe { __faber_clif_v1_text_len(arena_ptr, handle) }, 4500);

    // Small prefix slice_from(3) must not allocate ChunkIndex on parent.
    let tail_from_3 = unsafe { __faber_clif_v1_text_slice_from(arena_ptr, handle, 3) };
    let parent_view = unsafe { &*handle.cast::<TextView>() };
    assert!(
        parent_view.index.get().is_null(),
        "short slice_from(3) must not eagerly build ChunkIndex"
    );
    let want_from_3: String = expected_chars[3..].iter().collect();
    assert_eq!(unsafe { text_bytes(tail_from_3) }, want_from_3.as_bytes());
    assert_eq!(
        unsafe { __faber_clif_v1_text_len(arena_ptr, tail_from_3) },
        4497
    );
    let tail_ptr = unsafe { text_bytes(tail_from_3) }.as_ptr() as usize;
    assert!(tail_ptr >= parent_start && tail_ptr < parent_end);

    // Deep cross-chunk slice (> 64 B) builds ChunkIndex lazily and shares storage zero-copy.
    let sub1 = unsafe { __faber_clif_v1_text_slice(arena_ptr, handle, 900, 3200) };
    assert!(
        !parent_view.index.get().is_null(),
        "deep cross-chunk slice builds ChunkIndex"
    );
    let sub1_view = unsafe { &*sub1.cast::<TextView>() };
    assert_eq!(sub1_view.index.get(), parent_view.index.get());
    let sub1_bytes = unsafe { text_bytes(sub1) };
    let sub1_ptr = sub1_bytes.as_ptr() as usize;
    assert!(sub1_ptr >= parent_start && sub1_ptr + sub1_bytes.len() <= parent_end);
    let want_sub1: String = expected_chars[900..3200].iter().collect();
    assert_eq!(sub1_bytes, want_sub1.as_bytes());
    assert_eq!(unsafe { __faber_clif_v1_text_len(arena_ptr, sub1) }, 2300);

    // Nested slice inside sub1 reuses the same ChunkIndex and stays zero-copy for > 64 B.
    let sub2 = unsafe { __faber_clif_v1_text_slice(arena_ptr, sub1, 150, 2150) };
    let sub2_view = unsafe { &*sub2.cast::<TextView>() };
    assert_eq!(sub2_view.index.get(), parent_view.index.get());
    let sub2_bytes = unsafe { text_bytes(sub2) };
    let sub2_ptr = sub2_bytes.as_ptr() as usize;
    assert!(sub2_ptr >= parent_start && sub2_ptr + sub2_bytes.len() <= parent_end);
    let want_sub2: String = expected_chars[1050..3050].iter().collect();
    assert_eq!(sub2_bytes, want_sub2.as_bytes());
    assert_eq!(unsafe { __faber_clif_v1_text_len(arena_ptr, sub2) }, 2000);

    // Nested pure-ASCII sub-slice inside mixed string (chunk 3: 3072..4096 -> sub1 offset 2172..2272)
    // detects ASCII in O(1) without scanning!
    let ascii_sub = unsafe { __faber_clif_v1_text_slice(arena_ptr, sub1, 2172, 2272) };
    assert!(!unsafe { __faber_clif_v1_text_ascii(arena_ptr, ascii_sub) }.is_null());
    let want_ascii_sub: String = expected_chars[3072..3172].iter().collect();
    assert_eq!(unsafe { text_bytes(ascii_sub) }, want_ascii_sub.as_bytes());

    // Small slice (<= 64 B) copies inline and NEVER pins parent pointer!
    let small_sub = unsafe { __faber_clif_v1_text_slice(arena_ptr, sub1, 130, 145) };
    let small_word0 = unsafe { std::ptr::read_unaligned(small_sub.cast::<i64>()) };
    assert!(small_word0 >= 0, "small slice <= 64 B must be inline copy");
    let small_ptr = unsafe { text_bytes(small_sub) }.as_ptr() as usize;
    assert!(small_ptr < parent_start || small_ptr >= parent_end);
    let want_small: String = expected_chars[1030..1045].iter().collect();
    assert_eq!(unsafe { text_bytes(small_sub) }, want_small.as_bytes());

    // Indexing across chunk boundaries + sequential cursor step + trailing partial chunk.
    for pos in [
        0_usize, 500, 1023, 1024, 1025, 1536, 2047, 2048, 2049, 2050, 2051, 3071, 3072, 4095, 4096,
        4498, 4499,
    ] {
        let ch_handle = unsafe { __faber_clif_v1_text_index(arena_ptr, handle, pos as i64) };
        let mut buf = [0_u8; 4];
        let want = expected_chars[pos].encode_utf8(&mut buf).as_bytes();
        assert_eq!(unsafe { text_bytes(ch_handle) }, want, "pos={pos}");
        let opt = unsafe { __faber_clif_v1_text_index_opt(arena_ptr, handle, pos as i64) };
        assert!(!opt.is_null());
        assert_eq!(
            unsafe { text_bytes((*opt).bits as *const u8) },
            want,
            "opt pos={pos}"
        );
    }
    assert!(unsafe { __faber_clif_v1_text_index_opt(arena_ptr, handle, 4500) }.is_null());
    assert!(unsafe { __faber_clif_v1_text_index_opt(arena_ptr, handle, -1) }.is_null());

    // Indexing on a nested TextView offset into shared ChunkIndex.
    for rel in [0_usize, 1, 2, 124, 125, 999, 1998, 1999] {
        let ch_handle = unsafe { __faber_clif_v1_text_index(arena_ptr, sub2, rel as i64) };
        let mut buf = [0_u8; 4];
        let want = expected_chars[1050 + rel].encode_utf8(&mut buf).as_bytes();
        assert_eq!(unsafe { text_bytes(ch_handle) }, want, "sub2 rel={rel}");
    }
}

#[test]
fn large_rodata_inline_literal_caches_text_meta_and_shares_chunk_index() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let source = make_mixed_multichunk_string();
    let raw = source.as_bytes();
    // Construct an 8-aligned static-style inline `[len: i64][bytes...]` handle (word0 >= 0).
    let mut inline_buf = vec![0_u64; 1 + raw.len().div_ceil(8)];
    inline_buf[0] = raw.len() as u64;
    unsafe {
        std::ptr::copy_nonoverlapping(
            raw.as_ptr(),
            inline_buf.as_mut_ptr().cast::<u8>().add(8),
            raw.len(),
        );
    }
    let rodata_handle = inline_buf.as_ptr().cast::<u8>();
    assert_eq!(
        unsafe { __faber_clif_v1_text_len(arena_ptr, rodata_handle) },
        4500
    );
    let after_first = arena.allocations();
    // Second text_len hits arena.text_meta cache with zero allocations.
    assert_eq!(
        unsafe { __faber_clif_v1_text_len(arena_ptr, rodata_handle) },
        4500
    );
    assert_eq!(arena.allocations(), after_first);

    // Slicing from the rodata literal shares its lazy ChunkIndex.
    let sub = unsafe { __faber_clif_v1_text_slice(arena_ptr, rodata_handle, 1200, 3500) };
    let expected: String = source.chars().skip(1200).take(2300).collect();
    assert_eq!(unsafe { text_bytes(sub) }, expected.as_bytes());
    let sub_ptr = unsafe { text_bytes(sub) }.as_ptr() as usize;
    let rodata_bytes_ptr = unsafe { rodata_handle.add(8) } as usize;
    assert!(sub_ptr >= rodata_bytes_ptr && sub_ptr < rodata_bytes_ptr + raw.len());
}

#[test]
fn text_slice_bytes_and_text_byte_len_handle_ascii_without_scanning() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let ascii_str: String = (0..3000)
        .map(|i| char::from(b'a' + (i % 26) as u8))
        .collect();
    let handle = text_new(arena_ptr, ascii_str.as_bytes());
    assert_eq!(
        unsafe { __faber_clif_v1_text_byte_len(arena_ptr, handle) },
        3000
    );
    let sub = unsafe { __faber_clif_v1_text_slice_bytes(arena_ptr, handle, 200, 2500) };
    assert_eq!(
        unsafe { __faber_clif_v1_text_byte_len(arena_ptr, sub) },
        2300
    );
    assert_eq!(unsafe { text_bytes(sub) }, &ascii_str.as_bytes()[200..2500]);
    let parent_ptr = unsafe { text_bytes(handle) }.as_ptr() as usize;
    let sub_ptr = unsafe { text_bytes(sub) }.as_ptr() as usize;
    assert_eq!(sub_ptr, parent_ptr + 200);
    assert!(!unsafe { __faber_clif_v1_text_ascii(arena_ptr, sub) }.is_null());

    // Inline small ASCII slice and 1-byte static slice via slice_bytes.
    let small = unsafe { __faber_clif_v1_text_slice_bytes(arena_ptr, sub, 5, 25) };
    assert_eq!(
        unsafe { __faber_clif_v1_text_byte_len(arena_ptr, small) },
        20
    );
    assert_eq!(
        unsafe { text_bytes(small) },
        &ascii_str.as_bytes()[205..225]
    );
    let before = arena.allocations();
    let one = unsafe { __faber_clif_v1_text_slice_bytes(arena_ptr, sub, 7, 8) };
    assert_eq!(arena.allocations(), before);
    assert_eq!(unsafe { text_bytes(one) }, &ascii_str.as_bytes()[207..208]);
}

#[test]
fn text_range_handles_stride_one_zero_copy_and_stride_gt_one() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let source = make_mixed_multichunk_string();
    let chars: Vec<char> = source.chars().collect();
    let handle = text_new(arena_ptr, source.as_bytes());
    let parent_ptr = unsafe { text_bytes(handle) }.as_ptr() as usize;

    // Interval tuple layout: [start, end, inclusive (0/1), optional stride]
    let make_interval = |start: i64, end: i64, inclusive: bool, stride: Option<i64>| {
        let mut cells = vec![
            (TAG_INT, start),
            (TAG_INT, end),
            (TAG_INT, i64::from(inclusive)),
        ];
        if let Some(step) = stride {
            cells.push((TAG_INT, step));
        }
        list_new_from(arena_ptr, &cells)
    };

    // Stride 1 (> 64 B) delegates to zero-copy Model A TextView.
    let iv1 = make_interval(1000, 3000, true, None);
    let r1 = unsafe { __faber_clif_v1_text_range(arena_ptr, handle, iv1) };
    let r1_bytes = unsafe { text_bytes(r1) };
    let r1_ptr = r1_bytes.as_ptr() as usize;
    assert!(r1_ptr >= parent_ptr && r1_ptr < parent_ptr + unsafe { text_bytes(handle) }.len());
    let want1: String = chars[1000..=3000].iter().collect();
    assert_eq!(r1_bytes, want1.as_bytes());

    // Stride 7 on mixed multi-chunk UTF-8.
    let iv7 = make_interval(1020, 2100, false, Some(7));
    let r7 = unsafe { __faber_clif_v1_text_range(arena_ptr, handle, iv7) };
    let want7: String = chars[1020..2100].iter().step_by(7).collect();
    assert_eq!(unsafe { text_bytes(r7) }, want7.as_bytes());

    // Stride 3 on pure ASCII.
    let ascii = text_new(arena_ptr, "abcdefghijklmnopqrstuvwxyz".repeat(5).as_bytes());
    let iv3 = make_interval(5, 95, false, Some(3));
    let r3 = unsafe { __faber_clif_v1_text_range(arena_ptr, ascii, iv3) };
    let want3: String = "abcdefghijklmnopqrstuvwxyz"
        .repeat(5)
        .chars()
        .skip(5)
        .take(90)
        .step_by(3)
        .collect();
    assert_eq!(unsafe { text_bytes(r3) }, want3.as_bytes());
}

#[test]
fn trap_text_and_trap_conversion_text_read_sliced_text_views() {
    const CHILD: &str = "FABER_TEST_TRAP_TEXT_VIEW";
    if let Ok(mode) = std::env::var(CHILD) {
        let arena = crate::test_arena_ptr();
        let base = format!(
            "prefix-{}-suffix-padding-to-exceed-64-bytes-with-unicode-…-and-🦊",
            "0123456789".repeat(8)
        );
        let handle = text_new(arena, base.as_bytes());
        let sliced = unsafe { __faber_clif_v1_text_slice(arena, handle, 7, 96) };
        assert!(
            unsafe { std::ptr::read_unaligned(sliced.cast::<i64>()) } < 0,
            "sliced message must be a TextView"
        );
        if mode == "conv" {
            unsafe { crate::__faber_clif_v1_trap_conversion_text(arena, sliced) };
        } else {
            unsafe { crate::__faber_clif_v1_trap_text(arena, sliced) };
        }
    }

    for (mode, expected_code) in [("logic", 70), ("conv", 65)] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "text::text_test::trap_text_and_trap_conversion_text_read_sliced_text_views",
            ])
            .env(CHILD, mode)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(expected_code), "mode={mode}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&"0123456789".repeat(8)),
            "mode={mode} stderr={stderr:?}"
        );
        assert!(stderr.contains("suffix"), "mode={mode} stderr={stderr:?}");
    }
}
