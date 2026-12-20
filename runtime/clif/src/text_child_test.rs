//! Regression tests for `TextView.index` child-arena safety (#513).

use super::{
    __faber_clif_v1_text_index, __faber_clif_v1_text_index_opt, __faber_clif_v1_text_len,
    __faber_clif_v1_text_slice, __faber_clif_v1_text_slice_from, TextView, text_bytes, text_new,
};
use crate::arena::{Arena, arena_detach_active, arena_enter_child, arena_ref, arena_release_child};

fn make_long_multichunk_text() -> String {
    // > 64 B and > 4096 scalars spanning ASCII, 2-byte, 3-byte, and 4-byte UTF-8.
    let mut text = String::new();
    for i in 0..1024 {
        text.push(char::from(b'a' + (i % 26) as u8));
    }
    let glyphs = ['α', 'é', '…', '‥', '∞'];
    for i in 0..1024 {
        text.push(glyphs[i % glyphs.len()]);
    }
    let emojis = ['🌍', '🦊'];
    for i in 0..1024 {
        text.push(emojis[i % emojis.len()]);
    }
    for i in 0..1024 {
        text.push(char::from(b'A' + (i % 26) as u8));
    }
    for i in 0..404 {
        text.push(if i % 2 == 0 { '漢' } else { 'z' });
    }
    text
}

fn assert_char_at(arena: *const Arena, handle: *const u8, expected: &[char], pos: usize) {
    let mut buf = [0_u8; 4];
    let want = expected[pos].encode_utf8(&mut buf).as_bytes();
    let ch = unsafe { __faber_clif_v1_text_index(arena, handle, pos as i64) };
    assert_eq!(unsafe { text_bytes(ch) }, want, "text_index pos={pos}");
    let opt = unsafe { __faber_clif_v1_text_index_opt(arena, handle, pos as i64) };
    assert!(!opt.is_null(), "text_index_opt pos={pos}");
    assert_eq!(
        unsafe { text_bytes((*opt).bits as *const u8) },
        want,
        "text_index_opt pos={pos}"
    );
}

#[test]
fn child_arena_does_not_mutate_parent_text_view_index_across_reset_and_poison() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let source = make_long_multichunk_text();
    let expected: Vec<char> = source.chars().collect();
    assert_eq!(expected.len(), 4500);
    assert!(source.len() > 64);

    let parent = text_new(root_ptr, source.as_bytes());
    let parent_view = unsafe { &*parent.cast::<TextView>() };
    assert!(parent_view.index.get().is_null());

    // Enter a child arena and deeply index/slice the parent-owned TextView.
    let prev = arena_enter_child(root_ptr);
    let child_ptr = arena_ref(root_ptr);
    let probes = [
        0_usize, 500, 1023, 1024, 1025, 1536, 2047, 2048, 2049, 3071, 3072, 4095, 4096, 4498, 4499,
    ];
    for pos in probes {
        assert_char_at(root_ptr, parent, &expected, pos);
    }
    let slice = unsafe { __faber_clif_v1_text_slice(root_ptr, parent, 900, 3200) };
    let want_slice: String = expected[900..3200].iter().collect();
    assert_eq!(unsafe { text_bytes(slice) }, want_slice.as_bytes());
    let tail = unsafe { __faber_clif_v1_text_slice_from(root_ptr, parent, 1500) };
    let want_tail: String = expected[1500..].iter().collect();
    assert_eq!(unsafe { text_bytes(tail) }, want_tail.as_bytes());

    // Parent TextView.index must remain null so no child pointer escapes.
    assert!(
        parent_view.index.get().is_null(),
        "child arena must not write ChunkIndex into parent TextView"
    );
    // Child-owned slice starts unindexed and may lazily cache its own child-owned index.
    let slice_view = unsafe { &*slice.cast::<TextView>() };
    assert!(slice_view.index.get().is_null());
    assert!(child_ptr.owns_ptr(slice.cast::<u8>()));
    for rel in [0_usize, 200, 1000, 1800, 2299] {
        assert_char_at(root_ptr, slice, &expected[900..3200], rel);
    }
    let slice_index = slice_view.index.get();
    assert!(
        !slice_index.is_null(),
        "child-owned slice should cache its own ChunkIndex"
    );
    assert!(child_ptr.owns_ptr(slice_index.cast::<u8>()));

    // Nested child must not mutate either root's parent or outer child's slice.
    let outer_slice = unsafe { __faber_clif_v1_text_slice(root_ptr, parent, 100, 4400) };
    let outer_slice_view = unsafe { &*outer_slice.cast::<TextView>() };
    assert!(outer_slice_view.index.get().is_null());
    let prev_nested = arena_enter_child(root_ptr);
    assert_char_at(root_ptr, outer_slice, &expected[100..4400], 2100);
    assert_char_at(root_ptr, parent, &expected, 2200);
    assert!(parent_view.index.get().is_null());
    assert!(outer_slice_view.index.get().is_null());
    let nested = arena_detach_active(root_ptr, prev_nested);
    arena_release_child(root_ptr, nested);

    // Release child arena, then re-enter and overwrite its warm chunk memory with junk bytes.
    let child = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, child);
    let prev_poison = arena_enter_child(root_ptr);
    let poison_buf = arena_ref(root_ptr).alloc_raw(32 * 1024, 16);
    unsafe { std::ptr::write_bytes(poison_buf, 0xAA, 32 * 1024) };
    let poison_child = arena_detach_active(root_ptr, prev_poison);
    arena_release_child(root_ptr, poison_child);

    // Parent must still be unindexed and yield exact results from root.
    assert!(parent_view.index.get().is_null());
    for pos in probes {
        assert_char_at(root_ptr, parent, &expected, pos);
    }
    let root_slice = unsafe { __faber_clif_v1_text_slice(root_ptr, parent, 1050, 3050) };
    let want_root_slice: String = expected[1050..3050].iter().collect();
    assert_eq!(
        unsafe { text_bytes(root_slice) },
        want_root_slice.as_bytes()
    );
    let root_tail = unsafe { __faber_clif_v1_text_slice_from(root_ptr, parent, 2000) };
    let want_root_tail: String = expected[2000..].iter().collect();
    assert_eq!(unsafe { text_bytes(root_tail) }, want_root_tail.as_bytes());

    // Now root owns parent's lazy ChunkIndex, and subsequent child scopes may reuse it safely.
    let root_index = parent_view.index.get();
    assert!(!root_index.is_null());
    assert!(root.owns_ptr(root_index.cast::<u8>()));

    let prev_reuse = arena_enter_child(root_ptr);
    for pos in probes {
        assert_char_at(root_ptr, parent, &expected, pos);
    }
    assert_eq!(parent_view.index.get(), root_index);
    let reuse_child = arena_detach_active(root_ptr, prev_reuse);
    arena_release_child(root_ptr, reuse_child);
}

#[test]
fn large_rodata_literal_inside_child_caches_only_in_child_text_meta() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let source = make_long_multichunk_text();
    let expected: Vec<char> = source.chars().collect();
    let raw = source.as_bytes();
    let mut inline_buf = vec![0_u64; 1 + raw.len().div_ceil(8)];
    inline_buf[0] = raw.len() as u64;
    unsafe {
        std::ptr::copy_nonoverlapping(
            raw.as_ptr(),
            inline_buf.as_mut_ptr().cast::<u8>().add(8),
            raw.len(),
        );
    }
    let rodata = inline_buf.as_ptr().cast::<u8>();

    let prev = arena_enter_child(root_ptr);
    assert_eq!(unsafe { __faber_clif_v1_text_len(root_ptr, rodata) }, 4500);
    assert_char_at(root_ptr, rodata, &expected, 2500);
    let child_view_ptr = arena_ref(root_ptr)
        .text_meta
        .borrow()
        .get(&(rodata as usize))
        .copied()
        .expect("child caches rodata TextView");
    assert!(arena_ref(root_ptr).owns_ptr(child_view_ptr.cast::<u8>()));
    let child_idx = unsafe { &*child_view_ptr }.index.get();
    assert!(!child_idx.is_null());
    assert!(arena_ref(root_ptr).owns_ptr(child_idx.cast::<u8>()));
    assert!(root.text_meta.borrow().is_empty());
    let child = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, child);

    // After child reset and poison, root builds its own clean TextView and ChunkIndex.
    let prev_poison = arena_enter_child(root_ptr);
    let poison_buf = arena_ref(root_ptr).alloc_raw(32 * 1024, 16);
    unsafe { std::ptr::write_bytes(poison_buf, 0xCC, 32 * 1024) };
    let poison_child = arena_detach_active(root_ptr, prev_poison);
    arena_release_child(root_ptr, poison_child);

    assert_char_at(root_ptr, rodata, &expected, 2500);
    let root_view_ptr = root
        .text_meta
        .borrow()
        .get(&(rodata as usize))
        .copied()
        .expect("root caches its own rodata TextView");
    assert!(root.owns_ptr(root_view_ptr.cast::<u8>()));
    assert!(root.owns_ptr(unsafe { &*root_view_ptr }.index.get().cast::<u8>()));
}
