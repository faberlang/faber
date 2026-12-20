//! Cross-arena value promotion from a detached child arena into its parent.
//!
//! When an `arena` function exits (normal return `→ R` or recoverable error
//! channel `⇥ E`), `root.active` is first restored to the parent arena via
//! `arena_detach_active` while the child arena remains live. [`promote_to_arena`]
//! then copies any child-owned value graph into the parent arena while leaving
//! scalars, root-owned handles, rodata literals, and parent-owned subgraphs
//! untouched in O(1) via [`Arena::owns_ptr`].

use std::collections::HashMap;

use radix_runtime_contract::clif_shapes::FaberClifRecordField;

use crate::arena::{Arena, ArenaBuf, ArenaPointer};
use crate::list::{List, list_ref};
use crate::map::{Map, rebase_map_entries};
use crate::packed_byte_list::{PackedByteList, packed_new_from, packed_ref};
use crate::tensor::{self, Cells, DenseKind};
use crate::text::{text_bytes, text_new};
use crate::values::{
    Matrix, Present, Record, TAG_BOOL, TAG_CHAR, TAG_COMPLEX, TAG_DEC, TAG_FLOAT, TAG_FLOAT32,
    TAG_FUNCTION_CODE, TAG_INF, TAG_INS, TAG_INT, TAG_LEDGER, TAG_LIST, TAG_MAP, TAG_MATCH,
    TAG_MATRIX, TAG_OPT, TAG_PACKED_BYTES, TAG_PAGES, TAG_REGEX, TAG_STRUCT, TAG_TENSOR,
    TAG_TENSOR_VALUE, TAG_TEXT, TAG_TUPLE, TAG_U64, TAG_UNIT, TAG_WIDE_BITS, TAG_WIDE_INT,
    is_bits_tag,
};
use crate::wide_limbs::{
    __faber_clif_v1_wide_limbs_box, alloc_present_wide, append_to_storage, rebase_wide_ptr,
    wide_handle_words,
};
use crate::{complex, dec, exact_trap, inf, ins, pages};

type PromoMemo = HashMap<(i32, usize), i64>;

/// Tags that carry immediate scalars requiring no copy or scan.
#[inline]
const fn is_pass_through_tag(tag: i32) -> bool {
    matches!(
        tag,
        TAG_INT | TAG_U64 | TAG_FLOAT | TAG_FLOAT32 | TAG_BOOL | TAG_UNIT
    ) || is_bits_tag(tag)
}

#[inline]
const fn is_wide_tag(tag: i32) -> bool {
    tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS
}

#[inline]
const fn is_promotable_ptr_tag(tag: i32) -> bool {
    matches!(
        tag,
        TAG_TEXT
            | TAG_CHAR
            | TAG_STRUCT
            | TAG_LIST
            | TAG_PACKED_BYTES
            | TAG_TUPLE
            | TAG_TENSOR_VALUE
            | TAG_MAP
            | TAG_LEDGER
            | TAG_OPT
            | TAG_MATRIX
            | TAG_DEC
            | TAG_COMPLEX
            | TAG_INS
            | TAG_INF
            | TAG_PAGES
            | TAG_WIDE_INT
            | TAG_WIDE_BITS
    )
}

/// Promote `(tag, bits)` out of detached `child` into `root`'s active (parent) arena.
///
/// Assumes `root.active` has already been restored to the parent arena via
/// [`crate::arena::arena_detach_active`] while `child` is still live. Fails
/// closed via [`exact_trap`] on non-promotable or unknown tags.
pub(crate) fn promote_to_arena(
    root: *const Arena,
    child: *const Arena,
    tag: i32,
    bits: i64,
) -> i64 {
    try_promote_to_arena(root, child, tag, bits).unwrap_or_else(|bad_tag| {
        exact_trap(&format!(
            "cannot promote non-promotable value tag {bad_tag} out of child arena"
        ))
    })
}

/// Fallible core of [`promote_to_arena`], returning `Err(tag)` for any tag that
/// must trap rather than cross an arena boundary.
pub(crate) fn try_promote_to_arena(
    root: *const Arena,
    child: *const Arena,
    tag: i32,
    bits: i64,
) -> Result<i64, i32> {
    if is_pass_through_tag(tag) {
        return Ok(bits);
    }
    if tag == TAG_TENSOR {
        if child.is_null() || bits == 0 {
            return Ok(bits);
        }
        // SAFETY: caller guarantees `root` and detached `child` are live single-threaded arenas.
        let child_arena = unsafe { &*child };
        debug_assert_ne!(
            unsafe { &*root }.active_arena() as *const Arena,
            child,
            "child arena must be detached before promotion"
        );
        let mut memo = PromoMemo::new();
        return promote_tensor(root, child_arena, bits, &mut memo);
    }
    if !is_promotable_ptr_tag(tag) {
        return Err(tag);
    }
    if child.is_null() || bits == 0 {
        return Ok(bits);
    }
    // SAFETY: caller guarantees `root` and detached `child` are live single-threaded arenas.
    let child_arena = unsafe { &*child };
    debug_assert_ne!(
        unsafe { &*root }.active_arena() as *const Arena,
        child,
        "child arena must be detached before promotion"
    );
    // O(1) fast path: skip static rodata literals and parent-owned subgraphs.
    if !child_arena.owns_ptr(bits as *const u8) {
        return Ok(bits);
    }
    let mut memo = PromoMemo::new();
    promote_memo(root, child_arena, tag, bits, &mut memo)
}

fn promote_memo(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    match tag {
        TAG_INT | TAG_U64 | TAG_FLOAT | TAG_FLOAT32 | TAG_BOOL | TAG_UNIT => Ok(bits),
        t if is_bits_tag(t) => Ok(bits),
        TAG_TENSOR => promote_tensor(root, child, bits, memo),
        TAG_TEXT | TAG_CHAR => Ok(promote_text_bits(root, child, tag, bits, memo)),
        TAG_STRUCT => promote_record(root, child, tag, bits, memo),
        TAG_LIST | TAG_TUPLE | TAG_TENSOR_VALUE => promote_list(root, child, tag, bits, memo),
        TAG_PACKED_BYTES => Ok(promote_leaf(child, tag, bits, memo, |src| {
            let packed = unsafe { packed_ref(src.cast::<PackedByteList>()) };
            packed_new_from(root, packed.items.as_slice()) as i64
        })),
        TAG_MAP | TAG_LEDGER => promote_map(root, child, tag, bits, memo),
        TAG_OPT => promote_opt(root, child, tag, bits, memo),
        TAG_MATRIX => promote_matrix(root, child, tag, bits, memo),
        TAG_DEC => Ok(promote_leaf(child, tag, bits, memo, |src| unsafe {
            dec::clone_into(root, src) as i64
        })),
        TAG_COMPLEX => Ok(promote_leaf(child, tag, bits, memo, |src| unsafe {
            complex::clone_into(root, src) as i64
        })),
        TAG_INS => Ok(promote_leaf(child, tag, bits, memo, |src| unsafe {
            ins::clone_into(root, src) as i64
        })),
        TAG_INF => Ok(promote_leaf(child, tag, bits, memo, |src| {
            inf::make(root, unsafe { inf::magnus(src) }.clone()) as i64
        })),
        TAG_PAGES => Ok(promote_leaf(child, tag, bits, memo, |src| {
            pages::__faber_clif_v1_pages_clone(root, src) as i64
        })),
        TAG_WIDE_INT | TAG_WIDE_BITS => Ok(promote_leaf(child, tag, bits, memo, |src| unsafe {
            __faber_clif_v1_wide_limbs_box(root, src) as i64
        })),
        // Non-promotable runtime handles fail closed as defense-in-depth.
        TAG_MATCH | TAG_REGEX | TAG_FUNCTION_CODE => Err(tag),
        other => Err(other),
    }
}

#[inline]
fn promote_leaf(
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
    clone_fn: impl FnOnce(*const u8) -> i64,
) -> i64 {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return bits;
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return copied;
    }
    let copied = clone_fn(ptr);
    memo.insert(key, copied);
    copied
}

fn promote_text_bits(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> i64 {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return bits;
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return copied;
    }
    // SAFETY: `ptr` is a live child-owned text handle (inline or `TextView` slice).
    let bytes = unsafe { text_bytes(ptr) };
    let copied = text_new(root, bytes) as i64;
    memo.insert(key, copied);
    copied
}

#[inline]
fn promote_text_ptr(
    root: *const Arena,
    child: &Arena,
    ptr: *const u8,
    memo: &mut PromoMemo,
) -> *const u8 {
    promote_text_bits(root, child, TAG_TEXT, ptr as i64, memo) as *const u8
}

fn promote_record(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return Ok(bits);
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return Ok(copied);
    }
    // SAFETY: `ptr` is a live child-owned `Record`.
    let source = unsafe { &*(bits as *const Record) };
    // Pre-allocate destination shell before recursing so self-referential cycles
    // and DAG sharing resolve to this exact parent address.
    let dest = root.put(Record {
        fields: ArenaBuf::new(),
        display_order: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
        name: std::ptr::null(),
        variant: source.variant,
    });
    memo.insert(key, dest as i64);

    let name = promote_text_ptr(root, child, source.name, memo);
    let mut wide_words = 0_usize;
    for field in source.fields.as_slice() {
        if field.initialized != 0 && is_wide_tag(field.tag) {
            wide_words += unsafe { wide_handle_words(field.bits as *const u8) };
        }
    }
    let mut wide_storage = if wide_words > 0 {
        ArenaBuf::with_capacity(root, wide_words)
    } else {
        ArenaBuf::new()
    };
    let mut fields: ArenaBuf<FaberClifRecordField> =
        ArenaBuf::with_capacity(root, source.fields.len());
    for field in source.fields.as_slice() {
        let field_name = promote_text_ptr(root, child, field.name, memo);
        let field_bits = if field.initialized == 0 {
            field.bits
        } else if is_wide_tag(field.tag) {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(root, &mut wide_storage, field.bits as *const u8, 0) };
            if let Some(rebase) = rebased {
                for existing in fields.as_mut_slice() {
                    if existing.initialized != 0 && is_wide_tag(existing.tag) {
                        rebase_wide_ptr(&mut existing.bits, rebase);
                    }
                }
            }
            slot_ptr as i64
        } else {
            promote_memo(root, child, field.tag, field.bits, memo)?
        };
        fields.push(
            root,
            FaberClifRecordField {
                name: field_name,
                tag: field.tag,
                initialized: field.initialized,
                bits: field_bits,
            },
        );
    }
    let display_order = ArenaBuf::from_slice(root, source.display_order.as_slice());
    // SAFETY: `dest` is exclusively owned in the parent arena.
    unsafe {
        (*dest).fields = fields;
        (*dest).display_order = display_order;
        (*dest).wide_storage = wide_storage;
        (*dest).name = name;
    }
    Ok(dest as i64)
}

fn promote_list(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return Ok(bits);
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return Ok(copied);
    }
    // SAFETY: `ptr` is a live child-owned `List`.
    let source = unsafe { list_ref(bits as *const List) };
    let dest = root.put(List {
        items: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
    });
    memo.insert(key, dest as i64);

    let src = source.items.as_slice();
    if source.wide_storage.is_empty() && src.iter().all(|&(t, _)| is_pass_through_tag(t)) {
        // SAFETY: `dest` is exclusively owned in the parent arena.
        unsafe { (*dest).items = ArenaBuf::from_slice(root, src) };
        return Ok(dest as i64);
    }

    let mut wide_words = 0_usize;
    for &(item_tag, item_bits) in src {
        if is_wide_tag(item_tag) {
            wide_words += unsafe { wide_handle_words(item_bits as *const u8) };
        }
    }
    let mut wide_storage = if wide_words > 0 {
        ArenaBuf::with_capacity(root, wide_words)
    } else {
        ArenaBuf::new()
    };
    let mut items = ArenaBuf::with_capacity(root, src.len());
    for &(item_tag, item_bits) in src {
        let promoted_bits = if is_wide_tag(item_tag) {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(root, &mut wide_storage, item_bits as *const u8, 0) };
            if let Some(rebase) = rebased {
                for (existing_tag, existing_bits) in items.as_mut_slice() {
                    if is_wide_tag(*existing_tag) {
                        rebase_wide_ptr(existing_bits, rebase);
                    }
                }
            }
            slot_ptr as i64
        } else {
            promote_memo(root, child, item_tag, item_bits, memo)?
        };
        items.push(root, (item_tag, promoted_bits));
    }
    // SAFETY: `dest` is exclusively owned in the parent arena.
    unsafe {
        (*dest).items = items;
        (*dest).wide_storage = wide_storage;
    }
    Ok(dest as i64)
}

fn promote_map(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return Ok(bits);
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return Ok(copied);
    }
    // SAFETY: `ptr` is a live child-owned `Map`.
    let source = unsafe { &*(bits as *const Map) };
    let dest = root.put(Map {
        set: source.set,
        ledger: source.ledger,
        entries: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    });
    memo.insert(key, dest as i64);

    let src = source.entries.as_slice();
    if source.wide_storage.is_empty()
        && src
            .iter()
            .all(|&(kt, _, vt, _)| is_pass_through_tag(kt) && is_pass_through_tag(vt))
    {
        // SAFETY: `dest` is exclusively owned in the parent arena.
        unsafe { (*dest).entries = ArenaBuf::from_slice(root, src) };
        return Ok(dest as i64);
    }

    let mut wide_words = 0_usize;
    for &(kt, kb, vt, vb) in src {
        if is_wide_tag(kt) {
            wide_words += unsafe { wide_handle_words(kb as *const u8) };
        }
        if is_wide_tag(vt) {
            wide_words += unsafe { wide_handle_words(vb as *const u8) };
        }
    }
    let mut wide_storage = if wide_words > 0 {
        ArenaBuf::with_capacity(root, wide_words)
    } else {
        ArenaBuf::new()
    };
    let mut entries = ArenaBuf::with_capacity(root, src.len());
    for &(kt, kb, vt, vb) in src {
        // Promote BOTH keys and values so text keys in maps/sets/ledgers never
        // dangle after child reset (fixing `duplicate_map`'s skipped `TAG_TEXT` keys).
        let mut stored_key = if is_wide_tag(kt) {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(root, &mut wide_storage, kb as *const u8, 0) };
            if let Some(rebase) = rebased {
                rebase_map_entries(entries.as_mut_slice(), rebase);
            }
            slot_ptr as i64
        } else {
            promote_memo(root, child, kt, kb, memo)?
        };
        let stored_val = if is_wide_tag(vt) {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(root, &mut wide_storage, vb as *const u8, 0) };
            if let Some(rebase) = rebased {
                rebase_map_entries(entries.as_mut_slice(), rebase);
                if is_wide_tag(kt) {
                    rebase_wide_ptr(&mut stored_key, rebase);
                }
            }
            slot_ptr as i64
        } else {
            promote_memo(root, child, vt, vb, memo)?
        };
        entries.push(root, (kt, stored_key, vt, stored_val));
    }
    // SAFETY: `dest` is exclusively owned in the parent arena.
    unsafe {
        (*dest).entries = entries;
        (*dest).wide_storage = wide_storage;
    }
    Ok(dest as i64)
}

fn promote_opt(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return Ok(bits);
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return Ok(copied);
    }
    // SAFETY: `ptr` is a live child-owned `Present`.
    let present = unsafe { &*(bits as *const Present) };
    if is_wide_tag(present.tag) {
        let copied =
            unsafe { alloc_present_wide(root, present.tag, present.bits as *const u8, 0) } as i64;
        memo.insert(key, copied);
        return Ok(copied);
    }
    let dest = root.put(Present {
        tag: present.tag,
        bits: 0,
    });
    memo.insert(key, dest as i64);
    let promoted_bits = promote_memo(root, child, present.tag, present.bits, memo)?;
    // SAFETY: `dest` is exclusively owned in the parent arena.
    unsafe { (*dest).bits = promoted_bits };
    Ok(dest as i64)
}

fn promote_matrix(
    root: *const Arena,
    child: &Arena,
    tag: i32,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    let ptr = bits as *const u8;
    if bits == 0 || !child.owns_ptr(ptr) {
        return Ok(bits);
    }
    let key = (tag, ptr as usize);
    if let Some(&copied) = memo.get(&key) {
        return Ok(copied);
    }
    // SAFETY: `ptr` is a live child-owned `Matrix`.
    let source = unsafe { &*(bits as *const Matrix) };
    let dest = root.put(Matrix {
        element_tag: source.element_tag,
        rows: source.rows,
        columns: source.columns,
        _pad: 0,
        cells: ArenaBuf::new(),
    });
    memo.insert(key, dest as i64);
    let cells = if is_pass_through_tag(source.element_tag) {
        ArenaBuf::from_slice(root, source.cells.as_slice())
    } else {
        let mut promoted = ArenaBuf::with_capacity(root, source.cells.len());
        for &cell_bits in source.cells.iter() {
            promoted.push(
                root,
                promote_memo(root, child, source.element_tag, cell_bits, memo)?,
            );
        }
        promoted
    };
    // SAFETY: `dest` is exclusively owned in the parent arena.
    unsafe { (*dest).cells = cells };
    Ok(dest as i64)
}

#[inline]
const fn dense_kind_value_tag(kind: DenseKind) -> Option<i32> {
    match kind {
        DenseKind::Text => Some(TAG_TEXT),
        DenseKind::Opt => Some(TAG_OPT),
        DenseKind::Cf32 | DenseKind::Cf64 => Some(TAG_COMPLEX),
        DenseKind::F32
        | DenseKind::F64
        | DenseKind::I32
        | DenseKind::I64
        | DenseKind::U8
        | DenseKind::U32
        | DenseKind::U64
        | DenseKind::Bool => None,
    }
}

/// Deep-promote pointer-bearing cells inside a root-owned tensor handle.
///
/// Scalar-only dense tensors, packed tensors, and unmapped handles return in O(1)
/// without allocating or inserting into `memo`. Pointer-bearing `Cells::Raw`
/// (`Text`, `Opt`, `Cf32`, `Cf64`) and any vector `lanes` cells owned by `child`
/// are promoted into `root`'s active (parent) arena in place, never holding a
/// `RefCell` borrow across recursive [`promote_memo`] calls.
fn promote_tensor(
    root: *const Arena,
    child: &Arena,
    bits: i64,
    memo: &mut PromoMemo,
) -> Result<i64, i32> {
    if bits == 0 {
        return Ok(0);
    }
    // SAFETY: `root` is a live single-threaded root arena.
    let Some((cells_rc, lanes_rc)) = (unsafe { tensor::promotable_storage(root, bits) }) else {
        return Ok(bits);
    };
    let key = (TAG_TENSOR, bits as usize);
    if memo.contains_key(&key) {
        return Ok(bits);
    }
    memo.insert(key, bits);

    let raw_info = {
        let cells = cells_rc.borrow();
        match &*cells {
            Cells::Raw(kind, values) => dense_kind_value_tag(*kind).map(|tag| (tag, values.len())),
            Cells::F32(..)
            | Cells::F64(..)
            | Cells::I32(..)
            | Cells::I64(..)
            | Cells::U8(..)
            | Cells::U32(..)
            | Cells::U64(..)
            | Cells::Bool(..) => None,
        }
    };
    if let Some((elem_tag, len)) = raw_info {
        for idx in 0..len {
            let cell_bits = match &*cells_rc.borrow() {
                Cells::Raw(_, values) => values[idx] as i64,
                _ => break,
            };
            if cell_bits == 0 || !child.owns_ptr(cell_bits as *const u8) {
                continue;
            }
            let promoted = promote_memo(root, child, elem_tag, cell_bits, memo)?;
            if promoted != cell_bits {
                if let Cells::Raw(_, values) = &mut *cells_rc.borrow_mut() {
                    values[idx] = promoted as u64;
                }
            }
        }
    }

    if let Some(lanes_rc) = lanes_rc {
        let outer_len = lanes_rc.borrow().len();
        for outer in 0..outer_len {
            let inner_len = lanes_rc.borrow()[outer].len();
            for inner in 0..inner_len {
                let (cell_tag, cell_bits) = lanes_rc.borrow()[outer][inner];
                if is_pass_through_tag(cell_tag) {
                    continue;
                }
                if cell_tag != TAG_TENSOR
                    && is_promotable_ptr_tag(cell_tag)
                    && (cell_bits == 0 || !child.owns_ptr(cell_bits as *const u8))
                {
                    continue;
                }
                let promoted = promote_memo(root, child, cell_tag, cell_bits, memo)?;
                if promoted != cell_bits {
                    lanes_rc.borrow_mut()[outer][inner].1 = promoted;
                }
            }
        }
    }

    Ok(bits)
}

#[cfg(test)]
#[path = "promote_test.rs"]
mod promote_test;
