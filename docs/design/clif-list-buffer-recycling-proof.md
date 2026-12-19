# CLIF List Backing-Buffer Recycling Proof

This note records the live-tree alias, provenance, and safety audit for GitHub
issue #236 (part of Epic #225, unblocked by #234). It proves which displaced
list backing buffers can be safely recycled on growth within their owning CLIF
`Arena` without changing language semantics, `FaberClifListHeader`, or the
public ABI. **No recycling is implemented in this step**; downstream issue #237
consumes the eligibility predicate and provenance contract below.

## Scope

Audited paths in the live tree:

- `runtime/clif/src/list.rs` (`List`, `ByteView`, `ByteListCarrier`, all list
  constructors, mutators, cell-address helpers, reads, views, sorts, reductions)
- `runtime/clif/src/arena.rs` (`Arena`, `ArenaBuf<T>`, `alloc_raw`,
  `reserve_exact`, `extend_from_slice`, `text_char_lists`)
- `runtime/clif/src/arena_region.rs` (`Region`, `RegionAllocator`)
- `runtime/clif/src/wide_limbs.rs` (`append_to_storage`, `rebase_wide_ptr`,
  `try_overwrite_in_place`)
- `runtime/clif/src/{lib,values,dynamic,numeric,sermo,text,tensor,map,pages,bits_words,complex,dec,inf,interval,regex_rt}.rs`
- `crates/radix-runtime-contract/src/clif_shapes.rs` (`FaberClifListHeader`,
  `FaberClifListCell`)
- `crates/radix-mir-clif/src/lower/collections/{projection,list,aggregate,byte_ref}.rs`,
  `crates/radix-mir-clif/src/lower/{place,call,closure,wide_limbs/mod}.rs`, and
  `crates/radix-mir-clif/src/abi.rs`
- `crates/radix-mir-lower/src/lower/{collection_higher_order,list_mutation,runtime}.rs`
  and `crates/radix-mir-lower/src/lower/control/*.rs`
- `crates/faber/src/package/{clif_device_cells,clif_host}.rs`

**Narrowed target class:** ordinary owned, non-wide integer lists (`TAG_INT` or
`TAG_U64` cells only, empty `wide_storage`) whose `List` header and backing
buffer are allocated in, and grown against, the same owning `Arena`.

## Representation

`List` (`runtime/clif/src/list.rs:31-34`) is a `#[repr(C)]` header pinned to
`FaberClifListHeader` (48 bytes on 64-bit hosts):

```rust
#[repr(C)]
pub struct List {
    pub(crate) items: ArenaBuf<(i32, i64)>, // offset 0: { items, length, capacity }
    pub(crate) wide_storage: ArenaBuf<u64>, // offset 24: { items, length, capacity }
}
```

Each cell is `(i32, i64)`, pinned to `FaberClifListCell` (16 bytes, alignment 8,
`tag` at offset 0, `bits` at offset 8). `ArenaBuf<T>`
(`runtime/clif/src/arena.rs:632-636`) stores only `{ items, length, capacity }`:
it has **no** owning `Arena` pointer, **no** allocator tag, and **no**
provenance bits.

The CLIF runtime is single-threaded (`runtime/clif/src/arena.rs:140-141`,
`runtime/clif/src/lib.rs:14-16`), and the root `Arena` stays live for the
duration of the run.

## Header Aliases vs. Backing-Buffer Pointers

The proof separates two distinct pointer classes:

1. **List-header aliases (`*mut List` / `*const List`) — safe across backing
   replacement.** A `List` header is placed once by `arena.put(List { ... })`
   and never moves for the arena's lifetime. Unbounded `lista<int>` bindings
   share this stable header (`docs/design/allocation-and-memory-lifecycle.md`).
   When growth replaces `header.items`, every header-mediated reader or writer
   observes the new backing buffer on its next dereference.
2. **Backing-buffer pointers (`*mut (i32, i64)`, `&[(i32, i64)]`, `*mut i64`) —
   unsafe if live across `reserve`.** Recycling and overwriting a displaced
   buffer turns any surviving backing pointer into a use-after-free / aliasing
   violation (rather than merely reading stale pre-growth bytes).

## Complete Audit of Live Backing-Pointer Surfaces

| Surface | Location | What it holds | Live across `reserve`? | Verdict |
| --- | --- | --- | --- | --- |
| Generated inline list loads/stores (`inline_list_get`, `inline_list_get_unchecked`, `inline_list_set`, `inline_list_set_unchecked`) | `crates/radix-mir-clif/src/lower/collections/projection.rs:474-645`, `lower/place.rs:126-138` | `list_cell_address` loads `header.items` with `MemFlagsData::new()` and computes `items + (index << 4)` | **No.** All four callers perform one immediate load/store and discard `items` and `cell`; no call intervenes between loading `len`/`items` and accessing `cell`, and neither pointer is stored in a Cranelift `Variable` or block param. Default `MemFlagsData::new()` prevents hoisting across calls. | Safe (subject to codegen invariant below) |
| Exported raw cell-address symbols (`__faber_clif_v1_list_{i64,f64,bool}_cell`) | `runtime/clif/src/list.rs:796-862`, `radix-mir-clif/src/abi.rs:758-778`, `runtime/clif/src/symbols.rs:104,111,115` | Returns `*mut i64` directly into `list.items` | **Hazard if held by FFI/embedder.** Not emitted by `radix-mir-clif` codegen today (replaced by inline loads/stores), but exported as `#[unsafe(no_mangle)]` ABI symbols. Their contract already requires reacquiring after any growth. | **Disqualify** on call (remove from live pool set) |
| `ByteView` & `ByteListCarrier` | `runtime/clif/src/list.rs:78-111, 238-269` | Stores `source: *const u8` (the `*const List` **header**), `start`, `len`. `view()` yields `&'a [(i32, i64)]` for one synchronous call | Header survives structurally, and current consumers drop the slice before returning without mutating `source`. However, `ByteView`'s safety contract requires the backing list to remain immutable while viewed. | **Excluded** (byte lists use `TAG_BITS`, and calling `byte_view` / `byte_list_view` disqualifies the buffer defensively) |
| Self-extend in runtime (`__faber_clif_v1_list_extend`) | `runtime/clif/src/list.rs:726-756` | Snapshots `list_ref(source).items.as_slice().to_vec()` **before** taking `list_mut(list)` and calling `extend_from_slice` | **No.** The source slice borrow ends before `dest` is borrowed mutably or reserved. | Safe |
| Self-extend in MIR (`lower_extende`) | `crates/radix-mir-lower/src/lower/collection_higher_order.rs:497-625` | Snapshots `length` once; loops `index = 0..length`, reading `source[index]` via `MirProjection::Index` and appending via `LIST_PUSH` | **No.** Each iteration reloads `header.items` through the header. | Safe |
| Self-append (`xs.append(xs[0])`) | `crates/radix-mir-clif/src/lower/collections/list.rs:271-286` | Evaluates `item` to scalar `bits` before calling `LIST_PUSH` | **No.** Read completes before `reserve`. | Safe |
| `ArenaBuf::extend_from_slice` | `runtime/clif/src/arena.rs:791-807` | Takes `&mut self` and `items: &[T]` | Disjoint by Rust aliasing rules; only called with a disjoint heap `Vec` copy in `list_extend`. | Safe (when caller guarantees disjointness) |
| Higher-order callbacks (`map`, `filter`, `reduce`, `scan`, `all`, `any`, `find`, `position`, `sort_by`) | `crates/radix-mir-lower/src/lower/collection_higher_order.rs:98-1525` | Lowered to MIR loops invoking `call_callback_callee`. No runtime helper in `list.rs` calls a Faber closure while holding `&list.items`. In `lower_transform_over` (lines 922-965), `filter` keeps `item` as an indexed `MirPlace`, re-reading through `header.items` after the callback returns. `lower_sort_by_key` (lines 1059-1125) builds a fresh key list before calling pure `LIST_SORTED_BY_KEYS`. | **No.** Header is re-dereferenced on every read after a callback returns. | Safe |
| `for` loops & reductions over lists | `crates/radix-mir-lower/src/lower/control/*.rs` | Index via `MirProjection::Index` (`inline_list_get` / `inline_list_get_unchecked`) | **No.** Each iteration reloads `header.items` fresh. | Safe |
| `wide_storage` & wide elements | `runtime/clif/src/list.rs:33, 699-718, 918-950`, `runtime/clif/src/wide_limbs.rs:180-212` | Raw pointers into `wide_storage` stored as `bits` inside `items`; `rebase_wide_ptr` only patches the owning list's `items` slice | **Hazard.** Copied wide pointers can outlive `wide_storage` reallocation, and `wide_storage` uses `ArenaBuf<u64>`, not `List::items`. | **Excluded** |
| `sermo.rs::list_elements` | `runtime/clif/src/sermo.rs:874-877` | Returns `&'static [(i32, i64)]` directly into `list.items` | **Fragile lifetime.** All current callers (`sermo.rs:621, 648, 683, 715, 763, 795, 1764`) consume the slice synchronously without growing the source list (`1764-1776` allocates a new list via `list_new_from`). | Safe today; callers must never grow the source list while holding the slice |
| Host / device / tensor bridges | `runtime/clif/src/tensor.rs:2183-2205, 3602-3692`, `crates/faber/src/package/clif_device_cells.rs:44-60`, `crates/faber/src/package/clif_host.rs:66-69`, `runtime/clif/src/text.rs:702-720` | `index_list`/`cells_of`/`shared_list_cells`/`text_join_list` copy into a `Vec` synchronously; `clif_device_cells::list_cell_iter` reads via `__faber_clif_v1_list_{len,tag,get}` per index. Tensors live in `Arena::tensor_region` (`RegionAllocator`), completely separate from `ArenaBuf`. | **No.** No backing pointer retained across growth. | Safe (never mix with `tensor_region`) |
| Pure runtime list ops (`len`, `get`, `tag`, `set`, `eq`, `contains`, `compare`, `sum_*`, `slice`, `window`, `range`, `reversed`, `sorted`, `topk`, `argsort`, `sorted_by_keys`, `to_set`, `retag`, `decode`, `extremum`, `arg_extremum`, `print_list`, `print_tuple`, `text_from_list`, `remove_first`, `remove_last`, `reverse_in_place`, `list_appended`) | `runtime/clif/src/list.rs` | Take `*const List` / `*mut List`; read/mutate synchronously and never invoke user callbacks or return backing pointers. Ops that allocate create *new* lists without mutating the source. | **No.** | Safe |
| `list_append_encoded_bytes` | `runtime/clif/src/numeric.rs:611-631` | Pushes `TAG_BITS` bytes via `list_mut(list).items.push` | Byte list (`TAG_BITS`), not integer list. | **Excluded** (and does not go through eligible integer path) |
| Non-list `ArenaBuf<T>` owners | `runtime/clif/src/map.rs` (`entries`, `wide_storage`, `slots`), `runtime/clif/src/values.rs` (`Record::fields`, `display_order`, `wide_storage`, `Matrix::cells`) | Share the `ArenaBuf<T>` type with `List::items` | Recycling inside generic `ArenaBuf::reserve_exact` would affect unrelated containers and `wide_storage`. | **Excluded** (do not recycle in generic `ArenaBuf`) |
| Internal list-backed carriers | `radix-mir-clif/src/lower/closure.rs:196` (closures), `construct_tuple` (tuples), `SharedCell`, vectors, intervals, `Arena::text_char_lists` (`text.rs:954-979`), `entry_args` (`lib.rs:338-344`) | Stored in `List` headers at runtime with non-integer tags or fixed arity | Distinguished by tags or lack of pool provenance; `text_char_lists` caches immutable `TAG_TEXT` lists and `entry_args` holds `TAG_TEXT`. | **Excluded** (tags fail the integer check) |

## Allocator Provenance Findings (`arena.rs` & `arena_region.rs`)

Current `Arena` and `ArenaBuf` do **not** have enough provenance metadata to
recycle an arbitrary displaced `ArenaBuf<(i32, i64)>` safely:

1. **Empty buffer is dangling, not arena-owned:** `ArenaBuf::new()`
   (`arena.rs:640-646`) sets `items = NonNull::dangling().as_ptr()` and
   `capacity = 0`.
2. **No per-allocation block header or size record:** `Arena::alloc_raw`
   (`arena.rs:320-362`) bump-allocates from 64 KiB–4 MiB chunks with no metadata
   recording allocated byte length or owning `Arena`.
3. **Exact-sized non-power-of-two buffers exist:** `list_new_from`
   (`list.rs:584`), `__faber_clif_v1_list_with_capacity` (`list.rs:653`),
   `ByteListView::slice` (`list.rs:339`), `list_from_tag_and_values`
   (`list.rs:1051`), and `duplicate_list` (`values.rs:353, 367`) allocate
   `capacity * 16` bytes for arbitrary non-power-of-two `capacity`. Pushing an
   exact-sized 3-element (48-byte) buffer into a 64-byte power-of-two free list
   would cause out-of-bounds memory corruption on reuse.
4. **Alignment mismatch with `RegionAllocator`:** `List::items` calls
   `alloc_raw(capacity * 16, align_of::<(i32, i64)>())` with **alignment 8**.
   `arena_region.rs::RegionAllocator` requires power-of-two block sizes aligned
   to the block size itself (`align == block_size`). `List::items` buffers must
   **never** be returned to `Arena::tensor_region`.
5. **No owning-arena identity:** `arena.rs:8-10` anticipates future child
   `arena` regions passing a different `*const Arena` down the hidden first
   argument. Because `List` does not store its owning `Arena`, returning a
   buffer allocated in `arena_a` to `arena_b`'s free list during
   `reserve(arena_b, ...)` would cause cross-arena use-after-free.
6. **Generic `ArenaBuf` sharing:** `Map`, `Record`, `Matrix`, and
   `wide_storage` all use `ArenaBuf<T>`, so recycling must be hooked on the
   `List::items` growth path in `list.rs`, never inside generic
   `ArenaBuf::reserve_exact`.

## Explicitly Excluded Cases

A displaced list backing buffer is **never** recycled when any of the following
holds:

- `old_capacity == 0` (dangling empty pointer, no allocation exists).
- Non-empty `wide_storage` (`wide_storage.capacity > 0 || wide_storage.length > 0`).
- Any live cell or incoming pushed/extended cell has a tag other than `TAG_INT`
  or `TAG_U64` (excludes floats, bools, `TAG_BITS` byte lists, `TAG_TEXT`,
  `TAG_WIDE_INT`, `TAG_WIDE_BITS`, `TAG_LIST`, `TAG_TUPLE`, `TAG_STRUCT`,
  `TAG_OPT`, `TAG_MAP`, `TAG_LEDGER`, `TAG_TENSOR`, `TAG_MATRIX`, `TAG_INF`,
  `TAG_DEC`, `TAG_INS`, `TAG_COMPLEX`, `TAG_REGEX`, `TAG_MATCH`,
  `TAG_FUNCTION_CODE`, `TAG_UNIT`).
- Any buffer whose exact provenance is not confirmed in the current `arena`'s
  dedicated list-item pool (excludes `alloc_raw` exact-sized buffers from
  `list_new_from`, `list_with_capacity`, `slice`, `duplicate_list`,
  `list_from_tag_and_values`, buffers from a different `Arena`, and anything
  from `tensor_region`).
- Non-power-of-two capacity or capacity outside the pool's class bounds
  (e.g., `cap < 4` or above the pool's max class ceiling).
- Any list buffer tainted by `__faber_clif_v1_list_{i64,f64,bool}_cell`,
  `__faber_clif_v1_byte_view`, or `__faber_clif_v1_byte_list_view` (defensive
  disqualification against callers holding raw backing pointers or relying on
  `ByteView` immutability).
- Non-list `ArenaBuf<T>` buffers (`Map`, `Record`, `Matrix`, `wide_storage`).
- The list's **final live buffer** (only *displaced* buffers returned by
  growth are recycled; live final buffers remain in `list.items` until `Arena`
  drop, and #237 reports final-buffer retention separately).

## Eligibility Predicate & Allocator Provenance Contract for #237

A displaced `List::items` buffer `(old_ptr, old_cap)` may be recycled on growth
inside `arena` **if and only if** all of the following hold at the growth site
(`__faber_clif_v1_list_push` or `__faber_clif_v1_list_extend`, after `source`
is already copied into a disjoint buffer in `list_extend`):

1. **Ordinary non-wide list:**
   `list.wide_storage.length == 0 && list.wide_storage.capacity == 0`.
2. **Integer-only elements (existing and incoming):**
   Every existing cell in `list.items[..length]` has tag `TAG_INT` or `TAG_U64`,
   **and** every incoming cell being appended/extended has tag `TAG_INT` or
   `TAG_U64`. (Checking existing tags during the growth copy loop adds zero
   work to non-growing pushes and guarantees soundness even though
   `__faber_clif_v1_list_new` is untyped at runtime.)
3. **Same-arena dedicated-pool provenance (exact capacity match):**
   `old_cap > 0`, `old_cap` is a power of two in the pool's class range
   `4 << class` (matching `ArenaBuf::grow`'s `0 -> 4 -> 8 -> 16 -> ...`
   sequence, with byte size `old_cap * 16` and alignment `>= 8`), **and**
   `(old_ptr, old_cap)` was issued by **this exact `arena`'s** dedicated
   list-item pool and has not been invalidated/removed (by prior recycling,
   disqualification, or allocation in another `Arena`).
4. **No tainted backing exposure:**
   `old_ptr` was not disqualified by `__faber_clif_v1_list_{i64,f64,bool}_cell`,
   `__faber_clif_v1_byte_view`, or `__faber_clif_v1_byte_list_view`.
5. **Single-step replacement before release:**
   Inside the single-threaded runtime with no intervening callbacks, FFI calls,
   or mutations of `list`:
   1. Obtain `fresh` of capacity `new_cap` (popped from `arena`'s list-item
      free list for `new_cap`'s class if available, else allocated via
      `arena.alloc_raw(new_cap * 16, LIST_ITEMS_ALIGN)` with
      `LIST_ITEMS_ALIGN = 16` or `8` matching the pool invariant).
   2. Copy `list.items[..length]` into `fresh[..length]` via
      `copy_nonoverlapping` (disjoint because `old_ptr` is not yet on the free
      list).
   3. Update the stable `List` header: `list.items = fresh` (setting `items`,
      `length`, and `capacity`).
   4. Consume the provenance entry for `old_ptr` and push `old_ptr` onto
      `arena`'s list-item free list for `old_cap`'s class **only if** steps
      (1)–(4) all passed. If any check failed, consume (remove) any provenance
      entry for `old_ptr` without pushing it to the free list, and do not
      register `fresh` as recyclable.

### Recommended Zero-ABI-Change Implementation Shape for #237

Keep `FaberClifListHeader` (48 bytes) and `FaberClifListCell` (16 bytes)
completely unchanged — do **not** steal bits from `capacity` or
`wide_capacity`, because `list_test.rs:26,30` asserts exact equality with
`ArenaBuf` fields and `FaberClifListHeader` is part of the runtime contract.

Store the pool state directly on `Arena` (which is opaque to generated code
except `call_depth` at offset 0):

- `list_buf_free: UnsafeCell<[*mut u8; LIST_BUF_CLASSES]>` — intrusive
  singly-linked free lists, one per power-of-two element capacity
  `cap = 4 << class` (byte size `cap * 16`, alignment `>= size_of::<*mut u8>()`
  and `>= align_of::<(i32, i64)>()`, minimum 8 bytes, recommended 16 bytes to
  match `CHUNK_ALIGN`). Separate from `Arena::tensor_region`.
- `list_buf_live: RefCell<HashMap<usize, usize>>` — maps `ptr -> exact_elem_cap`
  for live buffers issued by **this** `Arena`'s pool.
  - Touched **only** on growth / disqualification (logarithmically many times
    per growing list, never on inline reads, inline writes, or non-growing
    pushes).
  - `remove(&(old_ptr as usize))` atomically verifies same-arena provenance,
    prevents double-free, and checks `recorded_cap == old_cap`.
  - Disqualification hooks on `list_{i64,f64,bool}_cell`, `byte_view`, and
    `byte_list_view` call `remove(&(items as usize))` (O(1) on cold/excluded
    paths).
- **Size-class bound:** Cap recyclable classes at a bounded ceiling (e.g.
  `cap <= LIST_CAPACITY_HINT_MAX` or `cap * 16 <= CHUNK_DATA_MAX`) so giant
  one-off allocations do not sit in a permanent free list.
- **Note on final-buffer tracking:** For workloads where thousands of lists
  escape without further growth, `list_buf_live` retains one map entry per live
  recyclable final buffer until `Arena` drop. #237 should measure and report
  both displaced-buffer reuse and final-buffer retention separately.

## Invariants That Must Remain True

If any future compiler or runtime change violates one of these, recycling must
be re-audited before keeping it enabled:

1. **Inline codegen never caches `header.items` or `cell` across a call.**
   Every `inline_list_{get,set}[_unchecked]` in
   `crates/radix-mir-clif/src/lower/collections/projection.rs` loads
   `header.items` immediately before its single cell access with default
   non-readonly memory flags.
2. **No runtime helper invokes a user callback while holding a slice borrow of
   `List::items`.**
3. **`__faber_clif_v1_list_extend` copies `source` before mutating `dest`.**
4. **`sermo.rs::list_elements` callers never grow the source list while holding
   the returned slice.**
5. **No `List::items` buffer is ever passed to `Arena::tensor_region` or vice
   versa.**
6. **Single-threaded execution per `Arena`** (no concurrent mutation during
   `reserve`).

## Regression Coverage

- `runtime/clif/src/list_recycle_proof_test.rs`:
  - Header-alias mutation and growth across `0 -> 4 -> 8 -> 16 -> 32` (with
    `TAG_INT` and `TAG_U64` edge bits).
  - Self-extend (`__faber_clif_v1_list_extend(arena, list, list)`) crossing
    multiple growth boundaries.
  - `ByteView` header-mediated survival across growth (noting immutability
    exclusion).
  - Raw cell pointer displacement from `__faber_clif_v1_list_i64_cell` after
    growth.
  - Exact-sized non-power-of-two `list_new_from` capacity (`3` elements / 48 B)
    and separate `wide_storage` allocation check.
  - Cross-arena growth isolation (`arena_a` -> `arena_b`).
- `crates/faber/tests/clif_list_growth_alias_test.rs`:
  - CLIF JIT end-to-end mutation through list-header aliases across multiple
    growths.
  - CLIF JIT self-extend (`xs.extend(xs)`) and read-while-append loop.
  - CLIF JIT callback-triggered growth during `filter` traversal.
  - CLIF JIT inline indexed read/write interleaved with growth.

Verification commands:

```bash
cargo test --locked -p faber-host-clif list_recycle_proof
cargo test --locked -p faber --test integration clif_list_growth_alias
```
