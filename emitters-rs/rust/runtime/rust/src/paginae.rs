//! 4 KiB page-aligned buffer (`p1`–`p32` / `paginae<magnitudo N>`) runtime carrier.

use crate::ListaN;
use crate::zero::FaberZero;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::ptr::NonNull;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};

const PAGE_BYTES: usize = 4096;

/// Owned 4096-byte aligned buffer of `4096 * N` bytes (`32 * N` `w32` blocks =
/// `1024 * N` `b32` words).
pub struct Paginae<const N: usize> {
    ptr: NonNull<u8>,
}

impl<const N: usize> Paginae<N> {
    fn layout() -> Layout {
        let byte_len = N
            .checked_mul(PAGE_BYTES)
            .expect("pages byte length overflow");
        assert!(byte_len > 0, "pages count must be at least 1");
        Layout::from_size_align(byte_len, PAGE_BYTES).expect("valid 4 KiB page layout")
    }

    /// Allocate a zero-initialized 4096-byte aligned buffer of `N` pages.
    #[must_use]
    pub fn zero() -> Self {
        let layout = Self::layout();
        // SAFETY: `layout.size()` is non-zero (`N >= 1`).
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self { ptr }
    }

    /// Raw byte slice (`4096 * N` bytes).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `N * PAGE_BYTES` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), N * PAGE_BYTES) }
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self` is uniquely borrowed and `self.ptr` is valid for `N * PAGE_BYTES` bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), N * PAGE_BYTES) }
    }

    /// Raw `u32` word slice (`1024 * N` words).
    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        // SAFETY: `self.ptr` is 4096-byte aligned (divisible by 4) and `N * PAGE_BYTES` is divisible by 4.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast::<u32>(), N * 1024) }
    }

    fn as_u32_slice_mut(&mut self) -> &mut [u32] {
        // SAFETY: `self` is uniquely borrowed and `self.ptr` is 4096-byte aligned.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u32>(), N * 1024) }
    }

    /// Base address of the 4096-byte aligned buffer.
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Read the `w32` block at `index` (`0 <= index < 32 * N`), panicking if out of bounds.
    #[must_use]
    pub fn block(&self, index: usize) -> [u32; 32] {
        let block_count = N * 32;
        assert!(index < block_count, "pages block index out of bounds");
        let start = index * 32;
        let mut out = [0u32; 32];
        out.copy_from_slice(&self.as_u32_slice()[start..start + 32]);
        out
    }

    /// Word-wise bitwise AND.
    #[must_use]
    pub fn bit_and(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for ((d, &l), &r) in out
            .as_u32_slice_mut()
            .iter_mut()
            .zip(self.as_u32_slice())
            .zip(rhs.as_u32_slice())
        {
            *d = l & r;
        }
        out
    }

    /// Word-wise bitwise OR.
    #[must_use]
    pub fn bit_or(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for ((d, &l), &r) in out
            .as_u32_slice_mut()
            .iter_mut()
            .zip(self.as_u32_slice())
            .zip(rhs.as_u32_slice())
        {
            *d = l | r;
        }
        out
    }

    /// Word-wise bitwise XOR.
    #[must_use]
    pub fn bit_xor(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for ((d, &l), &r) in out
            .as_u32_slice_mut()
            .iter_mut()
            .zip(self.as_u32_slice())
            .zip(rhs.as_u32_slice())
        {
            *d = l ^ r;
        }
        out
    }

    /// Word-wise bitwise NOT.
    #[must_use]
    pub fn bit_not(&self) -> Self {
        let mut out = Self::zero();
        for (d, &l) in out.as_u32_slice_mut().iter_mut().zip(self.as_u32_slice()) {
            *d = !l;
        }
        out
    }

    /// Convert to `list<w32>`.
    #[must_use]
    pub fn to_w32_list(&self) -> Vec<[u32; 32]> {
        self.as_u32_slice()
            .chunks_exact(32)
            .map(|chunk| {
                let mut block = [0u32; 32];
                block.copy_from_slice(chunk);
                block
            })
            .collect()
    }

    /// Convert to `list<w32, size 32 * N>`.
    #[must_use]
    pub fn to_w32_bounded<const M: usize>(&self) -> ListaN<[u32; 32], M> {
        ListaN::try_from_vec(self.to_w32_list()).expect("pages bounded w32 list capacity")
    }

    /// Construct from a slice of `w32` blocks, failing on length mismatch.
    ///
    /// # Errors
    ///
    /// Returns an error string when `items.len() != 32 * N`.
    pub fn from_w32_slice(items: &[[u32; 32]]) -> Result<Self, &'static str> {
        if items.len() != N * 32 {
            return Err("pages w32 list length mismatch");
        }
        let mut out = Self::zero();
        for (dst_chunk, src_block) in out.as_u32_slice_mut().chunks_exact_mut(32).zip(items) {
            dst_chunk.copy_from_slice(src_block);
        }
        Ok(out)
    }

    /// Convert to `list<b32>`.
    #[must_use]
    pub fn to_b32_list(&self) -> Vec<u32> {
        self.as_u32_slice().to_vec()
    }

    /// Convert to `list<b32, size 1024 * N>`.
    #[must_use]
    pub fn to_b32_bounded<const M: usize>(&self) -> ListaN<u32, M> {
        ListaN::try_from_vec(self.to_b32_list()).expect("pages bounded b32 list capacity")
    }

    /// Construct from a slice of `b32` words, failing on length mismatch.
    ///
    /// # Errors
    ///
    /// Returns an error string when `items.len() != 1024 * N`.
    pub fn from_b32_slice(items: &[u32]) -> Result<Self, &'static str> {
        if items.len() != N * 1024 {
            return Err("pages b32 list length mismatch");
        }
        let mut out = Self::zero();
        out.as_u32_slice_mut().copy_from_slice(items);
        Ok(out)
    }

    /// Convert to `list<b8>` in little- or big-endian byte order per word.
    #[must_use]
    pub fn to_b8_list(&self, big_endian: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(N * PAGE_BYTES);
        for &word in self.as_u32_slice() {
            let bytes = if big_endian {
                word.to_be_bytes()
            } else {
                word.to_le_bytes()
            };
            out.extend_from_slice(&bytes);
        }
        out
    }

    /// Convert to `list<b8, size 4096 * N>` in little- or big-endian byte order per word.
    #[must_use]
    pub fn to_b8_bounded<const M: usize>(&self, big_endian: bool) -> ListaN<u8, M> {
        ListaN::try_from_vec(self.to_b8_list(big_endian)).expect("pages bounded b8 list capacity")
    }

    /// Construct from a slice of `b8` bytes in little- or big-endian byte order per word.
    ///
    /// # Errors
    ///
    /// Returns an error string when `items.len() != 4096 * N`.
    pub fn from_b8_slice(items: &[u8], big_endian: bool) -> Result<Self, &'static str> {
        if items.len() != N * PAGE_BYTES {
            return Err("pages b8 list length mismatch");
        }
        let mut out = Self::zero();
        for (dst_word, chunk) in out.as_u32_slice_mut().iter_mut().zip(items.chunks_exact(4)) {
            let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            *dst_word = if big_endian {
                u32::from_be_bytes(bytes)
            } else {
                u32::from_le_bytes(bytes)
            };
        }
        Ok(out)
    }
}

impl<const N: usize> Drop for Paginae<N> {
    fn drop(&mut self) {
        let layout = Self::layout();
        // SAFETY: `self.ptr` was allocated with `Self::layout()` in `Paginae::zero`.
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

impl<const N: usize> Clone for Paginae<N> {
    fn clone(&self) -> Self {
        let mut out = Self::zero();
        out.as_bytes_mut().copy_from_slice(self.as_bytes());
        out
    }
}

impl<const N: usize> PartialEq for Paginae<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl<const N: usize> Eq for Paginae<N> {}

impl<const N: usize> Hash for Paginae<N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl<const N: usize> Default for Paginae<N> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const N: usize> FaberZero for Paginae<N> {
    fn faber_zero() -> Self {
        Self::zero()
    }
}

impl<const N: usize> fmt::Debug for Paginae<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Paginae<{N}>({:p})", self.ptr)
    }
}
