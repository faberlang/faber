use super::*;

/// The words generated code publishes its tensor handles in, one frame per live function.
pub(super) struct RootStack {
    base: *mut i64,
    top: usize,
    frames: RegionVec<usize>,
    _storage: RegionVec<i64>,
}

impl RootStack {
    pub(super) fn new(alloc: RegionAllocator) -> Self {
        // Only open frames are read; enter initializes their words before publication.
        let mut words = RegionVec::with_capacity_in(ROOT_WORDS, alloc);
        Self {
            base: words.as_mut_ptr(),
            top: 0,
            frames: RegionVec::new_in(alloc),
            _storage: words,
        }
    }

    /// Open a zeroed frame of `count` words and return its address, or `None` when
    /// the stack is exhausted.
    pub(super) fn enter(&mut self, count: usize) -> Option<*mut i64> {
        let end = self
            .top
            .checked_add(count)
            .filter(|end| *end <= ROOT_WORDS)?;
        // SAFETY: `top..end` is inside the allocation, checked above.
        let frame_start = self.top;
        let frame = unsafe {
            let frame = self.base.add(frame_start);
            std::ptr::write_bytes(frame, 0, count);
            frame
        };
        self.top = end;
        self.frames.push(frame_start);
        Some(frame)
    }

    /// Close the frame returned at `base` and every frame above it. An address
    /// that is not an open frame base closes nothing.
    pub(super) fn leave(&mut self, base: *mut i64) {
        let start = self.base as usize;
        let address = base as usize;
        let Some(offset) = address
            .checked_sub(start)
            .filter(|offset| offset % size_of::<i64>() == 0)
            .map(|offset| offset / size_of::<i64>())
        else {
            return;
        };
        let Some(frame) = self.frames.iter().rposition(|&frame| frame == offset) else {
            return;
        };
        self.top = offset;
        self.frames.truncate(frame);
    }

    /// Every published word.
    pub(super) fn words(&self) -> impl Iterator<Item = i64> + '_ {
        // SAFETY: `index < top <= ROOT_WORDS`, inside the allocation; the volatile read
        // keeps the compiler from assuming no generated code wrote the word since.
        (0..self.top).map(|index| unsafe { self.base.add(index).read_volatile() })
    }
}
