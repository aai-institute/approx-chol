//! The global allocator of the peak benches and the frees test, counting live bytes and their peak.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// The most bytes one allocation gets.
static MOST: AtomicUsize = AtomicUsize::new(usize::MAX);

impl Counting {
    fn grew(by: usize) {
        let live = LIVE.fetch_add(by, Ordering::Relaxed) + by;
        PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

// SAFETY: forwards to the system allocator, only counting live bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > MOST.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        Self::grew(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        match new_size >= layout.size() {
            true => Self::grew(new_size - layout.size()),
            false => _ = LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed),
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What `run` returns, and the most bytes live past those before it while it ran.
pub fn peak_while<R>(run: impl FnOnce() -> R) -> (R, usize) {
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let result = run();
    (result, PEAK.load(Ordering::SeqCst) - before)
}

/// What `run` returns where no fresh allocation past `most` bytes succeeds.
#[allow(dead_code, reason = "only the scratch test runs short of memory")]
pub fn at_most<R>(most: usize, run: impl FnOnce() -> R) -> R {
    MOST.store(most, Ordering::SeqCst);
    let result = run();
    MOST.store(usize::MAX, Ordering::SeqCst);
    result
}

/// Bytes live now.
#[allow(
    dead_code,
    reason = "the benches read peaks; the frees test also reads what stays"
)]
pub fn live() -> usize {
    LIVE.load(Ordering::SeqCst)
}
