use std::cell::UnsafeCell;
use std::collections::HashSet;
use std::ffi::{CString, c_char, c_int, c_ulong};
use std::panic::{self, AssertUnwindSafe};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

#[cfg(not(Py_GIL_DISABLED))]
use pyo3::types::PyInt;
use pyo3::{
    IntoPyObjectExt, PyResult, exceptions, ffi,
    prelude::*,
    types::{PyBytes, PyFrozenSet, PyList, PySet, PyString},
};
use rustc_hash::FxHashMap as HashMap;

use crate::special::{BitSet, EncodeSpecialError, SpecialMatcher, SpecialSet};
use crate::{CoreBPE, DecodeKeyError, MAX_NUM_THREADS, Rank};

/// Maximum dense token ID table cached as immutable `Py<PyInt>` objects per `CoreBPE`.
/// Covers all OpenAI encodings (up to `o200k_harmony` = 201,088) while bounding memory
/// for sparse custom vocabularies with huge token IDs.
#[cfg(not(Py_GIL_DISABLED))]
const MAX_CACHED_VOCAB: usize = 262_144;

/// Minimum total input size (in UTF-8 bytes for encode, or tokens for decode) before
/// waking persistent worker threads. Tiny batches run inline on the calling thread to
/// avoid synchronization overhead.
const PARALLEL_MIN_ENCODE_BYTES: usize = 4096;
const PARALLEL_MIN_DECODE_TOKENS: usize = 1024;

// ============================================================================
// Cached immutable PyInt table for fast Vec<Rank> -> PyList construction
// ============================================================================

#[cfg(not(Py_GIL_DISABLED))]
pub(crate) struct PyIntCache {
    /// Owned references to immutable Python `int` objects for `0..ints.len()`.
    /// `Py<PyInt>` guarantees safe decref on `Drop` even across GIL/shutdown states.
    ints: Box<[Py<PyInt>]>,
    /// True iff every token rank in `encoder` and `special_tokens_encoder` is `< ints.len()`.
    #[cfg_attr(any(PyPy, GraalPy, Py_LIMITED_API), allow(dead_code))]
    covers_all_tokens: bool,
}

#[cfg(not(Py_GIL_DISABLED))]
impl PyIntCache {
    pub(crate) fn new(
        py: Python<'_>,
        encoder: &HashMap<Vec<u8>, Rank>,
        special_tokens_encoder: &HashMap<String, Rank>,
    ) -> PyResult<Self> {
        let max_enc = encoder.values().copied().max();
        let max_spec = special_tokens_encoder.values().copied().max();
        let max_token = match (max_enc, max_spec) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let total_tokens = encoder.len().saturating_add(special_tokens_encoder.len());
        let (cache_len, covers_all_tokens) = match max_token {
            None => (0, true),
            Some(m) => {
                let needed = (m as usize).saturating_add(1);
                let dense_cap = total_tokens.saturating_mul(4).max(4096);
                let len = if needed <= dense_cap {
                    needed.min(MAX_CACHED_VOCAB)
                } else {
                    total_tokens.min(MAX_CACHED_VOCAB)
                };
                (len, len >= needed)
            }
        };

        let mut ints = Vec::with_capacity(cache_len);
        for i in 0..cache_len {
            let ptr = unsafe { ffi::PyLong_FromUnsignedLong(i as c_ulong) };
            if ptr.is_null() {
                return Err(PyErr::fetch(py));
            }
            // SAFETY: `ptr` is a freshly created owned reference to a CPython `int` (`PyLongObject`).
            let obj = unsafe {
                Bound::from_owned_ptr(py, ptr)
                    .cast_into_unchecked::<PyInt>()
                    .unbind()
            };
            ints.push(obj);
        }

        Ok(Self {
            ints: ints.into_boxed_slice(),
            covers_all_tokens,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[Py<PyInt>] {
        &self.ints
    }
}

#[inline(always)]
unsafe fn pylist_set_new_item(
    list_ptr: *mut ffi::PyObject,
    idx: usize,
    item_ptr: *mut ffi::PyObject,
) {
    unsafe {
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
        ffi::PyList_SET_ITEM(list_ptr, idx as ffi::Py_ssize_t, item_ptr);
        #[cfg(any(PyPy, GraalPy, Py_LIMITED_API))]
        ffi::PyList_SetItem(list_ptr, idx as ffi::Py_ssize_t, item_ptr);
    }
}

#[inline]
fn ranks_to_pylist<'py>(
    py: Python<'py>,
    #[cfg(not(Py_GIL_DISABLED))] cache: Option<&PyIntCache>,
    tokens: &[Rank],
) -> PyResult<Bound<'py, PyList>> {
    let len: ffi::Py_ssize_t = tokens
        .len()
        .try_into()
        .map_err(|_| exceptions::PyOverflowError::new_err("token list too large"))?;

    unsafe {
        let list_ptr = ffi::PyList_New(len);
        if list_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }

        #[cfg(not(Py_GIL_DISABLED))]
        if let Some(cache) = cache {
            let cached = cache.as_slice();
            let cached_len = cached.len();
            #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
            {
                let dst = (*list_ptr.cast::<ffi::PyListObject>()).ob_item;
                if cache.covers_all_tokens {
                    // Fast 4-wide unrolled loop: all vocab tokens are guaranteed < cached_len,
                    // eliminating per-token bounds & error branches and overlapping 4 pointer loads.
                    let mut chunks = tokens.chunks_exact(4);
                    let mut out_ptr = dst;
                    for chunk in &mut chunks {
                        debug_assert!((chunk[0] as usize) < cached_len);
                        debug_assert!((chunk[1] as usize) < cached_len);
                        debug_assert!((chunk[2] as usize) < cached_len);
                        debug_assert!((chunk[3] as usize) < cached_len);
                        let p0 = cached.get_unchecked(chunk[0] as usize).as_ptr();
                        let p1 = cached.get_unchecked(chunk[1] as usize).as_ptr();
                        let p2 = cached.get_unchecked(chunk[2] as usize).as_ptr();
                        let p3 = cached.get_unchecked(chunk[3] as usize).as_ptr();
                        ffi::Py_INCREF(p0);
                        ffi::Py_INCREF(p1);
                        ffi::Py_INCREF(p2);
                        ffi::Py_INCREF(p3);
                        *out_ptr = p0;
                        *out_ptr.add(1) = p1;
                        *out_ptr.add(2) = p2;
                        *out_ptr.add(3) = p3;
                        out_ptr = out_ptr.add(4);
                    }
                    for &tok in chunks.remainder() {
                        debug_assert!((tok as usize) < cached_len);
                        let p = cached.get_unchecked(tok as usize).as_ptr();
                        ffi::Py_INCREF(p);
                        *out_ptr = p;
                        out_ptr = out_ptr.add(1);
                    }
                    return Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked());
                }
                for (idx, &tok) in tokens.iter().enumerate() {
                    let t = tok as usize;
                    let item_ptr = if t < cached_len {
                        let p = cached.get_unchecked(t).as_ptr();
                        ffi::Py_INCREF(p);
                        p
                    } else {
                        let p = ffi::PyLong_FromUnsignedLong(tok as c_ulong);
                        if p.is_null() {
                            ffi::Py_DECREF(list_ptr);
                            return Err(PyErr::fetch(py));
                        }
                        p
                    };
                    *dst.add(idx) = item_ptr;
                }
                return Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked());
            }
            #[cfg(any(PyPy, GraalPy, Py_LIMITED_API))]
            {
                for (idx, &tok) in tokens.iter().enumerate() {
                    let t = tok as usize;
                    let item_ptr = if t < cached_len {
                        let p = cached.get_unchecked(t).as_ptr();
                        ffi::Py_INCREF(p);
                        p
                    } else {
                        let p = ffi::PyLong_FromUnsignedLong(tok as c_ulong);
                        if p.is_null() {
                            ffi::Py_DECREF(list_ptr);
                            return Err(PyErr::fetch(py));
                        }
                        p
                    };
                    ffi::PyList_SetItem(list_ptr, idx as ffi::Py_ssize_t, item_ptr);
                }
                return Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked());
            }
        }

        for (idx, &tok) in tokens.iter().enumerate() {
            let item_ptr = ffi::PyLong_FromUnsignedLong(tok as c_ulong);
            if item_ptr.is_null() {
                ffi::Py_DECREF(list_ptr);
                return Err(PyErr::fetch(py));
            }
            pylist_set_new_item(list_ptr, idx, item_ptr);
        }
        Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked())
    }
}

// ============================================================================
// Persistent zero-dependency scoped Rust thread pool for native batch ops
// ============================================================================

#[cfg(target_os = "macos")]
fn caller_qos_for_workers() -> (u32, c_int) {
    // From <sys/qos.h>: QOS_CLASS_USER_INITIATED = 0x19, QOS_CLASS_USER_INTERACTIVE = 0x21.
    // Match the calling thread's QoS (at least USER_INITIATED) so Apple Silicon schedules
    // persistent compute workers on P-cores without downgrading below the caller.
    const QOS_CLASS_USER_INITIATED: u32 = 0x19;
    unsafe extern "C" {
        fn pthread_self() -> *mut std::ffi::c_void;
        fn pthread_get_qos_class_np(
            thread: *mut std::ffi::c_void,
            qos_class: *mut u32,
            relative_priority: *mut c_int,
        ) -> c_int;
    }
    let mut qos: u32 = 0;
    let mut prio: c_int = 0;
    unsafe {
        if pthread_get_qos_class_np(pthread_self(), &mut qos, &mut prio) == 0
            && qos >= QOS_CLASS_USER_INITIATED
        {
            return (qos, prio);
        }
    }
    (QOS_CLASS_USER_INITIATED, 0)
}

#[cfg(target_os = "macos")]
fn set_worker_qos(qos_cfg: (u32, c_int)) {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
    }
    unsafe {
        let _ = pthread_set_qos_class_self_np(qos_cfg.0, qos_cfg.1);
    }
}

#[cfg(not(target_os = "macos"))]
fn caller_qos_for_workers() -> (u32, c_int) {
    (0, 0)
}

#[cfg(not(target_os = "macos"))]
fn set_worker_qos(_qos_cfg: (u32, c_int)) {}

struct JobState {
    generation: u64,
    active_workers: usize,
    func: Option<fn(*const ())>,
    ctx: *const (),
}

// SAFETY: `JobState` is only accessed under `PoolShared::state` mutex; `ctx` points to a
// `Sync` closure on the calling thread's stack which remains alive until `remaining == 0`.
unsafe impl Send for JobState {}

struct PoolShared {
    state: Mutex<JobState>,
    work_cv: Condvar,
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    panic_payload: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

struct BatchPool {
    /// Serializes concurrent callers submitting parallel batches without holding a
    /// non-`Send` `MutexGuard` across `py.detach`, preventing any GIL + pool lock inversion.
    busy: Mutex<bool>,
    busy_cv: Condvar,
    shared: Arc<PoolShared>,
    max_threads: usize,
}

/// `Send` RAII token representing exclusive ownership of `BatchPool` submission.
struct PoolSlot<'a>(&'a BatchPool);

impl Drop for PoolSlot<'_> {
    fn drop(&mut self) {
        let mut busy = self.0.busy.lock().unwrap();
        *busy = false;
        drop(busy);
        self.0.busy_cv.notify_one();
    }
}

impl BatchPool {
    fn global() -> &'static BatchPool {
        static POOL: OnceLock<BatchPool> = OnceLock::new();
        POOL.get_or_init(BatchPool::new)
    }

    fn new() -> Self {
        let target_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, MAX_NUM_THREADS);
        let qos_cfg = caller_qos_for_workers();

        let shared = Arc::new(PoolShared {
            state: Mutex::new(JobState {
                generation: 0,
                active_workers: 0,
                func: None,
                ctx: ptr::null(),
            }),
            work_cv: Condvar::new(),
            remaining: AtomicUsize::new(0),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            panic_payload: Mutex::new(None),
        });

        let mut spawned = 0usize;
        for _ in 0..target_workers {
            let worker_id = spawned;
            let shared_clone = Arc::clone(&shared);
            let res = thread::Builder::new()
                .name(format!("tiktoken-worker-{worker_id}"))
                .spawn(move || {
                    set_worker_qos(qos_cfg);
                    let mut my_gen = 0u64;
                    loop {
                        let work = {
                            let mut st = shared_clone.state.lock().unwrap();
                            while st.generation == my_gen {
                                st = shared_clone.work_cv.wait(st).unwrap();
                            }
                            my_gen = st.generation;
                            if worker_id < st.active_workers {
                                Some((st.func.unwrap(), st.ctx))
                            } else {
                                None
                            }
                        };

                        if let Some((func, ctx)) = work {
                            let res = panic::catch_unwind(AssertUnwindSafe(|| func(ctx)));
                            if let Err(payload) = res {
                                let mut slot = shared_clone.panic_payload.lock().unwrap();
                                if slot.is_none() {
                                    *slot = Some(payload);
                                }
                            }
                            if shared_clone.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let _g = shared_clone.done_lock.lock().unwrap();
                                shared_clone.done_cv.notify_one();
                            }
                        }
                    }
                });
            if res.is_ok() {
                spawned += 1;
            } else {
                break;
            }
        }

        Self {
            busy: Mutex::new(false),
            busy_cv: Condvar::new(),
            shared,
            max_threads: spawned.max(1),
        }
    }

    #[inline]
    fn effective_threads(&self, requested: usize, item_count: usize) -> usize {
        requested.clamp(1, self.max_threads).min(item_count.max(1))
    }

    /// Cap background workers in pipelined mode to `max_threads - 1` so that
    /// `workers + calling_consumer_thread <= available_parallelism` (no oversubscription).
    #[inline]
    fn effective_pipeline_workers(&self, requested: usize, item_count: usize) -> usize {
        let cap = self.max_threads.saturating_sub(1).max(1);
        requested.clamp(1, cap).min(item_count.max(1))
    }

    /// Launch `workers` persistent background workers running `f` while returning an RAII
    /// `PoolScope` guard. The caller may run concurrent GIL work (e.g., pipelined `PyList`
    /// construction) while workers execute pure Rust work.
    ///
    /// SAFETY: All data referenced by `f` MUST outlive the returned `PoolScope` (guaranteed
    /// by declaring `PoolScope` after any stack data borrowed by `f`, and calling `join()`).
    /// Acquire exclusive pool submission ownership. MUST be called with GIL released
    /// (inside `py.detach`) when invoked from Python to prevent GIL/pool lock inversion.
    fn acquire_slot(&self) -> PoolSlot<'_> {
        let mut busy = self.busy.lock().unwrap();
        while *busy {
            busy = self.busy_cv.wait(busy).unwrap();
        }
        *busy = true;
        PoolSlot(self)
    }

    unsafe fn launch_scoped<'a, F: Fn() + Sync>(
        &'a self,
        slot: PoolSlot<'a>,
        workers: usize,
        f: &'a F,
    ) -> PoolScope<'a> {
        fn trampoline<F: Fn() + Sync>(ctx: *const ()) {
            // SAFETY: `ctx` points to `&f` on the caller's stack, kept alive until `remaining == 0`.
            let f = unsafe { &*(ctx as *const F) };
            f();
        }

        self.shared.remaining.store(workers, Ordering::Release);

        {
            let mut st = self.shared.state.lock().unwrap();
            st.generation = st.generation.wrapping_add(1);
            st.active_workers = workers;
            st.func = Some(trampoline::<F>);
            st.ctx = (f as *const F).cast::<()>();
        }
        self.shared.work_cv.notify_all();

        PoolScope {
            pool: self,
            _slot: slot,
            joined: false,
        }
    }

    /// Block until all currently active workers finish. Safe to call inside `py.detach`.
    fn wait_for_workers(&self) {
        if self.shared.remaining.load(Ordering::Acquire) > 0 {
            let mut g = self.shared.done_lock.lock().unwrap();
            while self.shared.remaining.load(Ordering::Acquire) > 0 {
                g = self.shared.done_cv.wait(g).unwrap();
            }
        }
    }

    /// Execute `f` across `effective` threads. When `effective <= 1`, runs inline on
    /// the calling thread (zero sync overhead, stays on caller P-core). When `effective >= 2`,
    /// dispatches to `effective` persistent background workers.
    fn execute<F: Fn() + Sync>(&self, effective: usize, f: F) {
        if effective <= 1 {
            f();
            return;
        }
        let slot = self.acquire_slot();
        // SAFETY: `scope` is joined before `f` drops.
        let scope = unsafe { self.launch_scoped(slot, effective, &f) };
        scope.join();
    }
}

/// RAII scope guard guaranteeing all launched `BatchPool` workers finish and `st.ctx` is
/// cleared BEFORE any stack references captured by the worker closure can be dropped.
struct PoolScope<'a> {
    pool: &'a BatchPool,
    _slot: PoolSlot<'a>,
    joined: bool,
}

impl PoolScope<'_> {
    fn wait_and_clear(&mut self) -> Option<Box<dyn std::any::Any + Send>> {
        if self.joined {
            return None;
        }
        self.pool.wait_for_workers();
        {
            let mut st = self.pool.shared.state.lock().unwrap();
            st.func = None;
            st.ctx = ptr::null();
            st.active_workers = 0;
        }
        self.joined = true;
        self.pool.shared.panic_payload.lock().unwrap().take()
    }

    fn join(mut self) {
        if let Some(payload) = self.wait_and_clear() {
            drop(self);
            panic::resume_unwind(payload);
        }
    }
}

impl Drop for PoolScope<'_> {
    fn drop(&mut self) {
        if !self.joined {
            let _ = self.wait_and_clear();
        }
    }
}

/// Thread-safe ready queue used to overlap Rust worker encoding with calling-thread
/// `PyList` construction under the GIL.
struct ReadyQueue<T> {
    items: Mutex<Vec<(usize, T)>>,
    cv: Condvar,
    remaining_producers: AtomicUsize,
}

impl<T> ReadyQueue<T> {
    fn new(num_producers: usize) -> Self {
        Self {
            items: Mutex::new(Vec::with_capacity(64)),
            cv: Condvar::new(),
            remaining_producers: AtomicUsize::new(num_producers),
        }
    }

    #[inline]
    fn push(&self, idx: usize, val: T) {
        let mut q = self.items.lock().unwrap();
        let was_empty = q.is_empty();
        q.push((idx, val));
        drop(q);
        if was_empty {
            self.cv.notify_one();
        }
    }

    #[inline]
    fn producer_done(&self) {
        if self.remaining_producers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _q = self.items.lock().unwrap();
            self.cv.notify_one();
        }
    }

    /// Drain all currently ready items without blocking.
    #[inline]
    fn try_drain(&self, buf: &mut Vec<(usize, T)>) -> bool {
        let mut q = self.items.lock().unwrap();
        if !q.is_empty() {
            std::mem::swap(&mut *q, buf);
            return true;
        }
        false
    }

    /// Block (meant to be called inside `py.detach`) until at least one item is ready
    /// or all producers have finished.
    fn wait_and_drain(&self, buf: &mut Vec<(usize, T)>) -> bool {
        let mut q = self.items.lock().unwrap();
        loop {
            if !q.is_empty() {
                std::mem::swap(&mut *q, buf);
                return true;
            }
            if self.remaining_producers.load(Ordering::Acquire) == 0 {
                return false;
            }
            q = self.cv.wait(q).unwrap();
        }
    }
}

struct ProducerDoneGuard<'a, T>(&'a ReadyQueue<T>);

impl<T> Drop for ProducerDoneGuard<'_, T> {
    fn drop(&mut self) {
        self.0.producer_done();
    }
}

/// Wrapper allowing disjoint writes to pre-allocated output slots across threads.
struct SyncSlots<T>(Vec<UnsafeCell<Option<T>>>);

// SAFETY: Every slot index `idx` is claimed uniquely by at most one worker via atomic
// counter before writing, and read only after the scoped pool barrier completes.
unsafe impl<T: Send> Sync for SyncSlots<T> {}

impl<T> SyncSlots<T> {
    fn new(len: usize) -> Self {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            v.push(UnsafeCell::new(None));
        }
        Self(v)
    }

    #[inline]
    unsafe fn write(&self, idx: usize, val: T) {
        unsafe {
            *self.0.get_unchecked(idx).get() = Some(val);
        }
    }
}

/// RAII guard for a freshly allocated `PyList` (still unexposed to Python) that
/// calls `Py_DECREF` on drop unless ownership is explicitly transferred via `into_bound`.
struct OwnedPyListPtr {
    ptr: *mut ffi::PyObject,
}

impl OwnedPyListPtr {
    fn new(py: Python<'_>, len: usize) -> PyResult<Self> {
        let len_ssize: ffi::Py_ssize_t = len
            .try_into()
            .map_err(|_| exceptions::PyOverflowError::new_err("batch too large"))?;
        let ptr = unsafe { ffi::PyList_New(len_ssize) };
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        Ok(Self { ptr })
    }

    #[inline]
    unsafe fn set_item(&self, idx: usize, item_ptr: *mut ffi::PyObject) {
        unsafe {
            pylist_set_new_item(self.ptr, idx, item_ptr);
        }
    }

    unsafe fn into_bound<'py>(self, py: Python<'py>) -> Bound<'py, PyList> {
        let ptr = self.ptr;
        std::mem::forget(self);
        unsafe { Bound::from_owned_ptr(py, ptr).cast_into_unchecked() }
    }
}

impl Drop for OwnedPyListPtr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::Py_DECREF(self.ptr);
            }
        }
    }
}

/// Fallible parallel map that stops dispatching work strictly past the lowest failing index,
/// guaranteeing 100% deterministic error reporting (matching sequential index order).
fn parallel_try_map_indexed<T, E, W, F>(
    len: usize,
    requested_threads: usize,
    min_parallel_work: usize,
    total_work: usize,
    work_len: W,
    op: F,
) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    W: Fn(usize) -> usize,
    F: Fn(usize) -> Result<T, E> + Sync,
{
    if len == 0 {
        return Ok(Vec::new());
    }
    if requested_threads <= 1 || len == 1 || total_work < min_parallel_work {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(op(i)?);
        }
        return Ok(out);
    }

    let pool = BatchPool::global();
    let effective = pool.effective_threads(requested_threads, len);
    if effective <= 1 {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(op(i)?);
        }
        return Ok(out);
    }

    let order: Option<Vec<usize>> = if len > effective && len <= 4096 {
        let mut idx: Vec<usize> = (0..len).collect();
        idx.sort_unstable_by(|&a, &b| work_len(b).cmp(&work_len(a)));
        Some(idx)
    } else {
        None
    };

    let avg_work = total_work / len;
    let chunk_size = if avg_work >= 512 {
        1
    } else {
        (len / (effective * 16)).clamp(1, 32)
    };

    let slots: SyncSlots<Result<T, E>> = SyncSlots::new(len);
    let next = AtomicUsize::new(0);
    let first_err_idx = AtomicUsize::new(usize::MAX);

    pool.execute(effective, || {
        loop {
            let start = next.fetch_add(chunk_size, Ordering::Relaxed);
            if start >= len {
                break;
            }
            let end = (start + chunk_size).min(len);
            for pos in start..end {
                let idx = match order.as_deref() {
                    Some(ord) => ord[pos],
                    None => pos,
                };
                if idx > first_err_idx.load(Ordering::Relaxed) {
                    // Already found an error at a strictly lower index; skip encoding this item.
                    continue;
                }
                let res = op(idx);
                if res.is_err() {
                    first_err_idx.fetch_min(idx, Ordering::Relaxed);
                }
                unsafe {
                    slots.write(idx, res);
                }
            }
        }
    });

    let err_idx = first_err_idx.load(Ordering::Acquire);
    let mut out = Vec::with_capacity(if err_idx == usize::MAX { len } else { 0 });
    for (idx, cell) in slots.0.into_iter().enumerate() {
        let val = cell.into_inner();
        match val {
            Some(Ok(v)) => {
                if err_idx == usize::MAX {
                    out.push(v);
                }
            }
            Some(Err(e)) => return Err(e),
            None => {
                // Can only be None if `idx > err_idx`, in which case we would have returned Err earlier.
                debug_assert!(idx > err_idx);
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Python argument extraction & conversion helpers
// ============================================================================

/// Owns either a borrowed Python `str` (keeping its immutable UTF-8 buffer alive)
/// or an owned `String` produced when fixing lone surrogates / surrogate pairs.
enum ExtractedText<'py> {
    Borrowed {
        _owner: Bound<'py, PyString>,
        ptr: *const u8,
        len: usize,
    },
    Owned(String),
}

/// Read-only UTF-8 slice pointer valid for the duration of `py.detach` while
/// `Vec<ExtractedText<'py>>` stays alive on the calling stack.
#[derive(Clone, Copy)]
struct StrRef {
    ptr: *const u8,
    len: usize,
}

// SAFETY: `StrRef` points to immutable UTF-8 bytes owned either by a `String` or an immutable
// CPython `PyUnicodeObject` kept alive with refcount >= 1 on the calling stack during `py.detach`.
unsafe impl Send for StrRef {}
unsafe impl Sync for StrRef {}

impl StrRef {
    #[inline]
    unsafe fn as_str(&self) -> &str {
        unsafe {
            let slice = std::slice::from_raw_parts(self.ptr, self.len);
            std::str::from_utf8_unchecked(slice)
        }
    }
}

fn fix_surrogates(py_str: &Bound<'_, PyString>) -> PyResult<String> {
    let utf16 = py_str.call_method1("encode", ("utf-16", "surrogatepass"))?;
    let fixed = utf16.call_method1("decode", ("utf-16", "replace"))?;
    fixed.extract::<String>()
}

fn extract_one_text<'py>(obj: Bound<'py, PyAny>) -> PyResult<ExtractedText<'py>> {
    let py_str = obj.cast_into::<PyString>()?;
    match py_str.to_str() {
        Ok(s) => {
            let len = s.len();
            let ptr = if len == 0 {
                NonNull::<u8>::dangling().as_ptr()
            } else {
                s.as_ptr()
            };
            Ok(ExtractedText::Borrowed {
                _owner: py_str,
                ptr,
                len,
            })
        }
        Err(_) => {
            let fixed = fix_surrogates(&py_str)?;
            Ok(ExtractedText::Owned(fixed))
        }
    }
}

fn extract_py_texts<'py>(
    texts: &Bound<'py, PyAny>,
) -> PyResult<(Vec<ExtractedText<'py>>, Vec<StrRef>, usize)> {
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    let mut total_bytes = 0usize;

    if let Ok(list) = texts.cast::<PyList>() {
        let n = list.len();
        owners.reserve(n);
        refs.reserve(n);
        for item in list.iter() {
            let ext = extract_one_text(item)?;
            let sr = match &ext {
                ExtractedText::Borrowed { ptr, len, .. } => StrRef {
                    ptr: *ptr,
                    len: *len,
                },
                ExtractedText::Owned(s) => StrRef {
                    ptr: if s.is_empty() {
                        NonNull::<u8>::dangling().as_ptr()
                    } else {
                        s.as_ptr()
                    },
                    len: s.len(),
                },
            };
            total_bytes = total_bytes.saturating_add(sr.len);
            owners.push(ext);
            refs.push(sr);
        }
    } else {
        for item_res in texts.try_iter()? {
            let ext = extract_one_text(item_res?)?;
            let sr = match &ext {
                ExtractedText::Borrowed { ptr, len, .. } => StrRef {
                    ptr: *ptr,
                    len: *len,
                },
                ExtractedText::Owned(s) => StrRef {
                    ptr: if s.is_empty() {
                        NonNull::<u8>::dangling().as_ptr()
                    } else {
                        s.as_ptr()
                    },
                    len: s.len(),
                },
            };
            total_bytes = total_bytes.saturating_add(sr.len);
            owners.push(ext);
            refs.push(sr);
        }
    }

    Ok((owners, refs, total_bytes))
}

fn extract_ranks(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Rank>> {
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
    if let Ok(list) = obj.cast::<PyList>() {
        unsafe {
            let list_ptr = list.as_ptr();
            let n = ffi::PyList_GET_SIZE(list_ptr);
            let mut out = Vec::with_capacity(n as usize);
            for i in 0..n {
                let item = ffi::PyList_GET_ITEM(list_ptr, i);
                // MUST check PyLong_Check BEFORE PyLong_AsLong/AsUnsignedLong: on non-PyLong
                // objects, CPython invokes __index__ (arbitrary Python code), which could
                // mutate/clear the list while we hold raw borrowed pointers.
                if ffi::PyLong_Check(item) != 0 {
                    #[cfg(all(target_pointer_width = "64", not(windows)))]
                    {
                        const _: () = assert!(std::mem::size_of::<std::ffi::c_long>() == 8);
                        // On 64-bit LP64 platforms (`c_long = i64`), valid `u32` values lie in
                        // `0..=u32::MAX`; both negative ints and overflow (`-1`) fail
                        // `(v as u64) <= u32::MAX as u64` without touching `PyErr_Occurred`
                        // on the hot path or passing a stack out-pointer.
                        let v = ffi::PyLong_AsLong(item);
                        if (v as u64) <= (u32::MAX as u64) {
                            out.push(v as u32);
                            continue;
                        }
                        if !ffi::PyErr_Occurred().is_null() {
                            ffi::PyErr_Clear();
                        }
                    }
                    #[cfg(not(all(target_pointer_width = "64", not(windows))))]
                    {
                        let v = ffi::PyLong_AsUnsignedLong(item);
                        if !(v == c_ulong::MAX && !ffi::PyErr_Occurred().is_null()) {
                            if (v as u64) <= (Rank::MAX as u64) {
                                out.push(v as Rank);
                                continue;
                            }
                        } else {
                            ffi::PyErr_Clear();
                        }
                    }
                }
                // Error or non-PyLong item (negative, overflow, numpy uint32, __index__):
                // delegate to safe PyO3 extraction for exact upstream semantics.
                return obj.extract::<Vec<Rank>>();
            }
            return Ok(out);
        }
    }
    let _ = py;
    obj.extract::<Vec<Rank>>()
}

fn extract_rank_batch(
    py: Python<'_>,
    batch: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Vec<Rank>>, usize)> {
    let mut seqs = Vec::new();
    let mut total_tokens = 0usize;
    if let Ok(list) = batch.cast::<PyList>() {
        seqs.reserve(list.len());
        for item in list.iter() {
            let ranks = extract_ranks(py, &item)?;
            total_tokens = total_tokens.saturating_add(ranks.len());
            seqs.push(ranks);
        }
    } else {
        for item_res in batch.try_iter()? {
            let ranks = extract_ranks(py, &item_res?)?;
            total_tokens = total_tokens.saturating_add(ranks.len());
            seqs.push(ranks);
        }
    }
    Ok((seqs, total_tokens))
}

fn parse_num_threads(num_threads: isize) -> PyResult<usize> {
    if num_threads <= 0 {
        return Err(exceptions::PyValueError::new_err(
            "num_threads must be greater than 0",
        ));
    }
    Ok(num_threads as usize)
}

/// Convert a Python `allowed_special` argument (`None`, `"all"`, `set`, `frozenset`,
/// or arbitrary iterable of `str`) directly into a compact `SpecialSet` without building
/// temporary Rust `HashSet<PyBackedStr>` / `HashSet<&str>` tables.
fn parse_special_set(matcher: &SpecialMatcher, obj: &Bound<'_, PyAny>) -> PyResult<SpecialSet> {
    if obj.is_none() {
        return Ok(SpecialSet::None);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        if s.to_str()? == "all" {
            return Ok(if matcher.is_empty() {
                SpecialSet::None
            } else {
                SpecialSet::All
            });
        }
    }
    if let Ok(set) = obj.cast::<PySet>() {
        if set.is_empty() || matcher.is_empty() {
            return Ok(SpecialSet::None);
        }
        let n = matcher.len();
        let mut bits = BitSet::empty(n);
        for item in set.iter() {
            let s = item.cast::<PyString>()?;
            if let Ok(tok) = s.to_str() {
                if let Some(idx) = matcher.index_of(tok) {
                    bits.insert(idx);
                }
            }
        }
        return Ok(SpecialSet::from_bitset(bits, n));
    }
    if let Ok(set) = obj.cast::<PyFrozenSet>() {
        if set.is_empty() || matcher.is_empty() {
            return Ok(SpecialSet::None);
        }
        let n = matcher.len();
        let mut bits = BitSet::empty(n);
        for item in set.iter() {
            let s = item.cast::<PyString>()?;
            if let Ok(tok) = s.to_str() {
                if let Some(idx) = matcher.index_of(tok) {
                    bits.insert(idx);
                }
            }
        }
        return Ok(SpecialSet::from_bitset(bits, n));
    }
    let n = matcher.len();
    let mut bits = BitSet::empty(n);
    for item_res in obj.try_iter()? {
        let item = item_res?;
        let s = item.cast::<PyString>()?;
        if let Ok(tok) = s.to_str() {
            if let Some(idx) = matcher.index_of(tok) {
                bits.insert(idx);
            }
        }
    }
    Ok(SpecialSet::from_bitset(bits, n))
}

/// Resolve `(allowed_special, disallowed_special)` when `disallowed_special` is known to be
/// `"all"`, empty/`None`, or a subset of `special_tokens_set`.
fn parse_allowed_and_disallowed(
    matcher: &SpecialMatcher,
    allowed_obj: &Bound<'_, PyAny>,
    disallowed_obj: &Bound<'_, PyAny>,
) -> PyResult<(SpecialSet, SpecialSet)> {
    let allowed = parse_special_set(matcher, allowed_obj)?;
    let disallowed = if disallowed_obj.is_none() {
        SpecialSet::None
    } else if let Ok(s) = disallowed_obj.cast::<PyString>() {
        if s.to_str()? == "all" {
            allowed.complement(matcher.len())
        } else {
            parse_special_set(matcher, disallowed_obj)?
        }
    } else {
        parse_special_set(matcher, disallowed_obj)?
    };
    Ok((allowed, disallowed))
}

fn raise_disallowed_special_token(py: Python<'_>, token: &str) -> PyErr {
    match py
        .import("tiktoken.core")
        .and_then(|m| m.getattr("raise_disallowed_special_token"))
        .and_then(|f| f.call1((token,)))
    {
        Ok(_) => exceptions::PyValueError::new_err(format!(
            "Encountered text corresponding to disallowed special token {token:?}."
        )),
        Err(err) => err,
    }
}

fn encode_special_err_to_py(py: Python<'_>, err: EncodeSpecialError) -> PyErr {
    match err {
        EncodeSpecialError::Regex(e) => exceptions::PyValueError::new_err(e.message),
        EncodeSpecialError::Disallowed(tok) => raise_disallowed_special_token(py, &tok),
    }
}

fn decode_utf8_to_pystr<'py>(
    py: Python<'py>,
    bytes: &[u8],
    c_errors: Option<&CString>,
    errors_str: &str,
) -> PyResult<Bound<'py, PyString>> {
    if let Some(c_err) = c_errors {
        let len: ffi::Py_ssize_t = bytes
            .len()
            .try_into()
            .map_err(|_| exceptions::PyOverflowError::new_err("decoded string too large"))?;
        let ptr = unsafe {
            ffi::PyUnicode_DecodeUTF8(bytes.as_ptr() as *const c_char, len, c_err.as_ptr())
        };
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        return Ok(unsafe { Bound::from_owned_ptr(py, ptr).cast_into_unchecked() });
    }
    let py_bytes = PyBytes::new(py, bytes);
    let res = py_bytes.call_method1("decode", ("utf-8", errors_str))?;
    Ok(res.cast_into::<PyString>()?)
}

// ============================================================================
// PyO3 methods on CoreBPE
// ============================================================================

impl CoreBPE {
    #[inline]
    fn tokens_to_pylist<'py>(
        &self,
        py: Python<'py>,
        tokens: &[Rank],
    ) -> PyResult<Bound<'py, PyList>> {
        #[cfg(not(Py_GIL_DISABLED))]
        {
            ranks_to_pylist(py, self.py_int_cache.as_deref(), tokens)
        }
        #[cfg(Py_GIL_DISABLED)]
        {
            ranks_to_pylist(py, tokens)
        }
    }

    fn batch_tokens_to_pylist<'py>(
        &self,
        py: Python<'py>,
        batch: &[Vec<Rank>],
    ) -> PyResult<Bound<'py, PyList>> {
        let n: ffi::Py_ssize_t = batch
            .len()
            .try_into()
            .map_err(|_| exceptions::PyOverflowError::new_err("batch too large"))?;
        unsafe {
            let outer_ptr = ffi::PyList_New(n);
            if outer_ptr.is_null() {
                return Err(PyErr::fetch(py));
            }
            for (idx, toks) in batch.iter().enumerate() {
                let inner = match self.tokens_to_pylist(py, toks) {
                    Ok(l) => l,
                    Err(e) => {
                        ffi::Py_DECREF(outer_ptr);
                        return Err(e);
                    }
                };
                pylist_set_new_item(outer_ptr, idx, inner.into_ptr());
            }
            Ok(Bound::from_owned_ptr(py, outer_ptr).cast_into_unchecked())
        }
    }
}

#[pymethods]
impl CoreBPE {
    #[new]
    fn py_new(
        py: Python<'_>,
        encoder: HashMap<Vec<u8>, Rank>,
        special_tokens_encoder: HashMap<String, Rank>,
        pattern: &str,
    ) -> PyResult<Self> {
        #[cfg(not(Py_GIL_DISABLED))]
        let py_int_cache = Some(Arc::new(PyIntCache::new(
            py,
            &encoder,
            &special_tokens_encoder,
        )?));
        #[cfg(Py_GIL_DISABLED)]
        let _ = py;

        #[cfg_attr(Py_GIL_DISABLED, allow(unused_mut))]
        let mut core = Self::new_internal(encoder, special_tokens_encoder, pattern)
            .map_err(|e| PyErr::new::<exceptions::PyValueError, _>(e.to_string()))?;

        #[cfg(not(Py_GIL_DISABLED))]
        {
            core.py_int_cache = py_int_cache;
        }
        Ok(core)
    }

    // ====================
    // Encoding
    // ====================

    #[pyo3(name = "encode_ordinary")]
    fn py_encode_ordinary<'py>(
        &self,
        py: Python<'py>,
        text: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let tokens = py.detach(|| self.encode_ordinary(text));
        self.tokens_to_pylist(py, &tokens)
    }

    #[pyo3(name = "encode")]
    fn py_encode<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        allowed_special: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let allowed = parse_special_set(&self.special_matcher, allowed_special)?;
        let res = py.detach(|| self.encode_tokens_with_special(text, &allowed, &SpecialSet::None));
        match res {
            Ok(tokens) => self.tokens_to_pylist(py, &tokens),
            Err(e) => Err(encode_special_err_to_py(py, e)),
        }
    }

    /// Fast path for default `Encoding.encode(text)` (`allowed_special=set(), disallowed_special="all"`).
    #[pyo3(name = "_encode_default")]
    fn py_encode_default<'py>(
        &self,
        py: Python<'py>,
        text: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let res =
            py.detach(|| self.encode_tokens_with_special(text, &SpecialSet::None, &SpecialSet::All));
        match res {
            Ok(tokens) => self.tokens_to_pylist(py, &tokens),
            Err(e) => Err(encode_special_err_to_py(py, e)),
        }
    }

    /// Fast path for `Encoding.encode(text, allowed_special="all")` (no disallowed tokens).
    #[pyo3(name = "_encode_all_special")]
    fn py_encode_all_special<'py>(
        &self,
        py: Python<'py>,
        text: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let res =
            py.detach(|| self.encode_tokens_with_special(text, &SpecialSet::All, &SpecialSet::None));
        match res {
            Ok(tokens) => self.tokens_to_pylist(py, &tokens),
            Err(e) => Err(encode_special_err_to_py(py, e)),
        }
    }

    /// Single-pass encoding handling both `allowed_special` and vocab-subset `disallowed_special`.
    #[pyo3(name = "_encode_checked")]
    fn py_encode_checked<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        allowed_special: &Bound<'py, PyAny>,
        disallowed_special: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let (allowed, disallowed) =
            parse_allowed_and_disallowed(&self.special_matcher, allowed_special, disallowed_special)?;
        let res = py.detach(|| self.encode_tokens_with_special(text, &allowed, &disallowed));
        match res {
            Ok(tokens) => self.tokens_to_pylist(py, &tokens),
            Err(e) => Err(encode_special_err_to_py(py, e)),
        }
    }

    fn encode_to_tiktoken_buffer(
        &self,
        py: Python<'_>,
        text: &str,
        allowed_special: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let allowed = parse_special_set(&self.special_matcher, allowed_special)?;
        let tokens_res =
            py.detach(|| self.encode_tokens_with_special(text, &allowed, &SpecialSet::None));

        let tokens = match tokens_res {
            Ok(tokens) => tokens,
            Err(e) => return Err(encode_special_err_to_py(py, e)),
        };

        let buffer = TiktokenBuffer { tokens };
        buffer.into_py_any(py)
    }

    #[pyo3(name = "_encode_to_tiktoken_buffer_checked")]
    fn py_encode_to_tiktoken_buffer_checked(
        &self,
        py: Python<'_>,
        text: &str,
        allowed_special: &Bound<'_, PyAny>,
        disallowed_special: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (allowed, disallowed) =
            parse_allowed_and_disallowed(&self.special_matcher, allowed_special, disallowed_special)?;
        let tokens_res = py.detach(|| self.encode_tokens_with_special(text, &allowed, &disallowed));
        let tokens = match tokens_res {
            Ok(tokens) => tokens,
            Err(e) => return Err(encode_special_err_to_py(py, e)),
        };
        let buffer = TiktokenBuffer { tokens };
        buffer.into_py_any(py)
    }

    #[pyo3(name = "encode_ordinary_batch")]
    fn py_encode_ordinary_batch<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        num_threads: isize,
    ) -> PyResult<Bound<'py, PyList>> {
        let num_threads = parse_num_threads(num_threads)?;
        let (owners, refs, total_bytes) = extract_py_texts(texts)?;
        let n = refs.len();
        if n == 0 {
            return Ok(PyList::empty(py));
        }

        // Inline fast path for 1T, single document, or tiny batches (zero thread sync).
        if num_threads <= 1 || n == 1 || total_bytes < PARALLEL_MIN_ENCODE_BYTES {
            let results = py.detach(|| {
                let mut out = Vec::with_capacity(n);
                for sr in &refs {
                    // SAFETY: `owners` stays alive on the calling stack across `py.detach`.
                    out.push(self.encode_ordinary(unsafe { sr.as_str() }));
                }
                out
            });
            drop(refs);
            drop(owners);
            return self.batch_tokens_to_pylist(py, &results);
        }

        let pool = BatchPool::global();
        let effective = pool.effective_pipeline_workers(num_threads, n);
        if pool.max_threads <= 1 {
            let results = py.detach(|| {
                let mut out = Vec::with_capacity(n);
                for sr in &refs {
                    out.push(self.encode_ordinary(unsafe { sr.as_str() }));
                }
                out
            });
            drop(refs);
            drop(owners);
            return self.batch_tokens_to_pylist(py, &results);
        }

        // Pipelined parallel execution: background workers encode documents in pure Rust
        // while the calling thread overlaps `PyList` construction under the GIL as soon as
        // each document finishes (cutting peak RAM and hiding GIL list-building latency).
        let outer = OwnedPyListPtr::new(py, n)?;
        let order: Option<Vec<usize>> = if n > effective && n <= 4096 {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_unstable_by(|&a, &b| refs[b].len.cmp(&refs[a].len));
            Some(idx)
        } else {
            None
        };
        let avg_bytes = total_bytes / n;
        let chunk_size = if avg_bytes >= 512 {
            1
        } else {
            (n / (effective * 16)).clamp(1, 32)
        };

        let next = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let ready: ReadyQueue<Vec<Rank>> = ReadyQueue::new(effective);
        let refs_slice: &[StrRef] = &refs;
        let order_slice: Option<&[usize]> = order.as_deref();

        let worker_fn = || {
            let _done_guard = ProducerDoneGuard(&ready);
            loop {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                let start = next.fetch_add(chunk_size, Ordering::Relaxed);
                if start >= n {
                    break;
                }
                let end = (start + chunk_size).min(n);
                for pos in start..end {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = match order_slice {
                        Some(ord) => ord[pos],
                        None => pos,
                    };
                    // SAFETY: `owners` is declared before `scope` and kept alive until `scope` joins.
                    let text = unsafe { refs_slice[idx].as_str() };
                    let tokens = self.encode_ordinary(text);
                    ready.push(idx, tokens);
                }
            }
        };

        // SAFETY: `owners`, `refs`, `order`, `next`, `abort`, `ready`, and `worker_fn` are
        // all declared BEFORE `scope` and remain live until `scope` finishes waiting.
        // Acquire pool slot outside the GIL so concurrent Python batch callers never deadlock
        // on GIL vs pool lock ordering.
        let slot = py.detach(|| pool.acquire_slot());
        let mut scope = unsafe { pool.launch_scoped(slot, effective, &worker_fn) };

        let mut local_buf: Vec<(usize, Vec<Rank>)> = Vec::with_capacity(64);
        let mut build_err: Option<PyErr> = None;
        loop {
            let has_items = if ready.try_drain(&mut local_buf) {
                true
            } else {
                py.detach(|| ready.wait_and_drain(&mut local_buf))
            };
            if !has_items {
                break;
            }
            for (idx, toks) in local_buf.drain(..) {
                if build_err.is_none() {
                    match self.tokens_to_pylist(py, &toks) {
                        Ok(inner) => unsafe {
                            outer.set_item(idx, inner.into_ptr());
                        },
                        Err(e) => {
                            abort.store(true, Ordering::Relaxed);
                            build_err = Some(e);
                        }
                    }
                }
            }
        }

        py.detach(|| pool.wait_for_workers());
        let worker_panic = scope.wait_and_clear();
        drop(scope);
        drop(ready);
        drop(refs);
        drop(owners);

        if let Some(payload) = worker_panic {
            drop(outer);
            panic::resume_unwind(payload);
        }
        if let Some(err) = build_err {
            return Err(err);
        }
        Ok(unsafe { outer.into_bound(py) })
    }

    #[pyo3(name = "_encode_batch_checked")]
    fn py_encode_batch_checked<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        allowed_special: &Bound<'py, PyAny>,
        disallowed_special: &Bound<'py, PyAny>,
        num_threads: isize,
    ) -> PyResult<Bound<'py, PyList>> {
        let num_threads = parse_num_threads(num_threads)?;
        let (allowed, disallowed) =
            parse_allowed_and_disallowed(&self.special_matcher, allowed_special, disallowed_special)?;
        let (owners, refs, total_bytes) = extract_py_texts(texts)?;
        let n = refs.len();
        if n == 0 {
            return Ok(PyList::empty(py));
        }

        // Inline fast path for 1T, single document, or tiny batches.
        if num_threads <= 1 || n == 1 || total_bytes < PARALLEL_MIN_ENCODE_BYTES {
            let res = py.detach(|| {
                let mut out = Vec::with_capacity(n);
                for sr in &refs {
                    // SAFETY: `owners` stays alive on the calling stack across `py.detach`.
                    out.push(self.encode_tokens_with_special(
                        unsafe { sr.as_str() },
                        &allowed,
                        &disallowed,
                    )?);
                }
                Ok::<_, EncodeSpecialError>(out)
            });
            drop(refs);
            drop(owners);
            return match res {
                Ok(results) => self.batch_tokens_to_pylist(py, &results),
                Err(e) => Err(encode_special_err_to_py(py, e)),
            };
        }

        let pool = BatchPool::global();
        let effective = pool.effective_pipeline_workers(num_threads, n);
        if pool.max_threads <= 1 {
            let res = py.detach(|| {
                let mut out = Vec::with_capacity(n);
                for sr in &refs {
                    out.push(self.encode_tokens_with_special(
                        unsafe { sr.as_str() },
                        &allowed,
                        &disallowed,
                    )?);
                }
                Ok::<_, EncodeSpecialError>(out)
            });
            drop(refs);
            drop(owners);
            return match res {
                Ok(results) => self.batch_tokens_to_pylist(py, &results),
                Err(e) => Err(encode_special_err_to_py(py, e)),
            };
        }

        let outer = OwnedPyListPtr::new(py, n)?;
        let order: Option<Vec<usize>> = if n > effective && n <= 4096 {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_unstable_by(|&a, &b| refs[b].len.cmp(&refs[a].len));
            Some(idx)
        } else {
            None
        };
        let avg_bytes = total_bytes / n;
        let chunk_size = if avg_bytes >= 512 {
            1
        } else {
            (n / (effective * 16)).clamp(1, 32)
        };

        let next = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let ready: ReadyQueue<Result<Vec<Rank>, EncodeSpecialError>> = ReadyQueue::new(effective);
        let refs_slice: &[StrRef] = &refs;
        let order_slice: Option<&[usize]> = order.as_deref();

        let worker_fn = || {
            let _done_guard = ProducerDoneGuard(&ready);
            loop {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                let start = next.fetch_add(chunk_size, Ordering::Relaxed);
                if start >= n {
                    break;
                }
                let end = (start + chunk_size).min(n);
                for pos in start..end {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = match order_slice {
                        Some(ord) => ord[pos],
                        None => pos,
                    };
                    if idx > first_err_idx.load(Ordering::Relaxed) {
                        continue;
                    }
                    let text = unsafe { refs_slice[idx].as_str() };
                    let res = self.encode_tokens_with_special(text, &allowed, &disallowed);
                    if res.is_err() {
                        first_err_idx.fetch_min(idx, Ordering::Relaxed);
                    }
                    ready.push(idx, res);
                }
            }
        };

        // Acquire pool slot outside the GIL so concurrent Python batch callers never deadlock
        // on GIL vs pool lock ordering.
        let slot = py.detach(|| pool.acquire_slot());
        let mut scope = unsafe { pool.launch_scoped(slot, effective, &worker_fn) };

        let mut local_buf: Vec<(usize, Result<Vec<Rank>, EncodeSpecialError>)> =
            Vec::with_capacity(64);
        let mut best_err: Option<(usize, EncodeSpecialError)> = None;
        let mut build_err: Option<PyErr> = None;

        loop {
            let has_items = if ready.try_drain(&mut local_buf) {
                true
            } else {
                py.detach(|| ready.wait_and_drain(&mut local_buf))
            };
            if !has_items {
                break;
            }
            for (idx, item_res) in local_buf.drain(..) {
                match item_res {
                    Ok(toks) => {
                        if best_err.is_none() && build_err.is_none() {
                            match self.tokens_to_pylist(py, &toks) {
                                Ok(inner) => unsafe {
                                    outer.set_item(idx, inner.into_ptr());
                                },
                                Err(e) => {
                                    abort.store(true, Ordering::Relaxed);
                                    build_err = Some(e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        if best_err.as_ref().is_none_or(|(b, _)| idx < *b) {
                            best_err = Some((idx, e));
                        }
                    }
                }
            }
        }

        py.detach(|| pool.wait_for_workers());
        let worker_panic = scope.wait_and_clear();
        drop(scope);
        drop(ready);
        drop(refs);
        drop(owners);

        if let Some(payload) = worker_panic {
            drop(outer);
            panic::resume_unwind(payload);
        }
        if let Some((_, err)) = best_err {
            drop(outer);
            return Err(encode_special_err_to_py(py, err));
        }
        if let Some(err) = build_err {
            return Err(err);
        }
        Ok(unsafe { outer.into_bound(py) })
    }

    fn _encode_bytes<'py>(&self, py: Python<'py>, bytes: &[u8]) -> PyResult<Bound<'py, PyList>> {
        let tokens = py.detach(|| {
            match std::str::from_utf8(bytes) {
                // Straightforward case
                Ok(text) => self.encode_ordinary(text),
                // Oops, don't actually have UTF-8. But we need to do the regex splitting in
                // Unicode space, so we make our best guess at where we would have splits
                Err(e) => {
                    let text = unsafe { std::str::from_utf8_unchecked(&bytes[..e.valid_up_to()]) };
                    let (tokens, last_piece_token_len) = self
                        .encode_with_special_sets(text, &SpecialSet::None, &SpecialSet::None)
                        .unwrap();
                    let (mut tokens, last_piece_token_len) =
                        self._increase_last_piece_token_len(tokens, last_piece_token_len);

                    let mut unstable_bytes;
                    if !tokens.is_empty() && last_piece_token_len > 0 {
                        // Lop off the tokens from the last piece and run BPE on the remaining bytes
                        // This likely matches what models see better, e.g. if you assume we're
                        // dealing with truncated UTF-8 bytes.
                        // Niche, but note this may not be correct if we'd have had a regex
                        // split between the valid UTF-8 and the invalid bytes.
                        unstable_bytes = self
                            .decode_bytes(&tokens[tokens.len() - last_piece_token_len..])
                            .unwrap();
                        unstable_bytes.extend_from_slice(&bytes[e.valid_up_to()..]);

                        tokens.truncate(tokens.len() - last_piece_token_len);
                    } else {
                        unstable_bytes = bytes[e.valid_up_to()..].to_vec();
                    }

                    if !unstable_bytes.is_empty() {
                        self.encoder.encode_piece_into(&unstable_bytes, &mut tokens);
                    }
                    tokens
                }
            }
        });
        self.tokens_to_pylist(py, &tokens)
    }

    #[pyo3(name = "encode_with_unstable")]
    fn py_encode_with_unstable<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        allowed_special: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let allowed = parse_special_set(&self.special_matcher, allowed_special)?;
        let (tokens, completions): (Vec<Rank>, HashSet<Vec<Rank>>) = py.detach(|| {
            let allowed_strs: HashSet<&str> = match &allowed {
                SpecialSet::None => HashSet::new(),
                SpecialSet::All => self.special_tokens(),
                SpecialSet::Bits(bits) => (0..self.special_matcher.len())
                    .filter(|&i| bits.contains(i))
                    .map(|i| self.special_matcher.pattern(i))
                    .collect(),
            };
            self._encode_unstable_native(text, &allowed_strs)
        });
        let py_tokens = self.tokens_to_pylist(py, &tokens)?;
        let comps_vec: Vec<Vec<Rank>> = completions.into_iter().collect();
        let py_completions = self.batch_tokens_to_pylist(py, &comps_vec)?;
        Ok((py_tokens, py_completions))
    }

    fn encode_single_token(&self, piece: &[u8]) -> PyResult<Rank> {
        if let Some(token) = self.encoder.get(piece) {
            return Ok(token);
        }
        if let Ok(piece_str) = std::str::from_utf8(piece) {
            if let Some(token) = self.special_tokens_encoder.get(piece_str).copied() {
                return Ok(token);
            }
        }
        Err(PyErr::new::<exceptions::PyKeyError, _>(piece.to_owned()))
    }

    fn encode_single_piece<'py>(
        &self,
        py: Python<'py>,
        piece: &[u8],
    ) -> PyResult<Bound<'py, PyList>> {
        let mut tokens = Vec::new();
        self.encoder.encode_piece_into(piece, &mut tokens);
        self.tokens_to_pylist(py, &tokens)
    }

    // ====================
    // Decoding
    // ====================

    #[pyo3(name = "decode_bytes")]
    fn py_decode_bytes<'py>(
        &self,
        py: Python<'py>,
        tokens: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let tokens = extract_ranks(py, tokens)?;
        match py.detach(|| self.decode_bytes(&tokens)) {
            Ok(bytes) => Ok(PyBytes::new(py, &bytes)),
            Err(e) => Err(exceptions::PyKeyError::new_err(format!("{e}"))),
        }
    }

    #[pyo3(name = "_decode")]
    fn py_decode<'py>(
        &self,
        py: Python<'py>,
        tokens: &Bound<'py, PyAny>,
        errors: &str,
    ) -> PyResult<Bound<'py, PyString>> {
        let tokens = extract_ranks(py, tokens)?;
        let bytes = match py.detach(|| self.decode_bytes(&tokens)) {
            Ok(bytes) => bytes,
            Err(e) => return Err(exceptions::PyKeyError::new_err(format!("{e}"))),
        };
        let c_errors = CString::new(errors).ok();
        decode_utf8_to_pystr(py, &bytes, c_errors.as_ref(), errors)
    }

    #[pyo3(name = "decode_bytes_batch")]
    fn py_decode_bytes_batch<'py>(
        &self,
        py: Python<'py>,
        batch: &Bound<'py, PyAny>,
        num_threads: isize,
    ) -> PyResult<Bound<'py, PyList>> {
        let num_threads = parse_num_threads(num_threads)?;
        let (seqs, total_tokens) = extract_rank_batch(py, batch)?;
        let n = seqs.len();
        if n == 0 {
            return Ok(PyList::empty(py));
        }

        let res: Result<Vec<Vec<u8>>, DecodeKeyError> = py.detach(|| {
            parallel_try_map_indexed(
                n,
                num_threads,
                PARALLEL_MIN_DECODE_TOKENS,
                total_tokens,
                |i| seqs[i].len(),
                |i| self.decode_bytes(&seqs[i]),
            )
        });
        drop(seqs);

        let decoded = match res {
            Ok(v) => v,
            Err(e) => return Err(exceptions::PyKeyError::new_err(format!("{e}"))),
        };

        let len: ffi::Py_ssize_t = decoded
            .len()
            .try_into()
            .map_err(|_| exceptions::PyOverflowError::new_err("batch too large"))?;
        unsafe {
            let list_ptr = ffi::PyList_New(len);
            if list_ptr.is_null() {
                return Err(PyErr::fetch(py));
            }
            for (idx, bytes) in decoded.iter().enumerate() {
                let item_ptr = ffi::PyBytes_FromStringAndSize(
                    bytes.as_ptr() as *const c_char,
                    bytes.len() as ffi::Py_ssize_t,
                );
                if item_ptr.is_null() {
                    ffi::Py_DECREF(list_ptr);
                    return Err(PyErr::fetch(py));
                }
                pylist_set_new_item(list_ptr, idx, item_ptr);
            }
            Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked())
        }
    }

    #[pyo3(name = "decode_batch")]
    fn py_decode_batch<'py>(
        &self,
        py: Python<'py>,
        batch: &Bound<'py, PyAny>,
        errors: &str,
        num_threads: isize,
    ) -> PyResult<Bound<'py, PyList>> {
        let num_threads = parse_num_threads(num_threads)?;
        let (seqs, total_tokens) = extract_rank_batch(py, batch)?;
        let n = seqs.len();
        if n == 0 {
            return Ok(PyList::empty(py));
        }

        let res: Result<Vec<Vec<u8>>, DecodeKeyError> = py.detach(|| {
            parallel_try_map_indexed(
                n,
                num_threads,
                PARALLEL_MIN_DECODE_TOKENS,
                total_tokens,
                |i| seqs[i].len(),
                |i| self.decode_bytes(&seqs[i]),
            )
        });
        drop(seqs);

        let decoded = match res {
            Ok(v) => v,
            Err(e) => return Err(exceptions::PyKeyError::new_err(format!("{e}"))),
        };

        let c_errors = CString::new(errors).ok();
        let len: ffi::Py_ssize_t = decoded
            .len()
            .try_into()
            .map_err(|_| exceptions::PyOverflowError::new_err("batch too large"))?;
        unsafe {
            let list_ptr = ffi::PyList_New(len);
            if list_ptr.is_null() {
                return Err(PyErr::fetch(py));
            }
            for (idx, bytes) in decoded.iter().enumerate() {
                let py_str = match decode_utf8_to_pystr(py, bytes, c_errors.as_ref(), errors) {
                    Ok(s) => s,
                    Err(e) => {
                        ffi::Py_DECREF(list_ptr);
                        return Err(e);
                    }
                };
                pylist_set_new_item(list_ptr, idx, py_str.into_ptr());
            }
            Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked())
        }
    }

    fn decode_single_token_bytes(&self, py: Python, token: Rank) -> PyResult<Py<PyBytes>> {
        if let Some(bytes) = self.decoder.get_any(token) {
            return Ok(PyBytes::new(py, bytes).into());
        }
        Err(PyErr::new::<exceptions::PyKeyError, _>(token.to_string()))
    }

    // ====================
    // Miscellaneous
    // ====================

    fn token_byte_values(&self, py: Python) -> Vec<Py<PyBytes>> {
        self.sorted_token_bytes
            .iter()
            .map(|x| PyBytes::new(py, x).into())
            .collect()
    }
}

#[pyclass(frozen)]
struct TiktokenBuffer {
    tokens: Vec<Rank>,
}

#[pymethods]
impl TiktokenBuffer {
    // Based on https://github.com/PyO3/pyo3/blob/v0.22.2/tests/test_buffer_protocol.rs#L25
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err("View is null"));
        }
        if (flags & pyo3::ffi::PyBUF_WRITABLE) == pyo3::ffi::PyBUF_WRITABLE {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "Object is not writable",
            ));
        }
        unsafe {
            let view_ref = &mut *view;
            view_ref.obj = slf.clone().into_any().into_ptr();

            let data = &slf.borrow().tokens;
            view_ref.buf = data.as_ptr() as *mut std::os::raw::c_void;
            view_ref.len = (data.len() * std::mem::size_of::<Rank>()) as isize;
            view_ref.readonly = 1;
            view_ref.itemsize = std::mem::size_of::<Rank>() as isize;
            view_ref.format = if (flags & pyo3::ffi::PyBUF_FORMAT) == pyo3::ffi::PyBUF_FORMAT {
                let msg = std::ffi::CString::new("I").unwrap();
                msg.into_raw()
            } else {
                std::ptr::null_mut()
            };
            view_ref.ndim = 1;
            view_ref.shape = if (flags & pyo3::ffi::PyBUF_ND) == pyo3::ffi::PyBUF_ND {
                &mut view_ref.len
            } else {
                std::ptr::null_mut()
            };
            view_ref.strides = if (flags & pyo3::ffi::PyBUF_STRIDES) == pyo3::ffi::PyBUF_STRIDES {
                &mut view_ref.itemsize
            } else {
                std::ptr::null_mut()
            };
            view_ref.suboffsets = std::ptr::null_mut();
            view_ref.internal = std::ptr::null_mut();
        }

        Ok(())
    }

    unsafe fn __releasebuffer__(&self, view: *mut pyo3::ffi::Py_buffer) {
        // Note that Py_buffer doesn't have a Drop impl
        unsafe {
            let view_ref = &mut *view;
            if !view_ref.format.is_null() {
                std::mem::drop(std::ffi::CString::from_raw(view_ref.format));
            }
        }
    }
}

#[pymodule(gil_used = false)]
fn _tiktoken(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<CoreBPE>()?;
    Ok(())
}
