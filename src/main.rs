use std::cell::RefCell;
use std::collections::HashSet;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

/// A type-erased wrapper for a pointer that needs to be dropped.
struct RetiredPtr {
    ptr: *mut u8,
    deleter: unsafe fn(*mut u8),
}

impl RetiredPtr {
    /// Creates a new RetiredPtr. We store a custom deleter function
    /// that knows how to reconstruct the type `T` and drop it.
    unsafe fn new<T>(ptr: *mut T) -> Self {
        unsafe fn free_t<T>(ptr: *mut u8) {
            // Reconstruct the Box and let it drop, which frees the memory
            drop(unsafe { Box::from_raw(ptr as *mut T) });
        }

        RetiredPtr {
            ptr: ptr as *mut u8,
            deleter: free_t::<T>,
        }
    }
}

/// A single hazard record used by a thread to protect a pointer.
struct HazardRecord {
    active: AtomicBool,
    ptr: AtomicPtr<u8>,
}

impl HazardRecord {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            ptr: AtomicPtr::new(ptr::null_mut()),
        }
    }
}

// Global array of hazard pointers.
const MAX_HAZARD_RECORDS: usize = 64;
static HAZARD_RECORDS: [HazardRecord; MAX_HAZARD_RECORDS] =
    [const { HazardRecord::new() }; MAX_HAZARD_RECORDS];

thread_local! {
    /// Each thread keeps its own list of pointers it wants to free.
    static RETIRED_LIST: RefCell<Vec<RetiredPtr>> = const { RefCell::new(Vec::new()) };

    /// Thread-local cache of the hazard record this thread is currently using.
    static CURRENT_HAZARD: RefCell<Option<usize>> = const { RefCell::new(None) };
}

/// Acquires a hazard record for the current thread.
fn acquire_hazard_record() -> usize {
    CURRENT_HAZARD.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(idx) = *cache {
            return idx;
        }

        // Scan the global array for an inactive record and claim it
        for (i, record) in HAZARD_RECORDS.iter().enumerate() {
            if !record.active.swap(true, Ordering::SeqCst) {
                *cache = Some(i);
                return i;
            }
        }
        panic!("Out of hazard records!");
    })
}

/// Protects a pointer from being freed while we are reading it.
pub fn protect<T>(atomic_ptr: &AtomicPtr<T>) -> *mut T {
    let idx = acquire_hazard_record();
    let record = &HAZARD_RECORDS[idx];

    let mut old_ptr = atomic_ptr.load(Ordering::Acquire);

    loop {
        // Announce the pointer we want to read
        record.ptr.store(old_ptr as *mut u8, Ordering::SeqCst);

        let current_ptr = atomic_ptr.load(Ordering::Acquire);
        if old_ptr == current_ptr {
            return old_ptr; // Safe to read!
        }

        // If it changed, retry with the new pointer
        old_ptr = current_ptr;
    }
}

/// Releases the hazard record when the thread is done reading.
pub fn clear_hazard() {
    CURRENT_HAZARD.with(|cache| {
        if let Some(idx) = *cache.borrow() {
            HAZARD_RECORDS[idx]
                .ptr
                .store(ptr::null_mut(), Ordering::Release);
        }
    });
}

/// Marks a pointer for deletion. It will be freed later when no hazard pointers reference it.
pub unsafe fn retire<T>(ptr: *mut T) {
    if ptr.is_null() {
        return;
    }

    RETIRED_LIST.with(|list| {
        let mut list = list.borrow_mut();
        list.push(unsafe { RetiredPtr::new(ptr) });

        if list.len() >= 32 {
            scan(&mut list);
        }
    });
}

/// The Garbage Collector scans active hazard pointers and drops retired pointers that are no longer protected.
fn scan(retired: &mut Vec<RetiredPtr>) {
    // 1. Collect all currently protected pointers
    let mut protected_ptrs = HashSet::new();
    for record in HAZARD_RECORDS.iter() {
        if record.active.load(Ordering::Acquire) {
            let p = record.ptr.load(Ordering::Acquire);
            if !p.is_null() {
                protected_ptrs.insert(p);
            }
        }
    }

    // 2. Filter the retired list.
    // If a pointer is in the protected set, keep it.
    // If it's NOT protected, we can safely drop it.
    let mut still_retired = Vec::new();

    for r in retired.drain(..) {
        if protected_ptrs.contains(&r.ptr) {
            still_retired.push(r);
        } else {
            // SAFETY: No thread is looking at this pointer anymore.
            unsafe {
                (r.deleter)(r.ptr);
            }
        }
    }

    *retired = still_retired;
}

fn main() {
    // 1. Initialise our shared lock-free data.
    // We allocate a value (100) on the heap, get a raw pointer, and wrap it in an AtomicPtr.
    let initial_ptr = Box::into_raw(Box::new(100_usize));
    let shared_data = Arc::new(AtomicPtr::new(initial_ptr));

    let mut handles = vec![];

    // 2. Spawn multiple READER threads
    for reader_id in 0..3 {
        let shared_data_clone = Arc::clone(&shared_data);

        handles.push(thread::spawn(move || {
            for _ in 0..5 {
                // Protect the pointer before reading it!
                let safe_ptr = protect(&shared_data_clone);

                if !safe_ptr.is_null() {
                    // SAFETY: The hazard pointer guarantees the memory won't be freed
                    // while we are looking at it, even if a writer swaps it out.
                    unsafe {
                        println!("Reader {} sees value: {}", reader_id, *safe_ptr);
                    }
                }

                // We are done reading. Release our hazard record so the GC can clean it up later.
                clear_hazard();

                thread::sleep(Duration::from_millis(10));
            }
        }));
    }

    // 3. Spawn a single WRITER thread
    let shared_data_writer = Arc::clone(&shared_data);
    handles.push(thread::spawn(move || {
        for i in 1..=5 {
            thread::sleep(Duration::from_millis(15));

            // Allocate a new value on the heap
            let new_value = i * 200;
            let new_ptr = Box::into_raw(Box::new(new_value));

            // Atomically swap the old pointer with our new one
            let old_ptr = shared_data_writer.swap(new_ptr, Ordering::SeqCst);

            println!("Writer updated value to {}", new_value);

            // SAFETY: We have unlinked `old_ptr` from the shared state.
            // We hand it to the hazard pointer system to free it ONLY when all readers are done with it.
            unsafe {
                retire(old_ptr);
            }
        }
    }));

    // Wait for all threads to finish
    for handle in handles {
        handle.join().unwrap();
    }

    // 4. Final Cleanup
    // The very last pointer left in the AtomicPtr was never retired, so we must clean it up manually.
    let final_ptr = shared_data.swap(std::ptr::null_mut(), Ordering::SeqCst);
    if !final_ptr.is_null() {
        unsafe {
            drop(Box::from_raw(final_ptr));
        }
    }

    println!("Execution complete. Memory safely reclaimed!");
}
