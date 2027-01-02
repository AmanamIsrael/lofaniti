//! C-ABI bindings for lofaniti (`liblofaniti.so` / `liblofaniti.a`).
//! Usable from C, C++, Go (cgo), Python (ctypes/cffi), Node/Bun FFI, Zig, Ruby, etc.

use std::os::raw::{c_char, c_int};
use std::slice;

use lofaniti::{Action, Config, Moderator, PolicyPreset};

#[repr(C)]
pub struct LofanitiVerdict {
    pub is_profane: u8,
    /// 0 = Allow, 1 = Flag, 2 = Block
    pub action: u8,
    /// 0 = None, 1 = Mild, 2 = Moderate, 3 = Severe
    pub severity: u8,
    /// 0 = Global, 1 = AfricanOrPidgin
    pub route: u8,
    pub score: f32,
    pub tier1_margin: f32,
    pub latency_ns: u64,
}

/// Create a new thread-safe `Moderator` handle with embedded weights.
/// `preset`: 0 = Balanced, 1 = Strict, 2 = Permissive.
#[no_mangle]
pub extern "C" fn lofaniti_new(preset: c_int) -> *mut Moderator {
    let p = match preset {
        1 => PolicyPreset::Strict,
        2 => PolicyPreset::Permissive,
        _ => PolicyPreset::Balanced,
    };
    match Moderator::embedded_with_config(Config::from_preset(p)) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Free a `Moderator` handle created by `lofaniti_new`.
///
/// # Safety
/// `handle` comes from `lofaniti_new` and is not used again. Null is fine.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_free(handle: *mut Moderator) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Check a UTF-8 buffer (`ptr`, `len`) with zero allocations on the C boundary.
/// Several threads may call this at the same time with one handle.
///
/// # Safety
/// `handle` comes from `lofaniti_new` and is not freed yet. `ptr` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_check(handle: *const Moderator, ptr: *const c_char, len: usize) -> LofanitiVerdict {
    if handle.is_null() || ptr.is_null() {
        return LofanitiVerdict {
            is_profane: 0,
            action: 0,
            severity: 0,
            route: 0,
            score: 0.0,
            tier1_margin: 0.0,
            latency_ns: 0,
        };
    }
    let m = &*handle;
    let bytes = slice::from_raw_parts(ptr as *const u8, len);
    // Zero-alloc Cow::Borrowed on valid UTF-8; falls back to lossy decoding on invalid bytes
    // instead of silently moderating "" and returning Allow.
    let text = String::from_utf8_lossy(bytes);
    let v = m.check(&text);
    LofanitiVerdict {
        is_profane: u8::from(v.is_profane),
        action: match v.action {
            Action::Allow => 0,
            Action::Flag => 1,
            Action::Block => 2,
        },
        severity: v.severity as u8,
        route: v.route as u8,
        score: v.score,
        tier1_margin: v.tier1_margin,
        latency_ns: v.latency_ns,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_handles_invalid_utf8_and_null() {
        let h = lofaniti_new(0);
        assert!(!h.is_null());

        // Invalid UTF-8 byte appended to profanity must NOT silently allow!
        let bad = b"fuck you\xff";
        let v = unsafe { lofaniti_check(h, bad.as_ptr() as *const c_char, bad.len()) };
        assert_eq!(v.is_profane, 1);
        assert_eq!(v.action, 2);

        let clean = b"hello friend";
        let v2 = unsafe { lofaniti_check(h, clean.as_ptr() as *const c_char, clean.len()) };
        assert_eq!(v2.is_profane, 0);
        assert_eq!(v2.action, 0);

        let v_null = unsafe { lofaniti_check(std::ptr::null(), clean.as_ptr() as *const c_char, clean.len()) };
        assert_eq!(v_null.is_profane, 0);

        unsafe { lofaniti_free(h) };
    }
}
