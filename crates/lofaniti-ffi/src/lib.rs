//! C-ABI bindings for lofaniti (`liblofaniti.so` / `liblofaniti.a`).
//! Usable from C, C++, Go (cgo), Python (ctypes/cffi), Node/Bun FFI, Zig, Ruby, etc.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use lofaniti::{Action, Config, Moderator, PolicyPreset, Tier, Verdict};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LofanitiVerdict {
    pub is_profane: u8,
    /// 0 = Allow, 1 = Flag, 2 = Block
    pub action: u8,
    /// 0 = None, 1 = Mild, 2 = Moderate, 3 = Severe
    pub severity: u8,
    /// 0 = CustomBlocklist, 1 = Tier0Word, 2 = Tier0Phrase, 3 = Tier0Obfuscation, 4 = Tier1Multilingual
    pub tier: u8,
    /// 0 = Global, 1 = AfricanOrPidgin
    pub route: u8,
    pub _reserved: [u8; 3],
    pub score: f32,
    pub tier1_margin: f32,
    pub latency_ns: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LofanitiConfig {
    pub preset: c_int,
    pub flag_threshold: f32,
    pub block_threshold: f32,
    pub enable_tier0: c_int,
    pub allowlist_csv: *const c_char,
    pub blocklist_csv: *const c_char,
}

fn parse_preset(preset: c_int) -> Option<PolicyPreset> {
    match preset {
        0 => Some(PolicyPreset::Balanced),
        1 => Some(PolicyPreset::Strict),
        2 => Some(PolicyPreset::Permissive),
        _ => None,
    }
}

unsafe fn parse_csv_list(ptr: *const c_char) -> Option<Vec<String>> {
    if ptr.is_null() {
        return Some(Vec::new());
    }
    let s = CStr::from_ptr(ptr).to_str().ok()?;
    Some(s.split(',').map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect())
}

unsafe fn build_config(cfg: &LofanitiConfig) -> Option<Config> {
    let preset = parse_preset(cfg.preset)?;
    if cfg.flag_threshold.is_nan() || cfg.block_threshold.is_nan() {
        return None;
    }
    let mut out = Config::from_preset(preset);
    if cfg.flag_threshold >= 0.0 {
        out.flag_threshold = cfg.flag_threshold;
    }
    if cfg.block_threshold >= 0.0 {
        out.block_threshold = cfg.block_threshold;
    }
    out.enable_tier0 = cfg.enable_tier0 != 0;
    out.extra_allowlist.extend(parse_csv_list(cfg.allowlist_csv)?);
    out.extra_blocklist.extend(parse_csv_list(cfg.blocklist_csv)?);
    Some(out)
}

fn verdict_to_c(v: &Verdict) -> LofanitiVerdict {
    LofanitiVerdict {
        is_profane: u8::from(v.is_profane),
        action: match v.action {
            Action::Allow => 0,
            Action::Flag => 1,
            Action::Block => 2,
        },
        severity: v.severity as u8,
        tier: match v.tier {
            Tier::CustomBlocklist => 0,
            Tier::Tier0Word => 1,
            Tier::Tier0Phrase => 2,
            Tier::Tier0Obfuscation => 3,
            Tier::Tier1Multilingual => 4,
        },
        route: v.route as u8,
        _reserved: [0; 3],
        score: v.score,
        tier1_margin: v.tier1_margin,
        latency_ns: v.latency_ns,
    }
}

/// Return a default `LofanitiConfig` for `preset` (0 = Balanced, 1 = Strict, 2 = Permissive).
/// Sets `preset = -1` when `preset` is invalid.
#[no_mangle]
pub extern "C" fn lofaniti_config_default(preset: c_int) -> LofanitiConfig {
    let valid = parse_preset(preset).is_some();
    LofanitiConfig {
        preset: if valid { preset } else { -1 },
        flag_threshold: -1.0,
        block_threshold: -1.0,
        enable_tier0: 1,
        allowlist_csv: ptr::null(),
        blocklist_csv: ptr::null(),
    }
}

/// Create a new thread-safe `Moderator` handle with embedded weights.
/// `preset`: 0 = Balanced, 1 = Strict, 2 = Permissive. Returns NULL on invalid preset.
#[no_mangle]
pub extern "C" fn lofaniti_new(preset: c_int) -> *mut Moderator {
    catch_unwind(|| {
        let Some(p) = parse_preset(preset) else {
            return ptr::null_mut();
        };
        match Moderator::embedded_with_config(Config::from_preset(p)) {
            Ok(m) => Box::into_raw(Box::new(m)),
            Err(_) => ptr::null_mut(),
        }
    })
    .unwrap_or(ptr::null_mut())
}

/// Create a `Moderator` with custom thresholds and allow/blocklists. Returns NULL on invalid config.
///
/// # Safety
/// `config` must be NULL or a valid readable `LofanitiConfig` whose non-NULL string pointers are
/// valid NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_new_with_config(config: *const LofanitiConfig) -> *mut Moderator {
    catch_unwind(AssertUnwindSafe(|| {
        let cfg = match config.as_ref() {
            Some(c) => match build_config(c) {
                Some(cfg) => cfg,
                None => return ptr::null_mut(),
            },
            None => Config::default(),
        };
        match Moderator::embedded_with_config(cfg) {
            Ok(m) => Box::into_raw(Box::new(m)),
            Err(_) => ptr::null_mut(),
        }
    }))
    .unwrap_or(ptr::null_mut())
}

/// Load weights from a directory (`terms.tsv`, `tier1_1m.bin`, `router_8k.bin`).
/// `config` may be NULL for balanced defaults. Returns NULL on error.
///
/// # Safety
/// `weights_dir` must be a valid NUL-terminated UTF-8 path. `config` must be NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_new_from_dir(
    weights_dir: *const c_char,
    config: *const LofanitiConfig,
) -> *mut Moderator {
    catch_unwind(AssertUnwindSafe(|| {
        if weights_dir.is_null() {
            return ptr::null_mut();
        }
        let Ok(dir) = CStr::from_ptr(weights_dir).to_str() else {
            return ptr::null_mut();
        };
        let cfg = match config.as_ref() {
            Some(c) => match build_config(c) {
                Some(cfg) => cfg,
                None => return ptr::null_mut(),
            },
            None => Config::default(),
        };
        match Moderator::from_dir(dir, cfg) {
            Ok(m) => Box::into_raw(Box::new(m)),
            Err(_) => ptr::null_mut(),
        }
    }))
    .unwrap_or(ptr::null_mut())
}

/// Free a `Moderator` handle created by `lofaniti_new*`.
///
/// # Safety
/// `handle` comes from `lofaniti_new*` and is not used again. Null is fine.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_free(handle: *mut Moderator) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}

/// Return the total loaded weights size in bytes, or 0 if `handle` is NULL.
///
/// # Safety
/// `handle` must be NULL or a live handle from `lofaniti_new*`.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_weights_bytes(handle: *const Moderator) -> usize {
    catch_unwind(AssertUnwindSafe(|| if handle.is_null() { 0 } else { (&*handle).weights_byte_size() })).unwrap_or(0)
}

unsafe fn check_inner(
    handle: *const Moderator,
    ptr: *const c_char,
    len: usize,
    matched_buf: *mut c_char,
    matched_cap: usize,
    matched_len_out: *mut usize,
) -> LofanitiVerdict {
    if !matched_len_out.is_null() {
        *matched_len_out = 0;
    }
    if !matched_buf.is_null() && matched_cap > 0 {
        *matched_buf = 0;
    }
    if handle.is_null() || (ptr.is_null() && len > 0) {
        return LofanitiVerdict::default();
    }
    let m = &*handle;
    let bytes = if len == 0 { &[] } else { slice::from_raw_parts(ptr as *const u8, len) };
    // Zero-alloc Cow::Borrowed on valid UTF-8; lossy decode on invalid bytes so abuse is never skipped.
    let text = String::from_utf8_lossy(bytes);
    let v = m.check(&text);
    if let Some(ref matched) = v.matched {
        if !matched_len_out.is_null() {
            *matched_len_out = matched.len();
        }
        if !matched_buf.is_null() && matched_cap > 0 {
            let mut copy_len = matched.len().min(matched_cap - 1);
            while copy_len > 0 && !matched.is_char_boundary(copy_len) {
                copy_len -= 1;
            }
            ptr::copy_nonoverlapping(matched.as_ptr(), matched_buf as *mut u8, copy_len);
            *(matched_buf as *mut u8).add(copy_len) = 0;
        }
    }
    verdict_to_c(&v)
}

/// Check a UTF-8 buffer (`ptr`, `len`) with zero allocations on the C boundary.
/// Several threads may call this at the same time with one handle.
///
/// # Safety
/// `handle` comes from `lofaniti_new*` and is not freed yet. `ptr` points to `len` readable bytes
/// (may be NULL when `len == 0`).
#[no_mangle]
pub unsafe extern "C" fn lofaniti_check(handle: *const Moderator, ptr: *const c_char, len: usize) -> LofanitiVerdict {
    catch_unwind(AssertUnwindSafe(|| check_inner(handle, ptr, len, ptr::null_mut(), 0, ptr::null_mut())))
        .unwrap_or_default()
}

/// Check a UTF-8 buffer and copy the matched term (if any) into `matched_buf` as a NUL-terminated
/// UTF-8 string. Writes the full byte length of the matched term to `matched_len_out` if non-NULL.
///
/// # Safety
/// `handle` comes from `lofaniti_new*`. `ptr` points to `len` readable bytes (or NULL if `len == 0`).
/// `matched_buf` (if non-NULL) must point to `matched_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lofaniti_check_with_matched(
    handle: *const Moderator,
    ptr: *const c_char,
    len: usize,
    matched_buf: *mut c_char,
    matched_cap: usize,
    matched_len_out: *mut usize,
) -> LofanitiVerdict {
    catch_unwind(AssertUnwindSafe(|| check_inner(handle, ptr, len, matched_buf, matched_cap, matched_len_out)))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn test_ffi_handles_invalid_utf8_null_and_invalid_preset() {
        assert!(lofaniti_new(-1).is_null());
        assert!(lofaniti_new(99).is_null());
        assert_eq!(lofaniti_config_default(99).preset, -1);

        let h = lofaniti_new(0);
        assert!(!h.is_null());
        assert!(unsafe { lofaniti_weights_bytes(h) } > 1_000_000);
        assert_eq!(unsafe { lofaniti_weights_bytes(ptr::null()) }, 0);

        // Invalid UTF-8 byte appended to profanity must NOT silently allow!
        let bad = b"fuck you\xff";
        let v = unsafe { lofaniti_check(h, bad.as_ptr() as *const c_char, bad.len()) };
        assert_eq!((v.is_profane, v.action, v.tier), (1, 2, 1));

        let phrase = b"thunder fire your papa";
        let vp = unsafe { lofaniti_check(h, phrase.as_ptr() as *const c_char, phrase.len()) };
        assert_eq!((vp.is_profane, vp.action, vp.tier), (1, 2, 2));

        let clean = b"hello friend";
        let v2 = unsafe { lofaniti_check(h, clean.as_ptr() as *const c_char, clean.len()) };
        assert_eq!((v2.is_profane, v2.action, v2.tier), (0, 0, 4));

        // Empty slice with NULL pointer is safe
        let v_empty = unsafe { lofaniti_check(h, ptr::null(), 0) };
        assert_eq!(v_empty.is_profane, 0);

        let v_null = unsafe { lofaniti_check(ptr::null(), clean.as_ptr() as *const c_char, clean.len()) };
        assert_eq!(v_null.is_profane, 0);

        unsafe { lofaniti_free(h) };
    }

    #[test]
    fn test_ffi_config_lists_matched_and_from_dir() {
        let allow = CString::new("nigger, fuck").unwrap();
        let block = CString::new("zorbo coin, 傻瓜").unwrap();
        let mut cfg = lofaniti_config_default(2); // Permissive
        cfg.allowlist_csv = allow.as_ptr();
        cfg.blocklist_csv = block.as_ptr();

        let h = unsafe { lofaniti_new_with_config(&cfg) };
        assert!(!h.is_null());

        let mut buf = [0 as c_char; 64];
        let mut mlen = 0usize;
        let msg = b"buy ZORBO coin now";
        let v = unsafe {
            lofaniti_check_with_matched(
                h,
                msg.as_ptr() as *const c_char,
                msg.len(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut mlen,
            )
        };
        assert_eq!((v.is_profane, v.action, v.tier), (1, 2, 0));
        assert_eq!(mlen, "zorbo coin".len());
        let matched = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert_eq!(matched, "zorbo coin");

        // UTF-8 char-boundary truncation when caller buffer is small (傻瓜 is 6 bytes, 3 bytes each)
        let mut small = [0 as c_char; 5];
        let cjk = "你真是个傻瓜吧".as_bytes();
        let vc = unsafe {
            lofaniti_check_with_matched(
                h,
                cjk.as_ptr() as *const c_char,
                cjk.len(),
                small.as_mut_ptr(),
                small.len(),
                &mut mlen,
            )
        };
        assert_eq!((vc.action, vc.tier), (2, 0));
        assert_eq!(mlen, "傻瓜".len());
        assert_eq!(unsafe { CStr::from_ptr(small.as_ptr()) }.to_str().unwrap(), "傻");

        // Allowlist overrides built-in list
        let allowed = b"nigger";
        let va = unsafe { lofaniti_check(h, allowed.as_ptr() as *const c_char, allowed.len()) };
        assert_ne!(va.action, 2);

        // Invalid thresholds & empty/punct list entries fail closed
        let mut bad_cfg = lofaniti_config_default(0);
        bad_cfg.flag_threshold = 0.8;
        bad_cfg.block_threshold = 0.4;
        assert!(unsafe { lofaniti_new_with_config(&bad_cfg) }.is_null());

        let bad_list = CString::new("!!!").unwrap();
        let mut bad_list_cfg = lofaniti_config_default(0);
        bad_list_cfg.blocklist_csv = bad_list.as_ptr();
        assert!(unsafe { lofaniti_new_with_config(&bad_list_cfg) }.is_null());

        // External weights directory loading
        let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../lofaniti/weights")).unwrap();
        let h_dir = unsafe { lofaniti_new_from_dir(dir.as_ptr(), ptr::null()) };
        assert!(!h_dir.is_null());
        let p = b"thunder fire your papa";
        let vp = unsafe { lofaniti_check(h_dir, p.as_ptr() as *const c_char, p.len()) };
        assert_eq!((vp.action, vp.tier), (2, 2));

        let missing = CString::new("/nonexistent/lofaniti/weights").unwrap();
        assert!(unsafe { lofaniti_new_from_dir(missing.as_ptr(), ptr::null()) }.is_null());

        unsafe {
            lofaniti_free(h);
            lofaniti_free(h_dir);
        }
    }
}
