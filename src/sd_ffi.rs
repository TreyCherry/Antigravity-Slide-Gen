use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use image::RgbImage;

#[repr(C)]
struct SdCtx {
    _private: [u8; 0],
}

#[repr(C)]
struct SdOpt {
    _private: [u8; 0],
}

#[repr(C)]
struct SdResult {
    _private: [u8; 0],
}

#[repr(C)]
struct SdTensor {
    _private: [u8; 0],
}

const SD_STATUS_OK: i32 = 0;
const SD_STATUS_CANCELLED: i32 = 10;

const SD_CANCEL_ALL: i32 = 0;
const SD_CANCEL_RESET: i32 = 2;

const SD_LOG_WARN: i32 = 3;
const SD_LOG_ERROR: i32 = 4;

type ProgressCb = extern "C" fn(step: i32, steps: i32, time: f32, data: *mut c_void);
type LogCb = extern "C" fn(level: i32, text: *const c_char, data: *mut c_void);

extern "C" {
    fn sd_get_last_error() -> *const c_char;

    fn sd_ctx_opt_create() -> *mut SdOpt;
    fn sd_img_gen_opt_create() -> *mut SdOpt;
    fn sd_opt_free(params: *mut SdOpt);

    fn sd_opt_set_bool(params: *mut SdOpt, key: *const c_char, value: bool) -> i32;
    fn sd_opt_set_int(params: *mut SdOpt, key: *const c_char, value: i64) -> i32;
    fn sd_opt_set_float(params: *mut SdOpt, key: *const c_char, value: f64) -> i32;
    fn sd_opt_set_string(params: *mut SdOpt, key: *const c_char, value: *const c_char) -> i32;

    fn sd_ctx_create(params: *const SdOpt, ctx_out: *mut *mut SdCtx) -> i32;
    fn sd_ctx_free(ctx: *mut SdCtx);

    fn sd_generate_image(
        ctx: *mut SdCtx,
        params: *const SdOpt,
        result_out: *mut *mut SdResult,
    ) -> i32;
    fn sd_cancel_generation(ctx: *mut SdCtx, mode: i32);

    fn sd_result_get_image_count(result: *const SdResult) -> usize;
    fn sd_result_get_image(result: *const SdResult, index: usize) -> *const SdTensor;
    fn sd_result_free(result: *mut SdResult);

    fn sd_tensor_rank(tensor: *const SdTensor) -> usize;
    fn sd_tensor_dim(tensor: *const SdTensor, axis: usize) -> i64;
    fn sd_tensor_byte_size(tensor: *const SdTensor) -> usize;
    fn sd_tensor_data(tensor: *const SdTensor) -> *const u8;

    fn sd_set_progress_callback(cb: Option<ProgressCb>, data: *mut c_void);
    fn sd_set_log_callback(cb: Option<LogCb>, data: *mut c_void);
}

#[derive(Default)]
struct LogBuffer {
    verbose: bool,
    recent_errors: Vec<String>,
    recent_all: Vec<String>,
}

fn log_buffer() -> &'static Mutex<LogBuffer> {
    static BUF: OnceLock<Mutex<LogBuffer>> = OnceLock::new();
    BUF.get_or_init(|| Mutex::new(LogBuffer::default()))
}

pub fn clear_captured_logs() {
    if let Ok(mut buf) = log_buffer().lock() {
        buf.recent_errors.clear();
        buf.recent_all.clear();
    }
}

pub fn captured_log_dump() -> String {
    if let Ok(buf) = log_buffer().lock() {
        buf.recent_all.join("\n")
    } else {
        String::new()
    }
}

fn last_captured_error() -> Option<String> {
    log_buffer()
        .lock()
        .ok()
        .and_then(|buf| buf.recent_errors.last().cloned())
}

extern "C" fn capture_log_cb(level: i32, text: *const c_char, _data: *mut c_void) {
    if text.is_null() {
        return;
    }
    let raw = unsafe { CStr::from_ptr(text).to_string_lossy() };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut buf) = log_buffer().lock() {
        if buf.verbose {
            eprint!("{raw}");
        }
        if buf.recent_all.len() >= 120 {
            buf.recent_all.remove(0);
        }
        buf.recent_all.push(trimmed.to_string());
        if level >= SD_LOG_WARN {
            if buf.recent_errors.len() >= 20 {
                buf.recent_errors.remove(0);
            }
            if level >= SD_LOG_ERROR || buf.recent_errors.is_empty() {
                buf.recent_errors.push(trimmed.to_string());
            }
        }
    }
}

pub fn configure_logging(verbose: bool) {
    if let Ok(mut buf) = log_buffer().lock() {
        buf.verbose = verbose;
    }
    unsafe {
        sd_set_log_callback(Some(capture_log_cb), ptr::null_mut());
    }
}

fn last_error_string() -> String {
    let api_err = unsafe {
        let ptr = sd_get_last_error();
        if ptr.is_null() {
            "unknown stable-diffusion.cpp error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    if let Some(detail) = last_captured_error() {
        if !api_err.contains(&detail) {
            return format!("{api_err} ({detail})");
        }
    }
    api_err
}

fn check_status(status: i32, context: &str) -> Result<(), String> {
    if status == SD_STATUS_OK {
        Ok(())
    } else {
        Err(format!("{context} (status {status}): {}", last_error_string()))
    }
}

struct OptGuard(NonNull<SdOpt>);

impl OptGuard {
    fn new_ctx() -> Result<Self, String> {
        let ptr = unsafe { sd_ctx_opt_create() };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| "sd_ctx_opt_create failed (out of memory)".to_string())
    }

    fn new_img_gen() -> Result<Self, String> {
        let ptr = unsafe { sd_img_gen_opt_create() };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| "sd_img_gen_opt_create failed (out of memory)".to_string())
    }

    fn set_str(&mut self, key: &str, value: &str) -> Result<(), String> {
        let c_key = CString::new(key).map_err(|e| format!("invalid key {key}: {e}"))?;
        let c_val = CString::new(value).map_err(|e| format!("invalid value for {key}: {e}"))?;
        let st = unsafe { sd_opt_set_string(self.0.as_ptr(), c_key.as_ptr(), c_val.as_ptr()) };
        check_status(st, &format!("set {key}"))
    }

    fn set_int(&mut self, key: &str, value: i64) -> Result<(), String> {
        let c_key = CString::new(key).map_err(|e| format!("invalid key {key}: {e}"))?;
        let st = unsafe { sd_opt_set_int(self.0.as_ptr(), c_key.as_ptr(), value) };
        check_status(st, &format!("set {key}"))
    }

    fn set_float(&mut self, key: &str, value: f64) -> Result<(), String> {
        let c_key = CString::new(key).map_err(|e| format!("invalid key {key}: {e}"))?;
        let st = unsafe { sd_opt_set_float(self.0.as_ptr(), c_key.as_ptr(), value) };
        check_status(st, &format!("set {key}"))
    }

    fn set_bool(&mut self, key: &str, value: bool) -> Result<(), String> {
        let c_key = CString::new(key).map_err(|e| format!("invalid key {key}: {e}"))?;
        let st = unsafe { sd_opt_set_bool(self.0.as_ptr(), c_key.as_ptr(), value) };
        check_status(st, &format!("set {key}"))
    }

    fn as_ptr(&self) -> *const SdOpt {
        self.0.as_ptr()
    }
}

impl Drop for OptGuard {
    fn drop(&mut self) {
        unsafe { sd_opt_free(self.0.as_ptr()) };
    }
}

struct ResultGuard(NonNull<SdResult>);

impl Drop for ResultGuard {
    fn drop(&mut self) {
        unsafe { sd_result_free(self.0.as_ptr()) };
    }
}

struct ProgressGuard {
    _boxed: Box<Box<dyn FnMut(i32, i32, f32) + Send>>,
}

impl ProgressGuard {
    fn install<F>(cb: F) -> Self
    where
        F: FnMut(i32, i32, f32) + Send + 'static,
    {
        extern "C" fn trampoline(step: i32, steps: i32, time: f32, data: *mut c_void) {
            if data.is_null() {
                return;
            }
            let cb_ref = unsafe { &mut *(data as *mut Box<dyn FnMut(i32, i32, f32) + Send>) };
            cb_ref(step, steps, time);
        }

        let mut boxed: Box<Box<dyn FnMut(i32, i32, f32) + Send>> = Box::new(Box::new(cb));
        let raw_ptr = (&mut *boxed) as *mut Box<dyn FnMut(i32, i32, f32) + Send> as *mut c_void;
        unsafe { sd_set_progress_callback(Some(trampoline), raw_ptr) };
        Self { _boxed: boxed }
    }
}

impl Drop for ProgressGuard {
    fn drop(&mut self) {
        unsafe { sd_set_progress_callback(None, ptr::null_mut()) };
    }
}

/// Wrapper around the raw context pointer so we can safely share cancellation
/// across threads without any risk of use-after-free.
struct RawCtxPtr(NonNull<SdCtx>);

unsafe impl Send for RawCtxPtr {}
unsafe impl Sync for RawCtxPtr {}

#[derive(Clone)]
pub struct CancelHandle {
    inner: Arc<RwLock<Option<RawCtxPtr>>>,
}

impl CancelHandle {
    pub fn cancel(&self) {
        if let Ok(guard) = self.inner.read() {
            if let Some(raw) = guard.as_ref() {
                unsafe { sd_cancel_generation(raw.0.as_ptr(), SD_CANCEL_ALL) };
            }
        }
    }
}

pub enum GenerateOutcome {
    Image(RgbImage),
    Cancelled,
}

pub struct SdContext {
    inner: Arc<RwLock<Option<RawCtxPtr>>>,
}

impl SdContext {
    pub fn new(model_path: &Path, taesd_path: &Path, n_threads: i32) -> Result<Self, String> {
        clear_captured_logs();
        let model_str = model_path
            .to_str()
            .ok_or_else(|| "model path is not valid UTF-8".to_string())?;
        let taesd_str = taesd_path
            .to_str()
            .ok_or_else(|| "taesd path is not valid UTF-8".to_string())?;

        let mut opt = OptGuard::new_ctx()?;
        opt.set_str("model_path", model_str)?;
        opt.set_str("taesd_path", taesd_str)?;
        opt.set_int("n_threads", i64::from(n_threads))?;
        opt.set_bool("enable_mmap", true)?;
        // Keep eager_load=false so auto_fit streams/evicts phases cleanly on low-RAM laptops.
        opt.set_bool("eager_load", false)?;

        let mut ctx_ptr: *mut SdCtx = ptr::null_mut();
        let status = unsafe { sd_ctx_create(opt.as_ptr(), &mut ctx_ptr) };
        check_status(status, "sd_ctx_create")?;

        let nn = NonNull::new(ctx_ptr)
            .ok_or_else(|| "sd_ctx_create returned null context".to_string())?;
        Ok(Self {
            inner: Arc::new(RwLock::new(Some(RawCtxPtr(nn)))),
        })
    }

    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle {
            inner: Arc::clone(&self.inner),
        }
    }

    pub fn generate_image<F>(
        &self,
        prompt: &str,
        width: u32,
        height: u32,
        steps: u32,
        cfg_scale: f64,
        sample_method: &str,
        on_progress: F,
    ) -> Result<GenerateOutcome, String>
    where
        F: FnMut(i32, i32, f32) + Send + 'static,
    {
        clear_captured_logs();
        let mut opt = OptGuard::new_img_gen()?;
        opt.set_str("prompt", prompt)?;
        opt.set_int("width", i64::from(width))?;
        opt.set_int("height", i64::from(height))?;
        opt.set_int("sample.steps", i64::from(steps))?;
        opt.set_float("sample.guidance.txt_cfg", cfg_scale)?;
        opt.set_str("sample.method", sample_method)?;
        opt.set_int("seed", -1)?;

        let guard = self
            .inner
            .read()
            .map_err(|_| "context lock poisoned".to_string())?;
        let raw = guard
            .as_ref()
            .ok_or_else(|| "context has been freed".to_string())?;

        // Reset any stale cancel flag from a prior superseded request.
        unsafe { sd_cancel_generation(raw.0.as_ptr(), SD_CANCEL_RESET) };

        let _progress_guard = ProgressGuard::install(on_progress);

        let mut result_ptr: *mut SdResult = ptr::null_mut();
        let status = unsafe { sd_generate_image(raw.0.as_ptr(), opt.as_ptr(), &mut result_ptr) };
        if status == SD_STATUS_CANCELLED {
            return Ok(GenerateOutcome::Cancelled);
        }
        check_status(status, "sd_generate_image")?;

        let result = ResultGuard(
            NonNull::new(result_ptr)
                .ok_or_else(|| "sd_generate_image returned null result".to_string())?,
        );

        let count = unsafe { sd_result_get_image_count(result.0.as_ptr()) };
        if count == 0 {
            return Err("sd_generate_image returned zero images".to_string());
        }

        let tensor = unsafe { sd_result_get_image(result.0.as_ptr(), 0) };
        if tensor.is_null() {
            return Err("sd_result_get_image returned null tensor".to_string());
        }

        let rank = unsafe { sd_tensor_rank(tensor) };
        if rank != 3 {
            return Err(format!("unexpected image tensor rank: {rank}"));
        }

        // stable-diffusion.cpp tensor layout: U8 [channels, width, height]
        let channels = unsafe { sd_tensor_dim(tensor, 0) } as usize;
        let out_w = unsafe { sd_tensor_dim(tensor, 1) } as usize;
        let out_h = unsafe { sd_tensor_dim(tensor, 2) } as usize;
        let byte_size = unsafe { sd_tensor_byte_size(tensor) };
        let data_ptr = unsafe { sd_tensor_data(tensor) };

        if data_ptr.is_null() || byte_size < channels * out_w * out_h {
            return Err("invalid image tensor buffer".to_string());
        }

        let slice = unsafe { std::slice::from_raw_parts(data_ptr, channels * out_w * out_h) };
        let rgb_bytes = match channels {
            3 => slice.to_vec(),
            4 => slice
                .chunks_exact(4)
                .flat_map(|px| [px[0], px[1], px[2]])
                .collect(),
            _ => return Err(format!("unsupported channel count: {channels}")),
        };

        let img = RgbImage::from_raw(out_w as u32, out_h as u32, rgb_bytes)
            .ok_or_else(|| "failed to construct RgbImage from generated buffer".to_string())?;
        Ok(GenerateOutcome::Image(img))
    }
}

impl Drop for SdContext {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.write() {
            if let Some(raw) = guard.take() {
                unsafe { sd_ctx_free(raw.0.as_ptr()) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    #[ignore]
    fn smoke_real_generation() {
        configure_logging(true);
        let model = PathBuf::from(
            std::env::var("GENSLIDE_MODEL_PATH").expect("set GENSLIDE_MODEL_PATH"),
        );
        let taesd = PathBuf::from(
            std::env::var("GENSLIDE_TAESD_PATH").expect("set GENSLIDE_TAESD_PATH"),
        );
        let ctx = SdContext::new(&model, &taesd, 2).expect("SdContext::new failed");
        let outcome = ctx
            .generate_image(
                "Sci-fi photo, robot working on laptop",
                512,
                512,
                2,
                1.0,
                "euler_a",
                |step, steps, t| eprintln!("PROGRESS {step}/{steps} ({t:.2}s)"),
            )
            .expect("generate_image failed");
        match outcome {
            GenerateOutcome::Image(img) => {
                assert_eq!(img.dimensions(), (512, 512));
                if let Ok(out) = std::env::var("GENSLIDE_SMOKE_OUT") {
                    img.save(&out).expect("failed to save smoke image");
                }
            }
            GenerateOutcome::Cancelled => panic!("unexpectedly cancelled"),
        }
    }
}
