use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::Local;
use image::RgbImage;

use crate::puzzle::BOARD_SIZE;
use crate::sd_ffi::{captured_log_dump, CancelHandle, GenerateOutcome, SdContext};

pub const SD_MODEL_FILENAME: &str = "sd_turbo-f16-q8_0.gguf";
pub const TAESD_MODEL_FILENAME: &str = "taesd.safetensors";

pub const SD_MODEL_URL: &str =
    "https://huggingface.co/Green-Sky/SD-Turbo-GGUF/resolve/main/sd_turbo-f16-q8_0.gguf";
pub const TAESD_MODEL_URL: &str =
    "https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors";

const SD_MODEL_EXPECTED_BYTES: u64 = 2_023_745_376;
const TAESD_MODEL_EXPECTED_BYTES: u64 = 9_793_292;

pub const NUM_STEPS: u32 = 2;
pub const CFG_SCALE: f64 = 1.0;
pub const SAMPLE_METHOD: &str = "euler_a";

pub fn default_cpu_threads() -> i32 {
    if let Ok(val) = std::env::var("GENSLIDE_THREADS") {
        if let Ok(parsed) = val.parse::<i32>() {
            if parsed >= 1 {
                return parsed;
            }
        }
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    (cores / 2).max(1) as i32
}

pub fn slugify(text: &str, max_len: usize) -> String {
    let mut slug = String::new();
    let mut prev_underscore = true;
    for ch in text.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore {
            slug.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        "puzzle".to_string()
    } else {
        trimmed.chars().take(max_len).collect()
    }
}

pub fn truncate_prompt(prompt: &str, max_chars: usize) -> String {
    prompt.chars().take(max_chars).collect()
}

pub fn load_history(history_dir: &Path) -> Vec<PathBuf> {
    let _ = fs::create_dir_all(history_dir);
    let mut files: Vec<PathBuf> = fs::read_dir(history_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    files.sort();
    files
}

/// Abstract backend so unit tests can mock inference without downloading weights.
pub trait InferenceBackend: Send + 'static {
    fn generate(
        &self,
        prompt: &str,
        on_progress: Box<dyn FnMut(i32, i32, f32) + Send>,
    ) -> Result<GenerateOutcome, String>;
}

struct SdCppBackend {
    ctx: SdContext,
    cancel_handle: CancelHandle,
}

impl SdCppBackend {
    fn load(model_path: &Path, taesd_path: &Path, threads: i32) -> Result<Self, String> {
        let ctx = SdContext::new(model_path, taesd_path, threads)?;
        let cancel_handle = ctx.cancel_handle();
        Ok(Self { ctx, cancel_handle })
    }
}

impl InferenceBackend for SdCppBackend {
    fn generate(
        &self,
        prompt: &str,
        mut on_progress: Box<dyn FnMut(i32, i32, f32) + Send>,
    ) -> Result<GenerateOutcome, String> {
        self.ctx.generate_image(
            prompt,
            BOARD_SIZE as u32,
            BOARD_SIZE as u32,
            NUM_STEPS,
            CFG_SCALE,
            SAMPLE_METHOD,
            move |step, steps, elapsed| on_progress(step, steps, elapsed),
        )
    }
}

#[derive(Clone, Debug)]
pub struct ReadyPuzzle {
    pub path: PathBuf,
    pub prompt: String,
    pub is_mystery: bool,
}

struct PendingRequest {
    prompt: String,
    is_mystery: bool,
}

struct SharedState {
    status: String,
    model_loaded: bool,
    is_generating: bool,
    request_id: u64,
    requested: Option<PendingRequest>,
    active_prompt: Option<String>,
    ready_puzzle: Option<ReadyPuzzle>,
    cancel_fn: Option<Arc<dyn Fn() + Send + Sync>>,
}

pub struct BackgroundGenerator {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    stop: Arc<AtomicBool>,
    threads: i32,
    worker: Option<JoinHandle<()>>,
}

impl BackgroundGenerator {
    pub fn start(models_dir: PathBuf, history_dir: PathBuf) -> Self {
        let threads = default_cpu_threads();
        let custom_model = std::env::var("GENSLIDE_MODEL_PATH").ok().map(PathBuf::from);
        let custom_taesd = std::env::var("GENSLIDE_TAESD_PATH").ok().map(PathBuf::from);
        let model_path = custom_model
            .clone()
            .unwrap_or_else(|| models_dir.join(SD_MODEL_FILENAME));
        let taesd_path = custom_taesd
            .clone()
            .unwrap_or_else(|| models_dir.join(TAESD_MODEL_FILENAME));

        Self::start_with_loader(history_dir, threads, move |status_cb, stop_flag| {
            fs::create_dir_all(&models_dir)
                .map_err(|e| format!("failed to create models dir: {e}"))?;

            let model_incomplete = custom_model.is_none()
                && model_path
                    .metadata()
                    .map(|m| m.len() != SD_MODEL_EXPECTED_BYTES)
                    .unwrap_or(true);
            if model_incomplete {
                status_cb("Downloading sd-turbo GGUF to ./models/ (first run)...".to_string());
                download_file(
                    SD_MODEL_URL,
                    &model_path,
                    "sd-turbo GGUF",
                    &status_cb,
                    &stop_flag,
                )?;
            }

            let taesd_incomplete = custom_taesd.is_none()
                && taesd_path
                    .metadata()
                    .map(|m| m.len() != TAESD_MODEL_EXPECTED_BYTES)
                    .unwrap_or(true);
            if taesd_incomplete {
                status_cb("Downloading tiny VAE (taesd) to ./models/...".to_string());
                download_file(
                    TAESD_MODEL_URL,
                    &taesd_path,
                    "taesd",
                    &status_cb,
                    &stop_flag,
                )?;
            }

            let file_name = model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(SD_MODEL_FILENAME);
            status_cb(format!("Loading local model ({file_name})..."));

            let backend = SdCppBackend::load(&model_path, &taesd_path, threads)?;
            let cancel_handle = backend.cancel_handle.clone();
            let cancel_fn: Arc<dyn Fn() + Send + Sync> = Arc::new(move || cancel_handle.cancel());
            Ok((Box::new(backend) as Box<dyn InferenceBackend>, cancel_fn))
        })
    }

    pub fn start_with_loader<L>(history_dir: PathBuf, threads: i32, loader: L) -> Self
    where
        L: FnOnce(
                Box<dyn Fn(String) + Send + Sync>,
                Arc<AtomicBool>,
            ) -> Result<(Box<dyn InferenceBackend>, Arc<dyn Fn() + Send + Sync>), String>
            + Send
            + 'static,
    {
        let shared = Arc::new((
            Mutex::new(SharedState {
                status: "Initializing model...".to_string(),
                model_loaded: false,
                is_generating: false,
                request_id: 0,
                requested: None,
                active_prompt: None,
                ready_puzzle: None,
                cancel_fn: None,
            }),
            Condvar::new(),
        ));
        let stop = Arc::new(AtomicBool::new(false));

        let shared_worker = Arc::clone(&shared);
        let stop_worker = Arc::clone(&stop);

        let worker = thread::spawn(move || {
            worker_loop(shared_worker, stop_worker, history_dir, threads, loader);
        });

        Self {
            shared,
            stop,
            threads,
            worker: Some(worker),
        }
    }

    pub fn request(&self, prompt: &str, force: bool, is_mystery: bool) {
        let cleaned = prompt.trim();
        if cleaned.is_empty() {
            return;
        }
        let (lock, cvar) = &*self.shared;
        let cancel_to_call = {
            let mut st = lock.lock().unwrap();
            if !force
                && ((st.ready_puzzle.as_ref().is_some_and(|r| {
                    r.prompt == cleaned && r.is_mystery == is_mystery
                }))
                    || (st.is_generating && st.active_prompt.as_deref() == Some(cleaned))
                    || st
                        .requested
                        .as_ref()
                        .is_some_and(|r| r.prompt == cleaned && r.is_mystery == is_mystery))
            {
                return;
            }
            st.request_id += 1;
            st.requested = Some(PendingRequest {
                prompt: cleaned.to_string(),
                is_mystery,
            });
            if force {
                st.ready_puzzle = None;
            }
            if st.model_loaded && !st.is_generating {
                st.status = if is_mystery {
                    "Queued mystery puzzle...".to_string()
                } else {
                    format!("Queued: '{}'...", truncate_prompt(cleaned, 24))
                };
            }
            // Cancel any in-flight generation for an older prompt so the new one starts right away.
            if st.is_generating {
                st.cancel_fn.clone()
            } else {
                None
            }
        };

        if let Some(cancel) = cancel_to_call {
            cancel();
        }
        cvar.notify_all();
    }

    /// Discard any queued/ready puzzle and cancel an in-flight generation without queuing a new one.
    pub fn cancel_pending(&self) {
        let (lock, cvar) = &*self.shared;
        let cancel_to_call = {
            let mut st = lock.lock().unwrap();
            st.request_id += 1;
            st.requested = None;
            st.ready_puzzle = None;
            if st.model_loaded && !st.is_generating {
                st.status = format!("Model ready (sd.cpp, {} threads)", self.threads);
            }
            if st.is_generating {
                st.cancel_fn.clone()
            } else {
                None
            }
        };
        if let Some(cancel) = cancel_to_call {
            cancel();
        }
        cvar.notify_all();
    }

    pub fn pop_ready(&self) -> Option<ReadyPuzzle> {
        let (lock, _) = &*self.shared;
        let mut st = lock.lock().unwrap();
        let ready = st.ready_puzzle.take();
        if ready.is_some() && !st.is_generating && st.requested.is_none() {
            st.status = format!("Model ready (sd.cpp, {} threads)", self.threads);
        }
        ready
    }

    pub fn has_ready(&self) -> bool {
        let (lock, _) = &*self.shared;
        lock.lock().unwrap().ready_puzzle.is_some()
    }

    pub fn is_busy(&self) -> bool {
        let (lock, _) = &*self.shared;
        let st = lock.lock().unwrap();
        st.is_generating || st.requested.is_some()
    }

    pub fn is_initializing(&self) -> bool {
        let (lock, _) = &*self.shared;
        let st = lock.lock().unwrap();
        !st.model_loaded && !st.status.starts_with("Model load failed")
    }

    pub fn get_status(&self) -> String {
        let (lock, _) = &*self.shared;
        lock.lock().unwrap().status.clone()
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let (lock, cvar) = &*self.shared;
        let cancel_fn = lock.lock().unwrap().cancel_fn.clone();
        if let Some(cancel) = cancel_fn {
            cancel();
        }
        cvar.notify_all();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for BackgroundGenerator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn set_status(shared: &(Mutex<SharedState>, Condvar), text: String) {
    let mut st = shared.0.lock().unwrap();
    st.status = text;
}

fn download_file(
    url: &str,
    dest: &Path,
    label: &str,
    status_cb: &(dyn Fn(String) + Send + Sync),
    stop: &AtomicBool,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let part_path = PathBuf::from(format!("{}.part", dest.display()));

    let res = (|| -> Result<(), String> {
        let response = ureq::get(url)
            .set("User-Agent", "genSlide-rust/0.1")
            .call()
            .map_err(|e| format!("download {label} failed: {e}"))?;

        let total: u64 = response
            .header("Content-Length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        let mut reader = response.into_reader();
        let mut out = File::create(&part_path)
            .map_err(|e| format!("failed to create {}: {e}", part_path.display()))?;

        let mut buf = vec![0u8; 256 * 1024];
        let mut downloaded: u64 = 0;
        let mut last_update = Instant::now() - Duration::from_secs(1);

        loop {
            if stop.load(Ordering::SeqCst) {
                return Err("Download cancelled".to_string());
            }
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("read error while downloading {label}: {e}"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("write error while saving {label}: {e}"))?;
            downloaded += n as u64;

            if last_update.elapsed() >= Duration::from_millis(200) {
                last_update = Instant::now();
                let done_mb = downloaded as f64 / 1_048_576.0;
                if total > 0 {
                    let pct = (downloaded * 100 / total).min(100);
                    let total_mb = total as f64 / 1_048_576.0;
                    status_cb(format!(
                        "Downloading {label}: {pct}% ({done_mb:.0}/{total_mb:.0} MB)"
                    ));
                } else {
                    status_cb(format!("Downloading {label}: {done_mb:.0} MB..."));
                }
            }
        }
        out.flush().map_err(|e| format!("flush failed: {e}"))?;
        drop(out);
        if total > 0 && downloaded != total {
            return Err(format!(
                "incomplete download for {label}: got {downloaded} of {total} bytes"
            ));
        }
        if dest.exists() {
            let _ = fs::remove_file(dest);
        }
        fs::rename(&part_path, dest)
            .map_err(|e| format!("failed to finalize {}: {e}", dest.display()))?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&part_path);
    }
    res
}

fn write_error_log(history_dir: &Path, headline: &str) {
    let log_dir = history_dir.parent().unwrap_or(history_dir);
    let log_path = log_dir.join("genslide.log");
    let ts = Local::now().format("%Y-%m-%d %H:%M:%S");
    let dump = captured_log_dump();
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        let _ = writeln!(file, "=== [{ts}] {headline} ===");
        if !dump.is_empty() {
            let _ = writeln!(file, "{dump}");
        }
        let _ = writeln!(file);
    }
}

fn worker_loop<L>(
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    stop: Arc<AtomicBool>,
    history_dir: PathBuf,
    threads: i32,
    loader: L,
) where
    L: FnOnce(
        Box<dyn Fn(String) + Send + Sync>,
        Arc<AtomicBool>,
    ) -> Result<(Box<dyn InferenceBackend>, Arc<dyn Fn() + Send + Sync>), String>,
{
    let shared_for_cb = Arc::clone(&shared);
    let status_cb: Box<dyn Fn(String) + Send + Sync> = Box::new(move |msg| {
        set_status(&shared_for_cb, msg);
    });

    let backend = match loader(status_cb, Arc::clone(&stop)) {
        Ok((backend, cancel_fn)) => {
            let mut st = shared.0.lock().unwrap();
            st.model_loaded = true;
            st.cancel_fn = Some(cancel_fn);
            if st.requested.is_none() {
                st.status = format!("Model ready (sd.cpp, {threads} threads)");
            }
            backend
        }
        Err(err) => {
            write_error_log(&history_dir, &format!("Model load failed: {err}"));
            set_status(&shared, format!("Model load failed: {err}"));
            return;
        }
    };

    while !stop.load(Ordering::SeqCst) {
        let next_job = {
            let (lock, cvar) = &*shared;
            let mut st = lock.lock().unwrap();
            while st.requested.is_none() && !stop.load(Ordering::SeqCst) {
                let (guard, _) = cvar
                    .wait_timeout(st, Duration::from_millis(250))
                    .unwrap();
                st = guard;
            }
            if stop.load(Ordering::SeqCst) {
                break;
            }
            if let Some(req) = st.requested.take() {
                let req_id = st.request_id;
                st.is_generating = true;
                st.active_prompt = Some(req.prompt.clone());
                st.status = if req.is_mystery {
                    "Generating mystery puzzle...".to_string()
                } else {
                    format!("Generating: '{}'...", truncate_prompt(&req.prompt, 24))
                };
                Some((req.prompt, req.is_mystery, req_id))
            } else {
                None
            }
        };

        let Some((prompt, is_mystery, req_id)) = next_job else {
            continue;
        };

        let t0 = Instant::now();
        let shared_prog = Arc::clone(&shared);
        let prompt_short = truncate_prompt(&prompt, 20);
        let progress_cb: Box<dyn FnMut(i32, i32, f32) + Send> =
            Box::new(move |step, steps, _elapsed| {
                // sd.cpp also emits tensor-loading progress (e.g. 686 tensors); keep UI clean.
                let msg = if steps > 64 {
                    "Loading model weights...".to_string()
                } else if is_mystery {
                    format!("Generating mystery puzzle ({step}/{steps})...")
                } else {
                    format!("Generating ({step}/{steps}): '{prompt_short}'...")
                };
                set_status(&shared_prog, msg);
            });

        match backend.generate(&prompt, progress_cb) {
            Ok(GenerateOutcome::Image(img)) => {
                match save_puzzle_image(&history_dir, &prompt, &img) {
                    Ok(out_path) => {
                        let elapsed = t0.elapsed().as_secs_f32();
                        let mut st = shared.0.lock().unwrap();
                        st.is_generating = false;
                        st.active_prompt = None;
                        if req_id == st.request_id {
                            st.ready_puzzle = Some(ReadyPuzzle {
                                path: out_path,
                                prompt,
                                is_mystery,
                            });
                            st.status = if is_mystery {
                                format!("Mystery puzzle ready ({elapsed:.1}s)")
                            } else {
                                format!("Next puzzle ready ({elapsed:.1}s)")
                            };
                        }
                    }
                    Err(err) => {
                        write_error_log(&history_dir, &format!("Save error: {err}"));
                        let mut st = shared.0.lock().unwrap();
                        st.is_generating = false;
                        st.active_prompt = None;
                        st.status = format!("Save error: {err}");
                    }
                }
            }
            Ok(GenerateOutcome::Cancelled) => {
                let mut st = shared.0.lock().unwrap();
                st.is_generating = false;
                st.active_prompt = None;
                if st.requested.is_none() && !stop.load(Ordering::SeqCst) {
                    st.status = format!("Model ready (sd.cpp, {threads} threads)");
                }
            }
            Err(err) => {
                write_error_log(&history_dir, &format!("Generation error: {err}"));
                let mut st = shared.0.lock().unwrap();
                st.is_generating = false;
                st.active_prompt = None;
                st.status = format!("Generation error: {err}");
            }
        }
    }

    // Clear cancel hook before backend drops
    shared.0.lock().unwrap().cancel_fn = None;
    drop(backend);
}

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() && c != '\n' && c != '\r' && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

fn add_png_text<W: Write>(
    encoder: &mut png::Encoder<W>,
    keyword: &str,
    value: &str,
) -> Result<(), String> {
    let is_latin1 = value
        .chars()
        .all(|c| (c as u32) <= 0xFF && c != '\0');
    let res = if is_latin1 {
        encoder.add_text_chunk(keyword.to_string(), value.to_string())
    } else {
        encoder.add_itxt_chunk(keyword.to_string(), value.to_string())
    };
    res.map_err(|e| format!("failed to add PNG '{keyword}' metadata: {e}"))
}

fn build_xmp_packet(prompt: &str) -> String {
    let escaped = xml_escape(prompt);
    format!(
        concat!(
            "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n",
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n",
            "  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n",
            "    <rdf:Description rdf:about=\"\"",
            " xmlns:dc=\"http://purl.org/dc/elements/1.1/\"",
            " xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\">\n",
            "      <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">{p}</rdf:li></rdf:Alt></dc:title>\n",
            "      <dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">{p}</rdf:li></rdf:Alt></dc:description>\n",
            "      <xmp:CreatorTool>genSlide (stable-diffusion.cpp)</xmp:CreatorTool>\n",
            "    </rdf:Description>\n",
            "  </rdf:RDF>\n",
            "</x:xmpmeta>\n",
            "<?xpacket end=\"r\"?>"
        ),
        p = escaped
    )
}

fn save_puzzle_image(history_dir: &Path, prompt: &str, img: &RgbImage) -> Result<PathBuf, String> {
    fs::create_dir_all(history_dir).map_err(|e| format!("mkdir history failed: {e}"))?;
    let ts = Local::now().format("%Y%m%d_%H%M%S");
    let out_path = history_dir.join(format!("{ts}_{}.png", slugify(prompt, 32)));

    let file = File::create(&out_path)
        .map_err(|e| format!("failed to create PNG {}: {e}", out_path.display()))?;
    let writer = BufWriter::new(file);

    let mut encoder = png::Encoder::new(writer, img.width(), img.height());
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);

    let parameters = format!(
        "{prompt}\nSteps: {NUM_STEPS}, Sampler: {SAMPLE_METHOD}, CFG scale: {CFG_SCALE:.1}, Size: {}x{}, Model: {SD_MODEL_FILENAME}",
        img.width(),
        img.height()
    );
    add_png_text(&mut encoder, "prompt", prompt)?;
    add_png_text(&mut encoder, "parameters", &parameters)?;
    add_png_text(&mut encoder, "Description", prompt)?;
    add_png_text(&mut encoder, "Comment", prompt)?;
    add_png_text(&mut encoder, "Software", "genSlide (stable-diffusion.cpp)")?;
    encoder
        .add_itxt_chunk("XML:com.adobe.xmp".to_string(), build_xmp_packet(prompt))
        .map_err(|e| format!("failed to add PNG XMP metadata: {e}"))?;

    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("failed to write PNG header: {e}"))?;
    png_writer
        .write_image_data(img.as_raw())
        .map_err(|e| format!("failed to write PNG image data: {e}"))?;
    png_writer
        .finish()
        .map_err(|e| format!("failed to finalize PNG: {e}"))?;

    Ok(out_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        started: Arc<AtomicBool>,
        cancelled: Arc<AtomicBool>,
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl InferenceBackend for MockBackend {
        fn generate(
            &self,
            prompt: &str,
            mut on_progress: Box<dyn FnMut(i32, i32, f32) + Send>,
        ) -> Result<GenerateOutcome, String> {
            self.calls.lock().unwrap().push(prompt.to_string());
            if prompt == "first prompt" {
                self.started.store(true, Ordering::SeqCst);
                for _ in 0..100 {
                    if self.cancelled.load(Ordering::SeqCst) {
                        return Ok(GenerateOutcome::Cancelled);
                    }
                    thread::sleep(Duration::from_millis(10));
                }
            }
            on_progress(1, 2, 0.1);
            on_progress(2, 2, 0.2);
            Ok(GenerateOutcome::Image(RgbImage::new(
                BOARD_SIZE as u32,
                BOARD_SIZE as u32,
            )))
        }
    }

    #[test]
    fn generator_stays_idle_until_locked_and_cancels_superseded_prompt() {
        let tmp = std::env::temp_dir().join(format!(
            "genslide_rust_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let started = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));

        let s_clone = Arc::clone(&started);
        let c_clone = Arc::clone(&cancelled);
        let calls_clone = Arc::clone(&calls);

        let mut gen = BackgroundGenerator::start_with_loader(tmp.clone(), 2, move |_cb, _stop| {
            let c_fn_flag = Arc::clone(&c_clone);
            let cancel_fn: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                c_fn_flag.store(true, Ordering::SeqCst);
            });
            let backend = MockBackend {
                started: s_clone,
                cancelled: c_clone,
                calls: calls_clone,
            };
            Ok((Box::new(backend) as Box<dyn InferenceBackend>, cancel_fn))
        });

        // Wait for model init
        let deadline = Instant::now() + Duration::from_secs(3);
        while gen.is_initializing() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }

        // Must stay idle until requested
        thread::sleep(Duration::from_millis(80));
        assert!(!gen.is_busy());
        assert!(!gen.has_ready());
        assert!(calls.lock().unwrap().is_empty());

        // Request custom prompt 1
        gen.request("first prompt", true, false);
        let deadline = Instant::now() + Duration::from_secs(3);
        while !started.load(Ordering::SeqCst) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(started.load(Ordering::SeqCst));
        assert!(gen.is_busy());

        // Supersede with secret mystery prompt -> cancels prompt 1 immediately and masks status
        let secret = "clockwork owl surfing a giant wave, pixel art";
        gen.request(secret, true, true);
        let deadline = Instant::now() + Duration::from_secs(3);
        while !gen.has_ready() && Instant::now() < deadline {
            let status = gen.get_status();
            assert!(
                !status.contains("clockwork") && !status.contains("owl"),
                "mystery prompt leaked into status: {status}"
            );
            thread::sleep(Duration::from_millis(10));
        }

        assert!(cancelled.load(Ordering::SeqCst));
        let ready_status = gen.get_status();
        assert!(ready_status.contains("Mystery puzzle ready"));
        assert!(!ready_status.contains("clockwork"));

        let ready = gen.pop_ready().expect("expected ready puzzle");
        assert!(ready.is_mystery);
        assert_eq!(ready.prompt, secret);
        assert!(ready
            .path
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .contains("clockwork_owl"));
        assert!(!gen.is_busy());
        assert!(gen.get_status().contains("Model ready"));

        gen.shutdown();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn save_puzzle_image_embeds_prompt_metadata() {
        let tmp = std::env::temp_dir().join(format!(
            "genslide_meta_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let img = RgbImage::from_pixel(16, 16, image::Rgb([12, 34, 56]));
        for prompt in [
            "brass fox & owl <moonlit>, oil painting",
            "glowing café fox — moonlit ✨",
        ] {
            let path = save_puzzle_image(&tmp, prompt, &img).expect("save PNG with metadata");

            // Confirm standard image decoding still works and pixels match.
            let decoded_img = image::open(&path).expect("open saved PNG").to_rgb8();
            assert_eq!(decoded_img.dimensions(), (16, 16));
            assert_eq!(decoded_img.get_pixel(0, 0).0, [12, 34, 56]);

            // Confirm PNG text and XMP metadata chunks contain the exact prompt.
            let decoder = png::Decoder::new(std::io::BufReader::new(File::open(&path).unwrap()));
            let reader = decoder.read_info().expect("read PNG info");
            let info = reader.info();

            let mut kv = std::collections::HashMap::new();
            for t in &info.uncompressed_latin1_text {
                kv.insert(t.keyword.clone(), t.text.clone());
            }
            for t in &info.utf8_text {
                if let Ok(text) = t.get_text() {
                    kv.insert(t.keyword.clone(), text);
                }
            }

            assert_eq!(kv.get("prompt").map(String::as_str), Some(prompt));
            assert_eq!(kv.get("Description").map(String::as_str), Some(prompt));
            assert_eq!(kv.get("Comment").map(String::as_str), Some(prompt));
            assert!(
                kv.get("parameters")
                    .is_some_and(|p| p.starts_with(prompt) && p.contains("Steps: 2")),
                "parameters chunk missing or malformed: {:?}",
                kv.get("parameters")
            );
            assert!(
                kv.get("XML:com.adobe.xmp")
                    .is_some_and(|x| x.contains(&xml_escape(prompt))),
                "XMP chunk missing escaped prompt"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
