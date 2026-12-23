# genSlide — Unified-LDM Branch (Native Rust / Candle Edition)

A single, self-contained native desktop **AI Sliding Puzzle** powered by [**UNIFIED-B 512×512**](https://github.com/haoyuhsu/Unified-LDM) (Single-Transformer Latent Diffusion + frozen **Qwen3-0.6B** text encoder), implemented in pure Rust via [`candle`](https://github.com/huggingface/candle) and [`egui`/`eframe`](https://github.com/emilk/egui).

No Python, PyTorch, CMake, vendored C++ libraries, or external runtime DLLs required — just drop the executable in a folder and run it.

## Runtime Files & Folders
Next to the executable (`genslide` / `genslide.exe`), the app automatically creates and uses:
- `models/` — automatically downloaded on first run with live progress:
  - `unified_b_t2i512.safetensors` (~883 MB) from [`haoyuhsu/Unified-LDM-release`](https://huggingface.co/haoyuhsu/Unified-LDM-release) (MIT license)
  - `qwen3-0.6b/model.safetensors` (~1.50 GB) and `qwen3-0.6b/tokenizer.json` (~11 MB) from [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)
  - Qwen3 layers are streamed layer-by-layer from the memory-mapped file and the last prompt encoding is cached, keeping resident RAM low (~1.2 GB).
- `history/` — stores every generated 512×512 PNG puzzle (`YYYYMMDD_HHMMSS_<prompt>.png`), with the prompt and Unified-LDM parameters embedded in PNG text/XMP metadata.
- `prompts.txt` — plain-text word lists (`[adjectives]`, `[nouns]`, `[verbs]`, `[art_styles]`) used by Mystery Mode. Auto-created with defaults on first run and live-reloaded on every roll/reroll without restarting.

## Controls
- **Click** any tile adjacent to the white empty space (or use **Arrow Keys / WASD** when the prompt box isn't focused) to slide tiles.
- **Resizable Window:** Drag any edge/corner (or maximize) to scale the puzzle board smoothly while keeping native 512×512 generation quality.
- **Custom Mode (default):** Starts locked and pre-generates the next 512×512 puzzle automatically. Editing the textbox unlocks it without triggering generation while you type; click **Lock In** (or press **Enter**) to cancel any older job mid-step and switch to the new prompt.
- **Mystery Mode:** Click the **Custom / Mystery** toggle to roll hidden random prompts from `prompts.txt`. The prompt stays hidden until you solve the puzzle (or click **Reveal**), and **Reroll** immediately cancels and replaces the queued next puzzle.
- Browse past puzzles anytime with **`< Prev`** / **`Next >`**.

## Optional Environment Variables
- `GENSLIDE_STEPS` — number of Euler ODE flow steps (default: `16` for fast CPU generation; `10` is already sharp and `50` matches the paper's full schedule).
- `GENSLIDE_CFG` — classifier-free guidance scale (default: `6.0`; set `1.0` to halve per-step compute on slower CPUs).
- `GENSLIDE_THREADS` — override CPU thread count (defaults to half of logical cores so UI stays smooth).
- `GENSLIDE_UNIFIED_PATH` — path to a custom `unified_b_t2i512.safetensors` checkpoint.
- `GENSLIDE_QWEN_DIR` — path to a directory containing Qwen3-0.6B `model.safetensors` and `tokenizer.json`.

## Building From Source

No vendored C++ repositories or patches are needed on this branch.

### Native Build (Linux / Windows / macOS)
```bash
cargo build --release
```

### Optional Hardware Acceleration Features
- NVIDIA CUDA (requires CUDA Toolkit):
  ```bash
  cargo build --release --features cuda
  ```
- Apple Silicon Metal:
  ```bash
  cargo build --release --features metal
  ```
- Apple Accelerate BLAS (CPU on macOS):
  ```bash
  cargo build --release --features accelerate
  ```
- Intel MKL (CPU):
  ```bash
  cargo build --release --features mkl
  ```

### Cross-Compiling a Standalone Windows `.exe` from Linux
Requires `mingw-w64` and `rustup target add x86_64-pc-windows-gnu`:
```bash
cargo build --release --target x86_64-pc-windows-gnu
```
Output: `target/x86_64-pc-windows-gnu/release/genslide.exe` (pure Rust, statically linked — zero external DLLs required).
