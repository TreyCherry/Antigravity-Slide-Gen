# genSlide (Native Rust Edition)

A single, self-contained native desktop **AI Sliding Puzzle** powered by [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) and [`egui`/`eframe`](https://github.com/emilk/egui).

No Python, PyTorch, or external runtime DLLs required — just drop the executable in a folder and run it.

## Runtime Files & Folders
Next to the executable (`genslide` / `genslide.exe`), the app automatically creates and uses:
- `models/` — stores the quantized SD-Turbo GGUF (`sd_turbo-f16-q8_0.gguf`, ~1.93 GB) and Tiny VAE (`taesd.safetensors`, ~9.3 MB), downloaded automatically on first run with live progress.
- `history/` — stores every generated 512×512 PNG puzzle (`YYYYMMDD_HHMMSS_<prompt>.png`), with the prompt and generation parameters embedded in PNG text/XMP metadata.
- `prompts.txt` — plain-text word lists (`[adjectives]`, `[nouns]`, `[verbs]`, `[art_styles]`) used by Mystery Mode. Auto-created with defaults on first run and live-reloaded on every roll/reroll without restarting.

## Controls
- **Click** any tile adjacent to the white empty space (or use **Arrow Keys / WASD** when the prompt box isn't focused) to slide tiles.
- **Resizable Window:** Drag any edge/corner (or maximize) to scale the puzzle board smoothly while keeping native 512×512 generation quality.
- **Custom Mode (default):** Starts locked and pre-generates the next 512×512 puzzle automatically (and keeps generating the next variation each time you click **Start Next Puzzle (Ready!)**). Editing the textbox unlocks it without triggering generation while you type/think; click **Lock In** (or press **Enter**) when ready to cancel any older job and switch to the new prompt.
- **Mystery Mode:** Click the **Custom / Mystery** toggle to roll hidden random `"<adjective> <noun> <verb>, <artstyle>"` prompts from `prompts.txt` (falling back to embedded defaults if deleted or empty). The next mystery puzzle pre-generates in advance while you solve the current one, the prompt stays hidden until you solve the puzzle (or click **Reveal**), and **Reroll** discards/replaces the queued next puzzle.
- Browse past puzzles anytime with **`< Prev`** / **`Next >`**.

## Optional Environment Variables
- `GENSLIDE_MODEL_PATH` — path to a custom `.gguf` or `.safetensors` checkpoint.
- `GENSLIDE_TAESD_PATH` — path to a custom TAESD weights file.
- `GENSLIDE_THREADS` — override CPU thread count (defaults to half of logical cores so UI stays smooth).
- `GENSLIDE_VERBOSE=1` — print `stable-diffusion.cpp` logs to stderr.

## Building From Source

First, clone `vendor/stable-diffusion.cpp` and apply the two 1-line patches documented in [VENDOR_SETUP.md](VENDOR_SETUP.md).

### Native Build (Linux / Windows / macOS)
```bash
cargo build --release
```

### Optional GPU Acceleration Flags (at build time)
- Vulkan (Windows/Linux AMD, Intel, NVIDIA — requires Vulkan SDK):
  ```bash
  GENSLIDE_VULKAN=1 cargo build --release
  ```
- CUDA (NVIDIA — requires CUDA Toolkit):
  ```bash
  GENSLIDE_CUDA=1 cargo build --release
  ```
- Metal (Apple Silicon):
  ```bash
  GENSLIDE_METAL=1 cargo build --release
  ```
- Legacy CPUs without AVX2:
  ```bash
  GENSLIDE_NO_AVX2=1 cargo build --release
  ```

### Cross-Compiling a Standalone Windows `.exe` from Linux
Requires `mingw-w64`, `ninja-build`, and `rustup target add x86_64-pc-windows-gnu`:
```bash
cargo build --release --target x86_64-pc-windows-gnu
```
Output: `target/x86_64-pc-windows-gnu/release/genslide.exe` (statically linked against `stable-diffusion.cpp`, `libstdc++`, `libgcc`, and `winpthread` — no extra DLLs required).
