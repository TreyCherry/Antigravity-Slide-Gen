# Setting Up `vendor/stable-diffusion.cpp`

`vendor/stable-diffusion.cpp` (~645 MB) is excluded from this repository to keep it lightweight.

To build from source, clone `stable-diffusion.cpp` at the tested commit and apply the two 1-line patches in `patches/`:

```bash
git clone --recursive https://github.com/leejet/stable-diffusion.cpp vendor/stable-diffusion.cpp
git -C vendor/stable-diffusion.cpp checkout 3b0426f7faf6256d1dbfa2046330cb2dc0c25861
git -C vendor/stable-diffusion.cpp submodule update --init --recursive
# Verified ggml commit: e9e6fe2c4c460eb7e6293c512acd6df777b4a7ac

git -C vendor/stable-diffusion.cpp apply ../../patches/sd_model_manager_headroom.patch
git -C vendor/stable-diffusion.cpp/ggml apply ../../../patches/ggml_mingw_guard.patch
```

Then build with:
```bash
cargo build --release
```
