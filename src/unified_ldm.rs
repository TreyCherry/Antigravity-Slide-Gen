use std::f32::consts::TAU;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{layer_norm, rms_norm, silu, softmax_last_dim};
use image::RgbImage;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::qwen3::Qwen3Encoder;

pub const IMAGE_SIZE: usize = 512;
const PATCH_SIZE: usize = 16;
const GRID_SIZE: usize = IMAGE_SIZE / PATCH_SIZE; // 32
const NUM_LATENT_TOKENS: usize = GRID_SIZE * GRID_SIZE; // 1024
const LATENT_DIM: usize = 32;
const PATCH_PIXELS: usize = PATCH_SIZE * PATCH_SIZE * 3; // 768

const DEPTH: usize = 12;
const HIDDEN_SIZE: usize = 984;
const NUM_HEADS: usize = 12;
const HEAD_DIM: usize = HIDDEN_SIZE / NUM_HEADS; // 82
const MLP_HIDDEN: usize = 2624;

const TIMESTEP_SHIFT: f64 = 0.25;
const T_EPS: f64 = 0.05;
const DECODE_T: f32 = -1.0;

const RMS_NORM_EPS: f32 = 1e-6;
const PIXEL_LN_EPS: f32 = 1e-6;
const LATENT_LN_EPS: f32 = 1e-5;

pub enum GenerateOutcome {
    Image(RgbImage),
    Cancelled,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PassMode {
    Denoise,
    Decode,
}

struct Linear {
    weight_t: Tensor,
    bias: Tensor,
}

impl Linear {
    fn load(st: &MmapedSafetensors, prefix: &str, device: &Device) -> Result<Self, String> {
        let weight = load_f32(st, &format!("{prefix}.weight"), device)?;
        let weight_t = weight
            .t()
            .and_then(|t| t.contiguous())
            .map_err(|e| format!("transpose {prefix}.weight: {e}"))?;
        let bias = load_f32(st, &format!("{prefix}.bias"), device)?;
        Ok(Self { weight_t, bias })
    }

    /// Apply linear transformation to a 2D `[B, in]` tensor.
    fn forward_2d(&self, x: &Tensor) -> Result<Tensor, String> {
        x.matmul(&self.weight_t)
            .and_then(|y| y.broadcast_add(&self.bias))
            .map_err(|e| e.to_string())
    }

    /// Apply linear transformation to a 3D `[B, L, in]` tensor via contiguous 2D matmul.
    fn forward_3d(&self, x: &Tensor) -> Result<Tensor, String> {
        let (b, l, in_dim) = x.dims3().map_err(|e| e.to_string())?;
        let out_dim = self.bias.dim(0).map_err(|e| e.to_string())?;
        let x2d = x
            .contiguous()
            .and_then(|t| t.reshape((b * l, in_dim)))
            .map_err(|e| e.to_string())?;
        x2d.matmul(&self.weight_t)
            .and_then(|y| y.broadcast_add(&self.bias))
            .and_then(|y| y.reshape((b, l, out_dim)))
            .map_err(|e| e.to_string())
    }
}

struct TextConditioner {
    norm_weight: Tensor,
    proj_0: Linear,
    proj_2: Linear,
    pos: Tensor,
    pool_0: Linear,
    pool_2: Linear,
    null_pooled: Tensor,
}

impl TextConditioner {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self, String> {
        let null_pooled = load_f32(st, "text_cond.null_pooled", device)?
            .unsqueeze(0)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            norm_weight: load_f32(st, "text_cond.norms.0.weight", device)?,
            proj_0: Linear::load(st, "text_cond.proj.0", device)?,
            proj_2: Linear::load(st, "text_cond.proj.2", device)?,
            pos: load_f32(st, "text_cond.pos", device)?,
            pool_0: Linear::load(st, "text_cond.pool_mlp.0", device)?,
            pool_2: Linear::load(st, "text_cond.pool_mlp.2", device)?,
            null_pooled,
        })
    }

    /// Project Qwen3 hidden states `[1, L, 1024]` -> `(tokens [1, L, 984], pooled [1, 984])`.
    fn forward(&self, feats: &Tensor) -> Result<(Tensor, Tensor), String> {
        let (_b, seq_len, _d) = feats.dims3().map_err(|e| e.to_string())?;
        let max_len = self.pos.dim(1).map_err(|e| e.to_string())?;
        if seq_len > max_len {
            return Err(format!(
                "caption length {seq_len} exceeds position table ({max_len})"
            ));
        }

        let h = rms_norm(feats, &self.norm_weight, RMS_NORM_EPS).map_err(|e| e.to_string())?;

        // proj: Linear -> GELU(tanh) -> Linear + pos[:, :L]
        let p0 = self.proj_0.forward_3d(&h)?;
        let p1 = p0.gelu().map_err(|e| e.to_string())?;
        let p2 = self.proj_2.forward_3d(&p1)?;
        let pos_slice = self.pos.narrow(1, 0, seq_len).map_err(|e| e.to_string())?;
        let tokens = (&p2 + &pos_slice).map_err(|e| e.to_string())?;

        // Pool the last valid token (`<|im_end|>`)
        let last_tok = h
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.squeeze(1))
            .map_err(|e| e.to_string())?;
        let pool_h = silu(&self.pool_0.forward_2d(&last_tok)?).map_err(|e| e.to_string())?;
        let pooled = self.pool_2.forward_2d(&pool_h)?;
        Ok((tokens, pooled))
    }
}

struct TimestepEmbedder {
    w_freqs: Tensor,
    mlp_0: Linear,
    mlp_2: Linear,
    special_time_emb: Tensor,
    device: Device,
}

impl TimestepEmbedder {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self, String> {
        let special_time_emb = load_f32(st, "encoder.t_embedder.special_time_emb", device)?
            .unsqueeze(0)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            w_freqs: load_f32(st, "encoder.t_embedder.W", device)?,
            mlp_0: Linear::load(st, "encoder.t_embedder.mlp.0", device)?,
            mlp_2: Linear::load(st, "encoder.t_embedder.mlp.2", device)?,
            special_time_emb,
            device: device.clone(),
        })
    }

    fn forward(&self, t: f32) -> Result<Tensor, String> {
        if t < 0.0 {
            return Ok(self.special_time_emb.clone());
        }
        let scale = Tensor::new(t * TAU, &self.device).map_err(|e| e.to_string())?;
        let angles = self
            .w_freqs
            .broadcast_mul(&scale)
            .map_err(|e| e.to_string())?;
        let sin = angles.sin().map_err(|e| e.to_string())?;
        let cos = angles.cos().map_err(|e| e.to_string())?;
        let feats = Tensor::cat(&[&sin, &cos], 0)
            .and_then(|x| x.unsqueeze(0))
            .map_err(|e| e.to_string())?;
        let h = silu(&self.mlp_0.forward_2d(&feats)?).map_err(|e| e.to_string())?;
        self.mlp_2.forward_2d(&h)
    }
}

struct TransformerBlock {
    norm1: Tensor,
    norm2: Tensor,
    norm3: Tensor,
    qkv: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    proj: Linear,
    mlp_w12: Linear,
    mlp_w3: Linear,
    adaln: Linear,
}

impl TransformerBlock {
    fn load(st: &MmapedSafetensors, idx: usize, device: &Device) -> Result<Self, String> {
        let p = format!("encoder.blocks.{idx}");
        Ok(Self {
            norm1: load_f32(st, &format!("{p}.norm1.weight"), device)?,
            norm2: load_f32(st, &format!("{p}.norm2.weight"), device)?,
            norm3: load_f32(st, &format!("{p}.norm3.weight"), device)?,
            qkv: Linear::load(st, &format!("{p}.attn.qkv"), device)?,
            q_norm: load_f32(st, &format!("{p}.attn.q_norm.weight"), device)?,
            k_norm: load_f32(st, &format!("{p}.attn.k_norm.weight"), device)?,
            proj: Linear::load(st, &format!("{p}.attn.proj"), device)?,
            mlp_w12: Linear::load(st, &format!("{p}.mlp.w12"), device)?,
            mlp_w3: Linear::load(st, &format!("{p}.mlp.w3"), device)?,
            adaln: Linear::load(st, &format!("{p}.adaLN_modulation.1"), device)?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        c_silu: &Tensor,
        freqs_cos: &Tensor,
        freqs_sin: &Tensor,
    ) -> Result<Tensor, String> {
        let mods = self.adaln.forward_2d(c_silu)?;
        let shift_msa = mods
            .narrow(1, 0, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let scale_msa = mods
            .narrow(1, HIDDEN_SIZE, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let gate_msa = mods
            .narrow(1, 2 * HIDDEN_SIZE, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let shift_mlp = mods
            .narrow(1, 3 * HIDDEN_SIZE, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let scale_mlp = mods
            .narrow(1, 4 * HIDDEN_SIZE, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let gate_mlp = mods
            .narrow(1, 5 * HIDDEN_SIZE, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;

        // Self-attention with QK-Norm & interleaved 1D RoPE
        let h = rms_norm(x, &self.norm1, RMS_NORM_EPS).map_err(|e| e.to_string())?;
        let h = modulate(&h, &shift_msa, &scale_msa)?;
        let attn_out = self.attention(&h, freqs_cos, freqs_sin)?;
        let x = x
            .broadcast_add(&attn_out.broadcast_mul(&gate_msa).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        // SwiGLU MLP
        let h = rms_norm(&x, &self.norm2, RMS_NORM_EPS).map_err(|e| e.to_string())?;
        let h = modulate(&h, &shift_mlp, &scale_mlp)?;
        let w12 = self.mlp_w12.forward_3d(&h)?;
        let x1 = w12.narrow(2, 0, MLP_HIDDEN).map_err(|e| e.to_string())?;
        let x2 = w12
            .narrow(2, MLP_HIDDEN, MLP_HIDDEN)
            .map_err(|e| e.to_string())?;
        let swiglu = silu(&x1)
            .and_then(|a| a.mul(&x2))
            .map_err(|e| e.to_string())?;
        let mlp_out = self.mlp_w3.forward_3d(&swiglu)?;
        let x = x
            .broadcast_add(&mlp_out.broadcast_mul(&gate_mlp).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        rms_norm(&x, &self.norm3, RMS_NORM_EPS).map_err(|e| e.to_string())
    }

    fn attention(
        &self,
        x: &Tensor,
        freqs_cos: &Tensor,
        freqs_sin: &Tensor,
    ) -> Result<Tensor, String> {
        let (b, seq_len, _c) = x.dims3().map_err(|e| e.to_string())?;
        let qkv = self.qkv.forward_3d(x)?;
        let qkv = qkv
            .reshape((b, seq_len, 3, NUM_HEADS, HEAD_DIM))
            .map_err(|e| e.to_string())?;

        let q = qkv
            .narrow(2, 0, 1)
            .and_then(|t| t.squeeze(2))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let k = qkv
            .narrow(2, 1, 1)
            .and_then(|t| t.squeeze(2))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let v = qkv
            .narrow(2, 2, 1)
            .and_then(|t| t.squeeze(2))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;

        let q = rms_norm(&q, &self.q_norm, RMS_NORM_EPS).map_err(|e| e.to_string())?;
        let k = rms_norm(&k, &self.k_norm, RMS_NORM_EPS).map_err(|e| e.to_string())?;

        let q = apply_interleaved_rope(&q, freqs_cos, freqs_sin)?;
        let k = apply_interleaved_rope(&k, freqs_cos, freqs_sin)?;

        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let kt = k
            .transpose(2, 3)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let scores = (q.matmul(&kt).map_err(|e| e.to_string())? * scale).map_err(|e| e.to_string())?;
        let probs = softmax_last_dim(&scores).map_err(|e| e.to_string())?;
        let attn = probs
            .matmul(&v)
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((b, seq_len, HIDDEN_SIZE)))
            .map_err(|e| e.to_string())?;

        self.proj.forward_3d(&attn)
    }
}

struct LatentHead {
    norm_final: Tensor,
    adaln: Linear,
    linear: Linear,
}

impl LatentHead {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self, String> {
        Ok(Self {
            norm_final: load_f32(st, "encoder.final_layer.norm_final.weight", device)?,
            adaln: Linear::load(st, "encoder.final_layer.adaLN_modulation.1", device)?,
            linear: Linear::load(st, "encoder.final_layer.linear", device)?,
        })
    }

    fn forward(&self, x: &Tensor, c_silu: &Tensor) -> Result<Tensor, String> {
        let mods = self.adaln.forward_2d(c_silu)?;
        let shift = mods
            .narrow(1, 0, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let scale = mods
            .narrow(1, HIDDEN_SIZE, HIDDEN_SIZE)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let h = rms_norm(x, &self.norm_final, RMS_NORM_EPS).map_err(|e| e.to_string())?;
        let h = modulate(&h, &shift, &scale)?;
        self.linear.forward_3d(&h)
    }
}

struct PixelHead {
    norm_weight: Tensor,
    norm_bias: Tensor,
    linear: Linear,
}

impl PixelHead {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self, String> {
        Ok(Self {
            norm_weight: load_f32(st, "encoder.decode_final_layer.norm_final.weight", device)?,
            norm_bias: load_f32(st, "encoder.decode_final_layer.norm_final.bias", device)?,
            linear: Linear::load(st, "encoder.decode_final_layer.linear", device)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        let h = layer_norm(x, &self.norm_weight, &self.norm_bias, PIXEL_LN_EPS)
            .map_err(|e| e.to_string())?;
        self.linear.forward_3d(&h)
    }
}

/// Complete UNIFIED-B 512x512 text-to-image model + frozen Qwen3-0.6B encoder.
pub struct UnifiedPipeline {
    qwen: Qwen3Encoder,
    device: Device,
    task_denoise: Tensor,
    task_decode: Tensor,
    up_sample: Linear,
    latent_tokens: Tensor,
    t_embedder: TimestepEmbedder,
    freqs_cos: Tensor,
    freqs_sin: Tensor,
    blocks: Vec<TransformerBlock>,
    final_layer: LatentHead,
    encoder_ln_weight: Tensor,
    encoder_ln_bias: Tensor,
    decode_final_layer: PixelHead,
    text_cond: TextConditioner,
}

impl UnifiedPipeline {
    pub fn select_device() -> (Device, &'static str) {
        #[cfg(feature = "cuda")]
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, "CUDA");
        }
        #[cfg(feature = "metal")]
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, "Metal");
        }
        (Device::Cpu, "CPU")
    }

    pub fn load(
        unified_ckpt: &Path,
        qwen_ckpt: &Path,
        qwen_tokenizer: &Path,
    ) -> Result<(Self, &'static str), String> {
        let (device, device_label) = Self::select_device();
        let qwen = Qwen3Encoder::load(qwen_ckpt, qwen_tokenizer, device.clone())?;

        // SAFETY: The checkpoint file is local and never modified while mapped.
        let st = unsafe {
            MmapedSafetensors::new(unified_ckpt)
                .map_err(|e| format!("failed to mmap Unified-LDM checkpoint: {e}"))?
        };

        let task_tokens = load_f32(&st, "encoder.task_tokens", &device)?;
        let task_denoise = task_tokens
            .narrow(0, 1, 1)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let task_decode = task_tokens
            .narrow(0, 2, 1)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;

        let freqs_cos = load_f32(&st, "encoder.feat_rope.freqs_cos", &device)?
            .unsqueeze(0)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| e.to_string())?;
        let freqs_sin = load_f32(&st, "encoder.feat_rope.freqs_sin", &device)?
            .unsqueeze(0)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| e.to_string())?;

        let mut blocks = Vec::with_capacity(DEPTH);
        for i in 0..DEPTH {
            blocks.push(TransformerBlock::load(&st, i, &device)?);
        }

        let pipeline = Self {
            qwen,
            task_denoise,
            task_decode,
            up_sample: Linear::load(&st, "encoder.up_sample", &device)?,
            latent_tokens: load_f32(&st, "latent_tokens", &device)?,
            t_embedder: TimestepEmbedder::load(&st, &device)?,
            freqs_cos,
            freqs_sin,
            blocks,
            final_layer: LatentHead::load(&st, &device)?,
            encoder_ln_weight: load_f32(&st, "encoder_layer_norm.weight", &device)?,
            encoder_ln_bias: load_f32(&st, "encoder_layer_norm.bias", &device)?,
            decode_final_layer: PixelHead::load(&st, &device)?,
            text_cond: TextConditioner::load(&st, &device)?,
            device,
        };
        Ok((pipeline, device_label))
    }

    /// Generate a 512x512 RGB image using Euler flow integration + single-pass decode.
    pub fn generate<F>(
        &self,
        prompt: &str,
        num_steps: u32,
        cfg_scale: f64,
        seed: Option<u64>,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<GenerateOutcome, String>
    where
        F: FnMut(i32, i32, f32),
    {
        if cancel.load(Ordering::SeqCst) {
            return Ok(GenerateOutcome::Cancelled);
        }

        let t0 = Instant::now();
        let total_steps = num_steps.max(1) as i32;
        on_progress(0, total_steps, 0.0);

        let text_feats = self.qwen.encode(prompt, cancel)?;
        if cancel.load(Ordering::SeqCst) {
            return Ok(GenerateOutcome::Cancelled);
        }

        let (text_tokens, pooled) = match text_feats {
            Some(feats) => {
                let (toks, pool) = self.text_cond.forward(&feats)?;
                (Some(toks), pool)
            }
            None => (None, self.text_cond.null_pooled.clone()),
        };

        let mut z = sample_initial_noise(seed, &self.device)?;
        let times = shifted_time_grid(num_steps.max(1) as usize, TIMESTEP_SHIFT);
        let use_cfg = cfg_scale > 1.0 && text_tokens.is_some();

        for step in 0..(times.len() - 1) {
            if cancel.load(Ordering::SeqCst) {
                return Ok(GenerateOutcome::Cancelled);
            }

            let t = times[step];
            let dt = times[step + 1] - t;

            let Some(x_cond) = self.predict_x(
                &z,
                t as f32,
                &pooled,
                text_tokens.as_ref(),
                cancel,
            )?
            else {
                return Ok(GenerateOutcome::Cancelled);
            };

            let x_pred = if use_cfg {
                let Some(x_uncond) = self.predict_x(
                    &z,
                    t as f32,
                    &self.text_cond.null_pooled,
                    None,
                    cancel,
                )?
                else {
                    return Ok(GenerateOutcome::Cancelled);
                };
                let diff = (&x_cond - &x_uncond).map_err(|e| e.to_string())?;
                let scaled = (diff * cfg_scale).map_err(|e| e.to_string())?;
                (&x_uncond + &scaled).map_err(|e| e.to_string())?
            } else {
                x_cond
            };

            let denom = (1.0 - t).max(T_EPS);
            let velocity = ((&x_pred - &z).map_err(|e| e.to_string())? / denom)
                .map_err(|e| e.to_string())?;
            z = (&z + &(velocity * dt).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;

            on_progress((step + 1) as i32, total_steps, t0.elapsed().as_secs_f32());
        }

        if cancel.load(Ordering::SeqCst) {
            return Ok(GenerateOutcome::Cancelled);
        }

        let Some(patches) = self.decode(&z, cancel)? else {
            return Ok(GenerateOutcome::Cancelled);
        };
        let img = unpatchify_to_rgb(&patches)?;
        Ok(GenerateOutcome::Image(img))
    }

    fn embed_latents(&self, z: &Tensor) -> Result<Tensor, String> {
        let up = self.up_sample.forward_3d(z)?;
        (&up + &self.latent_tokens).map_err(|e| e.to_string())
    }

    fn run_backbone(
        &self,
        h: Tensor,
        t: f32,
        cond: &Tensor,
        mode: PassMode,
        text_tokens: Option<&Tensor>,
        cancel: &AtomicBool,
    ) -> Result<Option<Tensor>, String> {
        let t_emb = self.t_embedder.forward(t)?;
        let c = (&t_emb + cond).map_err(|e| e.to_string())?;
        let c_silu = silu(&c).map_err(|e| e.to_string())?;

        let task = match mode {
            PassMode::Denoise => &self.task_denoise,
            PassMode::Decode => &self.task_decode,
        };
        let mut seq = Tensor::cat(&[task, &h], 1).map_err(|e| e.to_string())?;
        if let Some(txt) = text_tokens {
            seq = Tensor::cat(&[&seq, txt], 1).map_err(|e| e.to_string())?;
        }

        for block in &self.blocks {
            if cancel.load(Ordering::SeqCst) {
                return Ok(None);
            }
            seq = block.forward(&seq, &c_silu, &self.freqs_cos, &self.freqs_sin)?;
        }

        let spatial = seq
            .narrow(1, 1, NUM_LATENT_TOKENS)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;

        let out = match mode {
            PassMode::Denoise => self.final_layer.forward(&spatial, &c_silu)?,
            PassMode::Decode => self.decode_final_layer.forward(&spatial)?,
        };
        Ok(Some(out))
    }

    fn predict_x(
        &self,
        z_t: &Tensor,
        t: f32,
        cond: &Tensor,
        text_tokens: Option<&Tensor>,
        cancel: &AtomicBool,
    ) -> Result<Option<Tensor>, String> {
        let h = self.embed_latents(z_t)?;
        let Some(raw) = self.run_backbone(h, t, cond, PassMode::Denoise, text_tokens, cancel)?
        else {
            return Ok(None);
        };
        let normed = layer_norm(
            &raw,
            &self.encoder_ln_weight,
            &self.encoder_ln_bias,
            LATENT_LN_EPS,
        )
        .map_err(|e| e.to_string())?;
        Ok(Some(normed))
    }

    fn decode(&self, z: &Tensor, cancel: &AtomicBool) -> Result<Option<Tensor>, String> {
        let h = self.embed_latents(z)?;
        self.run_backbone(
            h,
            DECODE_T,
            &self.text_cond.null_pooled,
            PassMode::Decode,
            None,
            cancel,
        )
    }
}

fn load_f32(st: &MmapedSafetensors, name: &str, device: &Device) -> Result<Tensor, String> {
    let t = st
        .load(name, device)
        .map_err(|e| format!("missing or unreadable tensor '{name}': {e}"))?;
    if t.dtype() == DType::F32 {
        Ok(t)
    } else {
        t.to_dtype(DType::F32)
            .map_err(|e| format!("failed to cast '{name}' to f32: {e}"))
    }
}

pub(crate) fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor, String> {
    let one_plus_scale = (scale + 1.0).map_err(|e| e.to_string())?;
    x.broadcast_mul(&one_plus_scale)
        .and_then(|y| y.broadcast_add(shift))
        .map_err(|e| e.to_string())
}

/// UNIFIED interleaved-pair RoPE over `[0..P)` of `[B, heads, L, head_dim]`.
/// Appended text tokens at `[P..L)` are left unrotated.
pub(crate) fn apply_interleaved_rope(
    x: &Tensor,
    freqs_cos: &Tensor,
    freqs_sin: &Tensor,
) -> Result<Tensor, String> {
    let (b, heads, seq_len, head_dim) = x.dims4().map_err(|e| e.to_string())?;
    let rope_len = freqs_cos.dim(2).map_err(|e| e.to_string())?;
    if seq_len < rope_len {
        return Err(format!(
            "sequence length {seq_len} is smaller than RoPE length {rope_len}"
        ));
    }

    let seg = if seq_len == rope_len {
        x.clone()
    } else {
        x.narrow(2, 0, rope_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?
    };

    let pairs = seg
        .reshape((b, heads, rope_len, head_dim / 2, 2))
        .map_err(|e| e.to_string())?;
    let x1 = pairs.narrow(4, 0, 1).map_err(|e| e.to_string())?;
    let x2 = pairs.narrow(4, 1, 1).map_err(|e| e.to_string())?;
    let neg_x2 = x2.neg().map_err(|e| e.to_string())?;
    let rot = Tensor::cat(&[&neg_x2, &x1], 4)
        .and_then(|t| t.reshape((b, heads, rope_len, head_dim)))
        .map_err(|e| e.to_string())?;

    let seg_rot = (&seg.broadcast_mul(freqs_cos).map_err(|e| e.to_string())?
        + &rot.broadcast_mul(freqs_sin).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;

    if seq_len == rope_len {
        Ok(seg_rot)
    } else {
        let tail = x
            .narrow(2, rope_len, seq_len - rope_len)
            .map_err(|e| e.to_string())?;
        Tensor::cat(&[&seg_rot, &tail], 2).map_err(|e| e.to_string())
    }
}

pub(crate) fn shift_timestep(t: f64, shift: f64) -> f64 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

pub(crate) fn shifted_time_grid(num_steps: usize, shift: f64) -> Vec<f64> {
    let n = num_steps.max(1);
    (0..=n)
        .map(|i| {
            let lin = (i as f64) / (n as f64);
            shift_timestep(lin, shift)
        })
        .collect()
}

fn sample_initial_noise(seed: Option<u64>, device: &Device) -> Result<Tensor, String> {
    let count = NUM_LATENT_TOKENS * LATENT_DIM;
    let mut data = Vec::with_capacity(count);
    let mut rng = match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_entropy(),
    };
    for _ in 0..count {
        let v: f32 = StandardNormal.sample(&mut rng);
        data.push(v);
    }
    Tensor::from_vec(data, (1, NUM_LATENT_TOKENS, LATENT_DIM), device).map_err(|e| e.to_string())
}

/// Convert decoded pixel patches `[1, 1024, 768]` (`[B, grid*grid, p*p*3]`) into a 512x512 RGB image.
pub(crate) fn unpatchify_to_rgb(patches: &Tensor) -> Result<RgbImage, String> {
    let flat: Vec<f32> = patches
        .to_device(&Device::Cpu)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1())
        .map_err(|e| format!("failed to copy decoded patches to CPU: {e}"))?;

    if flat.len() != NUM_LATENT_TOKENS * PATCH_PIXELS {
        return Err(format!(
            "unexpected patch tensor length: got {}, expected {}",
            flat.len(),
            NUM_LATENT_TOKENS * PATCH_PIXELS
        ));
    }

    let mut rgb = vec![0u8; IMAGE_SIZE * IMAGE_SIZE * 3];
    for gh in 0..GRID_SIZE {
        for gw in 0..GRID_SIZE {
            let patch_base = (gh * GRID_SIZE + gw) * PATCH_PIXELS;
            for ph in 0..PATCH_SIZE {
                let y = gh * PATCH_SIZE + ph;
                let row_dst = (y * IMAGE_SIZE + gw * PATCH_SIZE) * 3;
                let row_src = patch_base + ph * PATCH_SIZE * 3;
                for i in 0..(PATCH_SIZE * 3) {
                    let v = flat[row_src + i].clamp(0.0, 1.0);
                    rgb[row_dst + i] = (v * 255.0).round() as u8;
                }
            }
        }
    }

    RgbImage::from_raw(IMAGE_SIZE as u32, IMAGE_SIZE as u32, rgb)
        .ok_or_else(|| "failed to construct 512x512 RgbImage".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_time_grid_matches_transport_formula() {
        let grid = shifted_time_grid(4, 0.25);
        assert_eq!(grid.len(), 5);
        assert!((grid[0] - 0.0).abs() < 1e-12);
        assert!((grid[4] - 1.0).abs() < 1e-12);
        // At linear t = 0.5 with shift = 0.25: 0.125 / (1 - 0.375) = 0.2
        assert!((grid[2] - 0.2).abs() < 1e-12);
        for w in grid.windows(2) {
            assert!(w[1] > w[0]);
        }
    }

    #[test]
    fn interleaved_rope_rotates_prefix_and_preserves_text_tail() {
        let dev = Device::Cpu;
        // 2 spatial tokens + 1 appended text token, head_dim = 4
        let angle = 0.7f32;
        let cos = Tensor::from_vec(
            vec![
                1.0f32, 1.0, 1.0, 1.0, // token 0: angle 0
                angle.cos(), angle.cos(), 1.0, 1.0, // token 1: first pair rotated by angle
            ],
            (1, 1, 2, 4),
            &dev,
        )
        .unwrap();
        let sin = Tensor::from_vec(
            vec![
                0.0f32, 0.0, 0.0, 0.0,
                angle.sin(), angle.sin(), 0.0, 0.0,
            ],
            (1, 1, 2, 4),
            &dev,
        )
        .unwrap();

        let x = Tensor::from_vec(
            vec![
                2.0f32, 3.0, 4.0, 5.0, // token 0
                1.0, 2.0, 3.0, 4.0, // token 1
                9.0, 8.0, 7.0, 6.0, // appended text token (unrotated)
            ],
            (1, 1, 3, 4),
            &dev,
        )
        .unwrap();

        let y = apply_interleaved_rope(&x, &cos, &sin).unwrap();
        let vals: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();

        // Token 0 unchanged
        assert!((vals[0] - 2.0).abs() < 1e-6);
        assert!((vals[1] - 3.0).abs() < 1e-6);
        // Token 1 pair (1, 2) rotated by angle: (1*cos - 2*sin, 2*cos + 1*sin)
        assert!((vals[4] - (1.0 * angle.cos() - 2.0 * angle.sin())).abs() < 1e-5);
        assert!((vals[5] - (2.0 * angle.cos() + 1.0 * angle.sin())).abs() < 1e-5);
        // Token 2 (text tail) untouched
        assert_eq!(&vals[8..12], &[9.0, 8.0, 7.0, 6.0]);
    }

    #[test]
    fn unpatchify_places_patch_pixels_at_exact_coordinates() {
        let dev = Device::Cpu;
        let mut patches = vec![0.0f32; NUM_LATENT_TOKENS * PATCH_PIXELS];
        // Set patch (gh=1, gw=2), local pixel (ph=3, pw=4) to RGB (1.0, 0.5, 0.0)
        let patch_idx = 1 * GRID_SIZE + 2;
        let local_idx = (3 * PATCH_SIZE + 4) * 3;
        patches[patch_idx * PATCH_PIXELS + local_idx] = 1.0;
        patches[patch_idx * PATCH_PIXELS + local_idx + 1] = 0.5;
        patches[patch_idx * PATCH_PIXELS + local_idx + 2] = 0.0;

        let t = Tensor::from_vec(patches, (1, NUM_LATENT_TOKENS, PATCH_PIXELS), &dev).unwrap();
        let img = unpatchify_to_rgb(&t).unwrap();
        assert_eq!(img.dimensions(), (512, 512));

        let px = img.get_pixel(2 * 16 + 4, 1 * 16 + 3);
        assert_eq!(px.0, [255, 128, 0]);
        assert_eq!(img.get_pixel(0, 0).0, [0, 0, 0]);
    }

    #[test]
    #[ignore]
    fn smoke_real_unified_generation() {
        let unified = std::path::PathBuf::from(
            std::env::var("GENSLIDE_UNIFIED_PATH").expect("set GENSLIDE_UNIFIED_PATH"),
        );
        let qwen_dir = std::path::PathBuf::from(
            std::env::var("GENSLIDE_QWEN_DIR").expect("set GENSLIDE_QWEN_DIR"),
        );
        let steps: u32 = std::env::var("GENSLIDE_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let cfg: f64 = std::env::var("GENSLIDE_CFG")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6.0);
        let prompt = std::env::var("GENSLIDE_SMOKE_PROMPT")
            .unwrap_or_else(|_| "a corgi wearing sunglasses on a beach at sunset".to_string());
        let seed: u64 = std::env::var("GENSLIDE_SMOKE_SEED")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let (pipe, dev_label) = UnifiedPipeline::load(
            &unified,
            &qwen_dir.join("model.safetensors"),
            &qwen_dir.join("tokenizer.json"),
        )
        .expect("UnifiedPipeline::load failed");
        eprintln!("Loaded Unified-LDM on {dev_label}");

        let cancel = AtomicBool::new(false);
        let outcome = pipe
            .generate(&prompt, steps, cfg, Some(seed), &cancel, |step, total, secs| {
                eprintln!("PROGRESS {step}/{total} ({secs:.2}s)");
            })
            .expect("generate failed");

        match outcome {
            GenerateOutcome::Image(img) => {
                assert_eq!(img.dimensions(), (512, 512));
                if let Ok(out) = std::env::var("GENSLIDE_SMOKE_OUT") {
                    img.save(&out).expect("failed to save smoke image");
                    eprintln!("Saved smoke image to {out}");
                }
            }
            GenerateOutcome::Cancelled => panic!("unexpectedly cancelled"),
        }
    }
}
