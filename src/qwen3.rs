use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{rms_norm, silu, softmax_last_dim};
use tokenizers::{EncodeOptions, Tokenizer};

const CHAT_PREFIX: &str = "<|im_start|>user\n";
const CHAT_SUFFIX: &str = "<|im_end|>";

const NUM_LAYERS: usize = 28;
const HIDDEN_SIZE: usize = 1024;
const NUM_HEADS: usize = 16;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const KV_GROUPS: usize = NUM_HEADS / NUM_KV_HEADS;
const RMS_NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 1_000_000.0;
const MAX_LENGTH: usize = 256;

fn encode_ids_no_specials(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let encodings = tokenizer
        .encode(text, &EncodeOptions::no_specials())
        .wait()
        .map_err(|e| format!("tokenization failed: {e}"))?;
    Ok(encodings
        .first()
        .map(|enc| enc.ids().to_vec())
        .unwrap_or_default())
}

/// Memory-mapped frozen Qwen3-0.6B text encoder matching `unified/modules/text.py`.
///
/// Streams transformer layers directly from the mmap'd safetensors file on demand so
/// persistent RAM usage stays minimal while full F32 SIMD matmul is used during encoding.
pub struct Qwen3Encoder {
    tokenizer: Tokenizer,
    weights: MmapedSafetensors,
    device: Device,
    prefix_ids: Vec<u32>,
    suffix_ids: Vec<u32>,
    cache: Mutex<Option<(String, Option<Tensor>)>>,
}

impl Qwen3Encoder {
    pub fn load(model_path: &Path, tokenizer_path: &Path, device: Device) -> Result<Self, String> {
        let tokenizer = tokenizers::from_file(tokenizer_path)
            .map_err(|e| format!("failed to load Qwen3 tokenizer: {e}"))?;

        // SAFETY: The safetensors file is owned by our local models/ directory and is
        // never mutated while mapped.
        let weights = unsafe {
            MmapedSafetensors::new(model_path)
                .map_err(|e| format!("failed to mmap Qwen3 weights: {e}"))?
        };

        // Validate key tensors exist early so corrupted files fail fast on startup.
        for key in [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.norm.weight",
        ] {
            if weights.get(key).is_err() {
                return Err(format!("Qwen3 checkpoint missing expected tensor '{key}'"));
            }
        }

        let prefix_ids = encode_ids_no_specials(&tokenizer, CHAT_PREFIX)
            .map_err(|e| format!("failed to encode chat prefix: {e}"))?;
        let suffix_ids = encode_ids_no_specials(&tokenizer, CHAT_SUFFIX)
            .map_err(|e| format!("failed to encode chat suffix: {e}"))?;

        if prefix_ids.is_empty() || suffix_ids.is_empty() {
            return Err("Qwen3 tokenizer produced empty chat prefix or suffix".to_string());
        }

        Ok(Self {
            tokenizer,
            weights,
            device,
            prefix_ids,
            suffix_ids,
            cache: Mutex::new(None),
        })
    }

    /// Encode a single caption into float32 hidden states `[1, L, 1024]`, or `Ok(None)` if
    /// the caption tokenizes to empty. Returns `Ok(None)` if `cancel` is triggered.
    pub fn encode(&self, prompt: &str, cancel: &AtomicBool) -> Result<Option<Tensor>, String> {
        if let Ok(guard) = self.cache.lock() {
            if let Some((cached_prompt, cached_feats)) = guard.as_ref() {
                if cached_prompt == prompt {
                    return Ok(cached_feats.clone());
                }
            }
        }

        let mut caption_ids = encode_ids_no_specials(&self.tokenizer, prompt)
            .map_err(|e| format!("Qwen3 tokenization failed: {e}"))?;

        let max_caption = MAX_LENGTH.saturating_sub(self.suffix_ids.len());
        caption_ids.truncate(max_caption);

        if caption_ids.is_empty() {
            if let Ok(mut guard) = self.cache.lock() {
                *guard = Some((prompt.to_string(), None));
            }
            return Ok(None);
        }

        let mut full_ids =
            Vec::with_capacity(self.prefix_ids.len() + caption_ids.len() + self.suffix_ids.len());
        full_ids.extend_from_slice(&self.prefix_ids);
        full_ids.extend_from_slice(&caption_ids);
        full_ids.extend_from_slice(&self.suffix_ids);

        let hidden = self
            .forward_ids(&full_ids, self.prefix_ids.len(), cancel)
            .map_err(|e| format!("Qwen3 forward failed: {e}"))?;

        if let Some(ref tensor) = hidden {
            if let Ok(mut guard) = self.cache.lock() {
                *guard = Some((prompt.to_string(), Some(tensor.clone())));
            }
        }
        Ok(hidden)
    }

    fn load_f32(&self, name: &str) -> Result<Tensor, String> {
        let t = self
            .weights
            .load(name, &self.device)
            .map_err(|e| format!("failed to load tensor '{name}': {e}"))?;
        t.to_dtype(DType::F32)
            .map_err(|e| format!("failed to cast tensor '{name}' to f32: {e}"))
    }

    fn forward_ids(
        &self,
        full_ids: &[u32],
        prefix_len: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<Tensor>, String> {
        let seq_len = full_ids.len();

        // Gather only the needed token rows in native BF16 on CPU before casting to F32
        // to avoid materializing the full [151936, 1024] embedding table in F32.
        let embed_weight = self
            .weights
            .load("model.embed_tokens.weight", &Device::Cpu)
            .map_err(|e| format!("embed_tokens load: {e}"))?;
        let idx = Tensor::new(full_ids, &Device::Cpu).map_err(|e| e.to_string())?;
        let mut x = embed_weight
            .index_select(&idx, 0)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_device(&self.device))
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| e.to_string())?;
        drop(embed_weight);

        let (cos, sin) = build_qwen3_rope(seq_len, HEAD_DIM, ROPE_THETA, &self.device)?;
        let causal_mask = build_causal_mask(seq_len, &self.device)?;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();

        for layer_idx in 0..NUM_LAYERS {
            if cancel.load(Ordering::SeqCst) {
                return Ok(None);
            }

            let prefix = format!("model.layers.{layer_idx}");
            let input_ln = self.load_f32(&format!("{prefix}.input_layernorm.weight"))?;
            let h = rms_norm(&x, &input_ln, RMS_NORM_EPS).map_err(|e| e.to_string())?;

            let q_proj = self.load_f32(&format!("{prefix}.self_attn.q_proj.weight"))?;
            let k_proj = self.load_f32(&format!("{prefix}.self_attn.k_proj.weight"))?;
            let v_proj = self.load_f32(&format!("{prefix}.self_attn.v_proj.weight"))?;
            let q_norm = self.load_f32(&format!("{prefix}.self_attn.q_norm.weight"))?;
            let k_norm = self.load_f32(&format!("{prefix}.self_attn.k_norm.weight"))?;

            let q = linear_3d_no_bias(&h, &q_proj)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))
                .and_then(|t| rms_norm(&t, &q_norm, RMS_NORM_EPS))
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .map_err(|e| e.to_string())?;

            let k = linear_3d_no_bias(&h, &k_proj)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))
                .and_then(|t| rms_norm(&t, &k_norm, RMS_NORM_EPS))
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .map_err(|e| e.to_string())?;

            let v = linear_3d_no_bias(&h, &v_proj)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .map_err(|e| e.to_string())?;

            let q = apply_split_rope(&q, &cos, &sin)?;
            let k = apply_split_rope(&k, &cos, &sin)?;

            let k = repeat_kv(&k, KV_GROUPS)?;
            let v = repeat_kv(&v, KV_GROUPS)?;

            let scores = q
                .matmul(&k.transpose(2, 3).map_err(|e| e.to_string())?)
                .and_then(|s| s * scale)
                .and_then(|s| s.broadcast_add(&causal_mask))
                .map_err(|e| e.to_string())?;
            let probs = softmax_last_dim(&scores).map_err(|e| e.to_string())?;
            let attn = probs
                .matmul(&v)
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape((1, seq_len, NUM_HEADS * HEAD_DIM)))
                .map_err(|e| e.to_string())?;

            let o_proj = self.load_f32(&format!("{prefix}.self_attn.o_proj.weight"))?;
            let attn_out = linear_3d_no_bias(&attn, &o_proj)?;
            x = (&x + &attn_out).map_err(|e| e.to_string())?;

            // SwiGLU MLP
            let post_ln = self.load_f32(&format!("{prefix}.post_attention_layernorm.weight"))?;
            let h = rms_norm(&x, &post_ln, RMS_NORM_EPS).map_err(|e| e.to_string())?;

            let gate_proj = self.load_f32(&format!("{prefix}.mlp.gate_proj.weight"))?;
            let up_proj = self.load_f32(&format!("{prefix}.mlp.up_proj.weight"))?;
            let down_proj = self.load_f32(&format!("{prefix}.mlp.down_proj.weight"))?;

            let gate = silu(&linear_3d_no_bias(&h, &gate_proj)?).map_err(|e| e.to_string())?;
            let up = linear_3d_no_bias(&h, &up_proj)?;
            let hidden_mlp = (&gate * &up).map_err(|e| e.to_string())?;
            let mlp_out = linear_3d_no_bias(&hidden_mlp, &down_proj)?;
            x = (&x + &mlp_out).map_err(|e| e.to_string())?;
        }

        let final_norm = self.load_f32("model.norm.weight")?;
        let x = rms_norm(&x, &final_norm, RMS_NORM_EPS).map_err(|e| e.to_string())?;

        // Strip the chat prefix tokens so only caption + `<|im_end|>` remain.
        let caption_len = seq_len.saturating_sub(prefix_len);
        let out = x
            .narrow(1, prefix_len, caption_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;

        debug_assert_eq!(out.dims(), &[1, caption_len, HIDDEN_SIZE]);
        Ok(Some(out))
    }
}

fn linear_3d_no_bias(x: &Tensor, weight: &Tensor) -> Result<Tensor, String> {
    let (b, s, in_dim) = x.dims3().map_err(|e| e.to_string())?;
    let (out_dim, _) = weight.dims2().map_err(|e| e.to_string())?;
    let x2d = x.reshape((b * s, in_dim)).map_err(|e| e.to_string())?;
    let wt = weight.t().map_err(|e| e.to_string())?;
    x2d.matmul(&wt)
        .and_then(|y| y.reshape((b, s, out_dim)))
        .map_err(|e| e.to_string())
}

pub(crate) fn build_qwen3_rope(
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor), String> {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();

    let mut cos_data = vec![0.0f32; seq_len * head_dim];
    let mut sin_data = vec![0.0f32; seq_len * head_dim];

    for pos in 0..seq_len {
        let base = pos * head_dim;
        for i in 0..half {
            let angle = (pos as f64) * inv_freq[i];
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            cos_data[base + i] = c;
            cos_data[base + i + half] = c;
            sin_data[base + i] = s;
            sin_data[base + i + half] = s;
        }
    }

    let cos = Tensor::from_vec(cos_data, (1, 1, seq_len, head_dim), device)
        .map_err(|e| e.to_string())?;
    let sin = Tensor::from_vec(sin_data, (1, 1, seq_len, head_dim), device)
        .map_err(|e| e.to_string())?;
    Ok((cos, sin))
}

/// Hugging Face / Qwen3 split-half RoPE: `rotate_half([x1, x2]) = [-x2, x1]`.
pub(crate) fn apply_split_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, String> {
    let head_dim = x.dim(3).map_err(|e| e.to_string())?;
    let half = head_dim / 2;
    let x1 = x.narrow(3, 0, half).map_err(|e| e.to_string())?;
    let x2 = x.narrow(3, half, half).map_err(|e| e.to_string())?;
    let neg_x2 = x2.neg().map_err(|e| e.to_string())?;
    let rotated = Tensor::cat(&[&neg_x2, &x1], 3).map_err(|e| e.to_string())?;
    let a = x.broadcast_mul(cos).map_err(|e| e.to_string())?;
    let b = rotated.broadcast_mul(sin).map_err(|e| e.to_string())?;
    (&a + &b).map_err(|e| e.to_string())
}

fn repeat_kv(x: &Tensor, groups: usize) -> Result<Tensor, String> {
    if groups == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, s, d) = x.dims4().map_err(|e| e.to_string())?;
    x.unsqueeze(2)
        .and_then(|t| t.expand((b, n_kv, groups, s, d)))
        .and_then(|t| t.reshape((b, n_kv * groups, s, d)))
        .and_then(|t| t.contiguous())
        .map_err(|e| e.to_string())
}

fn build_causal_mask(seq_len: usize, device: &Device) -> Result<Tensor, String> {
    let mut data = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            data[i * seq_len + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, seq_len), device).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_rope_matches_analytic_rotation() {
        let dev = Device::Cpu;
        let (cos, sin) = build_qwen3_rope(3, 4, 10000.0, &dev).unwrap();
        // Shape [1, 1, 3, 4]
        let x = Tensor::from_vec(
            vec![
                1.0f32, 2.0, 3.0, 4.0, // pos 0 -> identity
                1.0, 0.0, 0.0, 1.0, // pos 1
                0.5, -0.5, 1.5, -1.5, // pos 2
            ],
            (1, 1, 3, 4),
            &dev,
        )
        .unwrap();
        let y = apply_split_rope(&x, &cos, &sin).unwrap();
        let vals: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();

        // Position 0: angle = 0 -> unchanged
        assert!((vals[0] - 1.0).abs() < 1e-6);
        assert!((vals[1] - 2.0).abs() < 1e-6);
        assert!((vals[2] - 3.0).abs() < 1e-6);
        assert!((vals[3] - 4.0).abs() < 1e-6);

        // Position 1: freq_0 = 1.0, freq_1 = 0.01
        // For (x0=1, x2=0): y0 = cos(1), y2 = sin(1)
        // For (x1=0, x3=1): y1 = -sin(0.01), y3 = cos(0.01)
        assert!((vals[4] - 1.0f32.cos()).abs() < 1e-5);
        assert!((vals[5] + 0.01f32.sin()).abs() < 1e-5);
        assert!((vals[6] - 1.0f32.sin()).abs() < 1e-5);
        assert!((vals[7] - 0.01f32.cos()).abs() < 1e-5);
    }
}
