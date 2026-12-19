"""Caramel-2: text to speech on NVIDIA CUDA / CPU (PyTorch port of the MLX implementation).

This is a line-for-line port of caramel.py (Apple MLX) to PyTorch so the same
weights run on Windows/Linux machines with or without an NVIDIA GPU.  All
weights are loaded from the original safetensors files unchanged; the original
q/k/v and gate/up projections are fused in memory exactly like the MLX loader.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import ndimage, signal
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")

DTYPE = torch.bfloat16


class GenerationCancelled(Exception):
    """Raised when a generation is stopped through the cancel callback."""


def _pick_device() -> torch.device:
    pref = os.environ.get("CARAMEL_DEVICE")
    if pref:
        dev = torch.device(pref)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone (PyTorch)
# ---------------------------------------------------------------------------

class _Params:
    """Tracks which checkpoint tensors were consumed so we can verify strict loading."""

    def __init__(self, sd: Dict[str, torch.Tensor]):
        self.sd = sd
        self.used = set()

    def __getitem__(self, key: str) -> torch.Tensor:
        self.used.add(key)
        return self.sd[key]

    def unused(self) -> set:
        return set(self.sd) - self.used


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    q_out = ((qf * cos) + (_rotate_half(qf) * sin)).to(dtype)
    k_out = ((kf * cos) + (_rotate_half(kf) * sin)).to(dtype)
    return q_out, k_out


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int,
                 device: torch.device):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = torch.tensor(np.cos(angles) * factor, dtype=torch.float32, device=device)
        self.sin = torch.tensor(np.sin(angles) * factor, dtype=torch.float32, device=device)

    def slice(self, length: int, offset: int = 0):
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos: int):
        return self.cos[pos].view(1, 1, 1, -1), self.sin[pos].view(1, 1, 1, -1)


class Attention:
    def __init__(self, sd: _Params, pre: str, heads: int, kv_heads: int, head_dim: int):
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_w = sd[pre + "self_attn.qkv_proj.weight"]
        self.o_w = sd[pre + "self_attn.o_proj.weight"]

    def __call__(self, x: torch.Tensor, rope, causal: bool, past_kv=None):
        B, L, _ = x.shape
        q, k, v = torch.split(F.linear(x, self.qkv_w), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0].shape[2]
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        mask = None
        if causal and (L > 1 or past_kv is not None):
            kv_len = k.shape[2]
            # MLX "causal" is lower-right aligned: last query aligns with last key.
            qi = torch.arange(L, device=x.device).unsqueeze(1)
            kj = torch.arange(kv_len, device=x.device).unsqueeze(0)
            allowed = kj <= qi + past_len
            mask = torch.where(allowed, 0.0, -1e9).to(q.dtype)
        rep = self.heads // self.kv_heads
        k_att = k.repeat_interleave(rep, dim=1)
        v_att = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, L, self.q_dim)
        return F.linear(out, self.o_w), (k, v)

    def step(self, x: torch.Tensor, rope, kc: torch.Tensor, vc: torch.Tensor, pos: int, mask: torch.Tensor):
        B = x.shape[0]
        q, k, v = torch.split(F.linear(x, self.qkv_w), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        kc[:, :, pos, :] = k[:, :, 0, :]
        vc[:, :, pos, :] = v[:, :, 0, :]
        rep = self.heads // self.kv_heads
        k_att = kc.repeat_interleave(rep, dim=1)
        v_att = vc.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, 1, self.q_dim)
        return F.linear(out, self.o_w), kc, vc


class SwiGLU:
    def __init__(self, sd: _Params, pre: str, intermediate: int):
        self.intermediate = intermediate
        self.gate_up_w = sd[pre + "mlp.gate_up_proj.weight"]
        self.down_w = sd[pre + "mlp.down_proj.weight"]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        gu = F.linear(x, self.gate_up_w)
        g, u = torch.split(gu, [self.intermediate, self.intermediate], dim=-1)
        return F.linear(F.silu(g) * u, self.down_w)


class TransformerBlock:
    def __init__(self, sd: _Params, pre: str, hidden: int, intermediate: int, heads: int,
                 kv_heads: int, head_dim: int, eps: float):
        self.self_attn = Attention(sd, pre, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(sd, pre, intermediate)
        self.norm1_w = sd[pre + "input_layernorm.weight"]
        self.norm2_w = sd[pre + "post_attention_layernorm.weight"]
        self.eps = eps

    def __call__(self, x: torch.Tensor, rope, causal: bool, past_kv=None):
        h, kv = self.self_attn(_rms_norm(x, self.norm1_w, self.eps), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(_rms_norm(x, self.norm2_w, self.eps)), kv

    def step(self, x: torch.Tensor, rope, kc: torch.Tensor, vc: torch.Tensor, pos: int, mask: torch.Tensor):
        h, kc, vc = self.self_attn.step(_rms_norm(x, self.norm1_w, self.eps), rope, kc, vc, pos, mask)
        x = x + h
        return x + self.mlp(_rms_norm(x, self.norm2_w, self.eps)), kc, vc


class TransformerStack:
    def __init__(self, sd: _Params, pre: str, hidden: int, intermediate: int, layers: int,
                 heads: int, kv_heads: int, head_dim: int, eps: float, vocab_size: int = 0,
                 rope: Optional[RotaryTable] = None):
        self.embed_w = sd[pre + "embed_tokens.weight"] if vocab_size > 0 else None
        self.layers = [TransformerBlock(sd, pre + f"layers.{i}.", hidden, intermediate, heads,
                                        kv_heads, head_dim, eps) for i in range(layers)]
        self.norm_w = sd[pre + "norm.weight"]
        self.eps = eps
        self.rope = rope

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.embed_w)

    def __call__(self, x: torch.Tensor, causal: bool = True, past_kvs=None, pos_offset: int = 0):
        rope = self.rope.slice(x.shape[1], pos_offset) if self.rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return _rms_norm(x, self.norm_w, self.eps), kvs

    def step(self, x: torch.Tensor, kcs, vcs, pos: int, mask: torch.Tensor):
        rope = self.rope.at(pos) if self.rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return _rms_norm(x, self.norm_w, self.eps), nks, nvs


class BottleneckQuantizer:
    def __init__(self, sd: _Params, pre: str, dim: int, latent_dim: int, scale: int):
        self.scale = float(scale)
        self.in_w = sd[pre + "in_proj.weight"]
        self.in_b = sd[pre + "in_proj.bias"]
        self.out_w = sd[pre + "out_proj.weight"]
        self.out_b = sd[pre + "out_proj.bias"]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(F.linear(x, self.in_w, self.in_b))
        return F.linear(torch.round(h * self.scale) / self.scale, self.out_w, self.out_b)


class PatchEncoder:
    def __init__(self, sd: _Params, pre: str, cfg: dict, kv_heads: int, eps: float,
                 rope: RotaryTable, feat_dim: int):
        h = cfg["hidden_size"]
        self.special_token = sd[pre + "special_token"]
        self.in_w = sd[pre + "in_proj.weight"]
        self.in_b = sd[pre + "in_proj.bias"]
        self.encoder = TransformerStack(sd, pre + "encoder.", h, cfg["intermediate_size"],
                                        cfg["num_layers"], cfg["num_heads"], kv_heads,
                                        cfg["head_dim"], eps, rope=rope)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, _ = x.shape
        h = F.linear(x, self.in_w, self.in_b)
        cls = self.special_token.to(h.dtype).expand(B, T, 1, h.shape[-1])
        out, _ = self.encoder(torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP:
    def __init__(self, sd: _Params, pre: str):
        self.w1 = sd[pre + "linear_1.weight"]
        self.b1 = sd[pre + "linear_1.bias"]
        self.w2 = sd[pre + "linear_2.weight"]
        self.b2 = sd[pre + "linear_2.bias"]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, self.w1, self.b1)), self.w2, self.b2)


class FlowEstimator:
    def __init__(self, sd: _Params, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable,
                 feat_dim: int, device: torch.device):
        h = cfg["hidden_size"]
        self.hidden = h
        self.device = device
        self.in_w = sd["in_proj.weight"]
        self.in_b = sd["in_proj.bias"]
        self.cond_w = sd["cond_proj.weight"]
        self.cond_b = sd["cond_proj.bias"]
        self.out_w = sd["out_proj.weight"]
        self.out_b = sd["out_proj.bias"]
        self.time_mlp = TimeMLP(sd, "time_mlp.")
        self.delta_time_mlp = TimeMLP(sd, "delta_time_mlp.")
        self.decoder = TransformerStack(sd, "decoder.", h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)
        half = h // 2
        self._freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        self._freq_t = torch.tensor(self._freq, dtype=torch.float32, device=device)

    def _sin_emb(self, val: float) -> torch.Tensor:
        ang = 1000.0 * float(val) * self._freq_t
        emb = torch.cat([torch.sin(ang), torch.cos(ang)])[None, :]
        return emb.to(DTYPE)

    def time_table(self, t_span: np.ndarray) -> torch.Tensor:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        rows = [self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]]
        return torch.stack(rows, dim=0)[:, :, None, :]

    def velocity(self, x: torch.Tensor, both_mu: torch.Tensor, t_emb: torch.Tensor,
                 both_cond: torch.Tensor) -> torch.Tensor:
        xp = F.linear(x, self.in_w, self.in_b)
        t = t_emb.expand(both_mu.shape[0], 1, self.hidden)
        seq = torch.cat([both_mu, t, both_cond, torch.cat([xp, xp], dim=0)], dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        start = both_cond.shape[1] + both_mu.shape[1] + 1
        return F.linear(hidden[:, start:, :], self.out_w, self.out_b)


class CaramelAcousticModel:
    def __init__(self, cfg: dict, sd: _Params, device: torch.device):
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"], device)
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"],
                                 b["rope_orig_max_pos"], b["rope_short_factor"], b["rope_long_factor"],
                                 64, device)
        self.base_lm = TransformerStack(sd, "base_lm.", b["hidden_size"], b["intermediate_size"],
                                        b["num_layers"], b["num_heads"], b["num_kv_heads"],
                                        b["head_dim"], b["rms_eps"], vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(sd, "residual_lm.", b["hidden_size"], b["intermediate_size"],
                                            b["residual_layers"], b["num_heads"], b["num_kv_heads"],
                                            b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(sd, "feat_encoder.", cfg["encoder"], b["num_kv_heads"],
                                         b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(sd, cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope,
                                       cfg["feat_dim"], device)
        self.fsq_layer = BottleneckQuantizer(sd, "fsq_layer.", b["hidden_size"], cfg["fsq_dim"],
                                             cfg["fsq_scale"])
        self.enc_to_lm_w = sd["enc_to_lm_proj.weight"]
        self.enc_to_lm_b = sd["enc_to_lm_proj.bias"]
        self.lm_to_dit_w = sd["lm_to_dit_proj.weight"]
        self.lm_to_dit_b = sd["lm_to_dit_proj.bias"]
        self.res_to_dit_w = sd["res_to_dit_proj.weight"]
        self.res_to_dit_b = sd["res_to_dit_proj.bias"]
        self.fusion_w = sd["fusion_concat_proj.weight"]
        self.fusion_b = sd["fusion_concat_proj.bias"]
        self.stop_proj_w = sd["stop_proj.weight"]
        self.stop_proj_b = sd["stop_proj.bias"]
        self.stop_head_w = sd["stop_head.weight"]
        # estimator projections are also kept here for the hot loop
        self.cond_proj_w = self.estimator.cond_w
        self.cond_proj_b = self.estimator.cond_b


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder (PyTorch)
# ---------------------------------------------------------------------------

class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int], device: torch.device):
        from safetensors.torch import load_file
        sd = load_file(str(path))
        T = lambda name: sd[name].to(device=device, dtype=torch.float32).contiguous()
        self.device = device
        self.rates = rates
        # MLX conv1d weights are (out, kernel, in/groups); torch wants (out, in/groups, kernel).
        self.in0_w = T("in0.w").permute(0, 2, 1).contiguous()
        self.in0_b = T("in0.b")
        self.in0_g = int(sd["in0.w"].shape[0])
        self.in1_w = T("in1.w").permute(0, 2, 1).contiguous()
        self.in1_b = T("in1.b")
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                w1 = T(f"{rp}.w1")
                rus.append((T(f"{rp}.a0"), w1.permute(0, 2, 1).contiguous(), T(f"{rp}.b1"),
                            int(sd[f"{rp}.w1"].shape[0]), dil, 6 * dil, T(f"{rp}.a2"),
                            T(f"{rp}.w3").permute(0, 2, 1).contiguous(), T(f"{rp}.b3")))
            # MLX conv_transpose1d weights are (out, kernel, in); torch wants (in, out, kernel).
            up_w = T(f"{bp}.up_w").permute(2, 0, 1).contiguous()
            self.blocks.append((T(f"{bp}.sr_scale"), T(f"{bp}.sr_bias"), T(f"{bp}.up_a"),
                                up_w, T(f"{bp}.up_b"), stride, pad * 2 - (stride % 2), rus))
        self.out_a = T("out.a")
        self.out_w = T("out.w").permute(0, 2, 1).contiguous()
        self.out_b = T("out.b")

    @staticmethod
    def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        s = torch.sin(a * x)
        return x + (1.0 / (a + 1e-9)) * (s * s)

    @staticmethod
    def _cconv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad: int = 0,
               dil: int = 1, groups: int = 1) -> torch.Tensor:
        if pad > 0:
            x = F.pad(x, (0, 0, pad, 0))
        y = F.conv1d(x.transpose(1, 2), w, b, stride=1, padding=0, dilation=dil, groups=groups)
        return y.transpose(1, 2)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance (1, frames, 64) or carry convolution history between live chunks."""
        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                if key in state:
                    x = torch.cat([state[key], x], dim=1)
                else:
                    x = F.pad(x, (0, 0, pad, 0))
                state[key] = x[:, -pad:, :].clone()
                pad = 0
            return self._cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        x = causal("in", latents.to(torch.float32), self.in0_w, self.in0_b, 6, groups=self.in0_g)
        x = self._cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = self._snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x.transpose(1, 2), up_w, stride=stride, padding=0).transpose(1, 2)
            if state is not None and trim:
                tail = x[:, -trim:, :].clone()
                x = x[:, :-trim, :]
                if i in state:
                    x = torch.cat([x[:, :trim, :] + state[i], x[:, trim:, :]], dim=1)
                state[i] = tail
            elif trim:
                x = x[:, :-trim, :]
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), self._snake(x, a0), w1, b1, pad, groups=g1, dil=dil)
                x = x + self._cconv(self._snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(causal("out", self._snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, :, 0].float().cpu().numpy()


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Output voice conditioning
    ffmpeg = shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None)
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        enc = subprocess.check_output(
            ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                        "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"],
            input=(y * scale).astype("<f4").tobytes(),
        )
        dec = subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"], input=enc)
        y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & demonic/creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS, device: Optional[torch.device] = None):
        self.device = torch.device(device) if device is not None else _pick_device()
        if self.device.type == "cuda":
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
        self.cfg = json.loads((Path(weights_dir) / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])

        self.tokenizer = CaramelTokenizer(Path(weights_dir) / "tokenizer.json")

        from safetensors.torch import load_file
        raw_voices = load_file(str(Path(weights_dir) / "voices.safetensors"))
        self.voices: Dict[str, Dict[str, object]] = {}
        for v in VOICES:
            if f"{v}.bk" in raw_voices:
                bk = raw_voices[f"{v}.bk"]
                self.voices[v] = {
                    "bk": [bk[i].to(device=self.device, dtype=DTYPE) for i in range(bk.shape[0])],
                    "bv": [raw_voices[f"{v}.bv"][i].to(device=self.device, dtype=DTYPE) for i in range(bk.shape[0])],
                    "rk": [raw_voices[f"{v}.rk"][i].to(device=self.device, dtype=DTYPE) for i in range(raw_voices[f"{v}.rk"].shape[0])],
                    "rv": [raw_voices[f"{v}.rv"][i].to(device=self.device, dtype=DTYPE) for i in range(raw_voices[f"{v}.rv"].shape[0])],
                    "vec": raw_voices[f"{v}.vec"].float().cpu().numpy(),
                    "prefix_len": int(bk.shape[3]),
                }
        del raw_voices

        raw = load_file(str(Path(weights_dir) / "model.safetensors"))
        renamed = {(k[len("feat_decoder.estimator."):] if k.startswith("feat_decoder.estimator.") else k): v
                   for k, v in raw.items()}
        fused = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[:-len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = torch.cat([renamed[qk], renamed[kk], renamed[vk]], dim=0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[:-len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = torch.cat([renamed[gk], renamed[uk]], dim=0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        del raw, renamed
        fused = {k: v.to(device=self.device, dtype=DTYPE) for k, v in fused.items()}
        params = _Params(fused)
        self.model = CaramelAcousticModel(self.cfg, params, self.device)
        unused = params.unused()
        if unused:
            raise RuntimeError(f"checkpoint tensors not loaded: {sorted(unused)}")
        del fused, params

        self.vocoder = CaramelVocoder(Path(weights_dir) / "vocoder.safetensors", self.cfg["vocoder_rates"], self.device)

        self._sched_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = torch.tensor(t_span[:-1] - t_span[1:], dtype=torch.float32, device=self.device)
            ws = torch.tensor(w_np, dtype=torch.float32, device=self.device)
            t_embs = self.model.estimator.time_table(t_span)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _flow_step(self, b, x, both_mu, t_emb, both_cond, w_s, dt_s):
        vel = self.model.estimator.velocity(x, both_mu, t_emb, both_cond)
        pos_v, neg_v = vel[:b], vel[b:]
        pf = pos_v.float().reshape(b, -1)
        nf = neg_v.float().reshape(b, -1)
        st = (pf * nf).sum(dim=1, keepdim=True) / ((nf * nf).sum(dim=1, keepdim=True) + 1e-8)
        base = neg_v * st.reshape(b, 1, 1).to(pos_v.dtype)
        guided = base + (w_s * (pos_v - base).float()).to(pos_v.dtype)
        return x - dt_s.to(x.dtype) * guided

    def _ar_step(self, lm_h, pred_feat, pos, base_k, base_v, res_k, res_v, cache_len):
        m = self.model
        stop = torch.argmax(F.linear(F.silu(F.linear(lm_h, m.stop_proj_w, m.stop_proj_b)), m.stop_head_w), dim=-1)
        emb = F.linear(m.feat_encoder(pred_feat[:, None, :, :]), m.enc_to_lm_w, m.enc_to_lm_b)
        idx = torch.arange(cache_len, device=self.device)
        zero = torch.tensor(0.0, dtype=DTYPE, device=self.device)
        neg = torch.tensor(-1e9, dtype=DTYPE, device=self.device)
        mask = torch.where(idx <= pos, zero, neg).view(1, 1, 1, -1)
        nlm, nbk, nbv = m.base_lm.step(emb, base_k, base_v, pos, mask)
        nlm_q = m.fsq_layer(nlm)
        rin = F.linear(torch.cat([nlm_q, emb], dim=-1), m.fusion_w, m.fusion_b)
        nres, nrk, nrv = m.residual_lm.step(rin, res_k, res_v, pos, mask)
        return stop, nlm_q[:, 0, :], nres[:, 0, :], nbk, nbv, nrk, nrv

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str,
                        max_seconds: Optional[float] = None):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        if not str(text).strip():
            raise ValueError("Input text cannot be empty.")
        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_prefix_len = int(v["prefix_len"])

        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        if prefix_len >= cache_len - 1:
            raise ValueError("Input text is too long for the model. Split it into shorter lines.")
        cap = min(cap, max(1, cache_len - prefix_len - 1))
        if max_seconds is not None and max_seconds > 0:
            cap = min(cap, max(1, int(round(float(max_seconds) * 6.25))))  # one patch = 160 ms

        m = self.model
        tok = torch.tensor(np.array(text_ids, dtype=np.int32)[None, :], dtype=torch.long, device=self.device)
        text_emb = m.base_lm.embed(tok)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        lm_h = enc_out[:, -1, :]

        res_in = F.linear(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1), m.fusion_w, m.fusion_b)
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len
        if pad > 0:
            base_k = [F.pad(kv[0], (0, 0, 0, pad)) for kv in base_kvs]
            base_v = [F.pad(kv[1], (0, 0, 0, pad)) for kv in base_kvs]
            res_k = [F.pad(kv[0], (0, 0, 0, pad)) for kv in res_kvs]
            res_v = [F.pad(kv[1], (0, 0, 0, pad)) for kv in res_kvs]
        else:
            base_k = [kv[0].contiguous() for kv in base_kvs]
            base_v = [kv[1].contiguous() for kv in base_kvs]
            res_k = [kv[0].contiguous() for kv in res_kvs]
            res_v = [kv[1].contiguous() for kv in res_kvs]
        prefix_cond = torch.zeros((1, self.patch_size, self.feat_dim), dtype=DTYPE, device=self.device)
        return lm_h, res_h, prefix_cond, (base_k, base_v, res_k, res_v), prefix_len, cap, cache_len

    @torch.no_grad()
    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str, schedule: str):
        """Single-take generator yielding one (1, patch_size, feat_dim) tensor per audio patch."""
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        m = self.model
        base_k, base_v, res_k, res_v = caches
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        noise = torch.randn((cap, 1, self.patch_size, self.feat_dim), generator=gen,
                            device=self.device, dtype=torch.float32).to(DTYPE)
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)

        for i in range(cap):
            mu = torch.cat([F.linear(lm_h, m.lm_to_dit_w, m.lm_to_dit_b),
                            F.linear(res_h, m.res_to_dit_w, m.res_to_dit_b)], dim=-1).reshape(1, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = F.linear(prefix_cond, m.cond_proj_w, m.cond_proj_b)
            both_cond = torch.cat([cp, cp], dim=0)
            x = noise[i]
            for j in range(zero, steps):
                x = self._flow_step(1, x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x
            out = self._ar_step(lm_h, pred, prefix_len + i, base_k, base_v, res_k, res_v, cache_len)
            stop, lm_h, res_h, base_k, base_v, res_k, res_v = out
            prefix_cond = pred
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    @torch.no_grad()
    def _patches_batch(self, text: str, voice: str, seed: int, steps: int, style: str,
                       schedule: str, batch_size: int, progress=None,
                       max_seconds: Optional[float] = None, cancel=None) -> list:
        """Generate up to 4 seeds in parallel using one shared prefix prefill."""
        b = max(1, min(4, int(batch_size)))
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule, max_seconds=max_seconds
        )
        m = self.model
        base_k, base_v, res_k, res_v = caches
        if b > 1:
            lm_h = lm_h.repeat(b, 1)
            res_h = res_h.repeat(b, 1)
            prefix_cond = prefix_cond.repeat(b, 1, 1)
            base_k = [c.repeat(b, 1, 1, 1) for c in base_k]
            base_v = [c.repeat(b, 1, 1, 1) for c in base_v]
            res_k = [c.repeat(b, 1, 1, 1) for c in res_k]
            res_v = [c.repeat(b, 1, 1, 1) for c in res_v]

        noises = []
        for k in range(b):
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed) + k)
            n = torch.randn((cap, 1, self.patch_size, self.feat_dim), generator=gen,
                            device=self.device, dtype=torch.float32).to(DTYPE)
            noises.append(n)
        noise = torch.cat(noises, dim=1) if b > 1 else noises[0]

        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens = []
        runaway_cap = cap
        words = len(re.sub(r"<p:\d+>", " ", text).split())
        est_patches = max(12, int(words * 2.4) + 8)
        if progress is not None:
            progress(0.0)

        for i in range(cap):
            if cancel is not None and cancel():
                raise GenerationCancelled("Generation cancelled.")
            mu = torch.cat([F.linear(lm_h, m.lm_to_dit_w, m.lm_to_dit_b),
                            F.linear(res_h, m.res_to_dit_w, m.res_to_dit_b)], dim=-1).reshape(b, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = F.linear(prefix_cond, m.cond_proj_w, m.cond_proj_b)
            both_cond = torch.cat([cp, cp], dim=0)

            x = noise[i]
            for j in range(zero, steps):
                x = self._flow_step(b, x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            out = self._ar_step(lm_h, pred, prefix_len + i, base_k, base_v, res_k, res_v, cache_len)
            stop, lm_h, res_h, base_k, base_v, res_k, res_v = out
            prefix_cond = pred

            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k:k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)

            if progress is not None:
                progress(min(1.0, (i + 1) / min(est_patches, cap)))
            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break

        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]

    def stream(self, text: str, voice: str = VOICES[0]) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        state = {}
        pending = []
        with torch.no_grad():
            for patch in self._patches(text, voice, 697, 7, "normal", "cosine125_180"):
                pending.append(patch)
                if len(pending) == 2:  # 320 ms of audio
                    yield self.vocoder.decode(torch.cat(pending, dim=1), state)
                    pending.clear()
            if pending:
                yield self.vocoder.decode(pending[0], state)

    @torch.no_grad()
    def generate(self, text: str, voice: str = "caramel-2-female", seed: int = 697,
                 steps: int = 16, style: str = "normal", schedule: str = "cosine125_180",
                 output: Optional[Path] = None, best_of: int = 4,
                 keep_all: bool = False, max_seconds: Optional[float] = None,
                 progress=None, cancel=None) -> Tuple[Path, float, float]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        best_of = max(1, int(best_of))

        def report(stage: str, frac: float) -> None:
            if progress is not None:
                try:
                    progress(stage, max(0.0, min(1.0, float(frac))))
                except Exception:
                    pass

        def check_cancel() -> None:
            if cancel is not None and cancel():
                raise GenerationCancelled("Generation cancelled.")

        t0 = time.perf_counter()
        report("preparing", 0.01)
        check_cancel()
        raw_cands = []
        done_seeds = 0
        num_chunks = (best_of + 3) // 4
        ci = 0
        while done_seeds < best_of:
            chunk = min(4, best_of - done_seeds)
            lo = 0.03 + 0.75 * (ci / num_chunks)
            hi = 0.03 + 0.75 * ((ci + 1) / num_chunks)

            def chunk_progress(frac, lo=lo, hi=hi):
                report("sampling", lo + (hi - lo) * frac)

            raw_cands.extend(self._patches_batch(text, voice, seed + done_seeds, steps, style, schedule, chunk,
                                                 progress=chunk_progress, max_seconds=max_seconds, cancel=cancel))
            done_seeds += chunk
            ci += 1
        decoded = []
        for idx, (patches, stopped) in enumerate(raw_cands):
            check_cancel()
            report("vocoder", 0.80 + 0.13 * (idx / max(1, len(raw_cands))))
            wav = self.vocoder.decode(patches)
            decoded.append((patches.float().cpu().numpy(), wav, stopped))
        check_cancel()
        report("mastering", 0.94)
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        check_cancel()

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.wav", take + 1
        else:
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report("saving", 0.97)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")

        if keep_all and len(decoded) > 1:
            for k, (_, wav_k, _) in enumerate(decoded):
                report("saving", 0.97 + 0.02 * (k / len(decoded)))
                take_wav = wav if k == best_idx else _master_audio(wav_k, SAMPLE_RATE)
                take_path = out_path.with_name(f"{out_path.stem}_take{k + 1}.wav")
                sf.write(str(take_path), take_wav, SAMPLE_RATE, subtype="PCM_24")

        elapsed = time.perf_counter() - t0
        duration = len(wav) / SAMPLE_RATE
        report("done", 1.0)
        return out_path, duration, elapsed


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 speech synthesis (PyTorch CUDA/CPU port).")
    parser.add_argument("text", help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).")
    parser.add_argument("-v", "--voice", choices=VOICES, default="caramel-2-female", help="Voice (default: caramel-2-female).")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("-o", "--output", type=Path, help="Output file name, saved inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--steps", type=int, default=16, help="Flow steps (default: 16; 10 is faster).")
    parser.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4, 5, 6, 7, 8),
                        help="Candidates to generate and auto-select from, 1-8 (default: 4; 5-8 run in extra parallel batches and are slower).")
    parser.add_argument("--all-takes", action="store_true",
                        help="Also save every candidate take next to the best one (name_take1.wav, name_take2.wav, ...) so you can listen and pick by ear.")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Optional safety cap on generated audio length per take, in seconds.")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("there is no text to speak")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not (WEIGHTS / "model.safetensors").exists():
        parser.error(f"the model isn't in {WEIGHTS}. README.md has the download command.")

    engine = CaramelEngine()
    path, duration, elapsed = engine.generate(args.text, voice=args.voice, seed=args.seed, steps=args.steps,
                                              style=args.tone, schedule=args.schedule, output=args.output,
                                              best_of=args.best_of, keep_all=args.all_takes,
                                              max_seconds=args.max_seconds)
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
