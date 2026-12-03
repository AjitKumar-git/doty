"""
Spectral H-Net Tokenizer — SDC v0.1 (Phase 0 & Phase 1 Prototype)
==================================================================

Isolated JAX prototype for Spectral Dynamic Chunking (SDC) native to
CerebroSpheroid. Does not modify existing V5 training pipelines.

Vocabulary layout (V = 272):
  - 0..255   : Raw UTF-8 bytes (lossless, zero <unk>)
  - 256..271 : 16 atomic protocol control tokens (forced chunk start)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
from jax import lax

from .doty_model import create_dct_matrix_jax, rms_norm, swiglu


BYTE_VOCAB_SIZE = 256
NUM_CONTROL_TOKENS = 16
TOTAL_VOCAB_SIZE = BYTE_VOCAB_SIZE + NUM_CONTROL_TOKENS  # 272

CONTROL_TOKENS: Dict[str, int] = {
    "<pad>": 256,
    "<s>": 257,
    "</s>": 258,
    "<|im_start|>": 259,
    "<|im_end|>": 260,
    "<think>": 261,
    "</think>": 262,
    "<tool_call>": 263,
    "</tool_call>": 264,
    "<tool_response>": 265,
    "</tool_response>": 266,
    "<|ctrl_11|>": 267,
    "<|ctrl_12|>": 268,
    "<|ctrl_13|>": 269,
    "<|ctrl_14|>": 270,
    "<|ctrl_15|>": 271,
}
ID_TO_CONTROL_TOKEN: Dict[int, str] = {v: k for k, v in CONTROL_TOKENS.items()}


@dataclass(frozen=True)
class ControlToken:
    """Explicit protocol-level control token marker (never confused with literal text)."""
    name: str

    def __post_init__(self) -> None:
        if self.name not in CONTROL_TOKENS:
            raise ValueError(f"Unknown control token: {self.name!r}")

    @property
    def token_id(self) -> int:
        return CONTROL_TOKENS[self.name]


def encode_bytes_with_controls(
    segments: Union[str, Sequence[Union[str, ControlToken]]],
) -> List[int]:
    """Encodes text and explicit ControlToken markers into 0..271 IDs.

    Literal strings (even if they contain '<|tool_call|>' or '<think>') are
    strictly encoded as raw UTF-8 bytes 0..255 so user text cannot forge
    protocol control tokens.
    """
    if isinstance(segments, str):
        return list(segments.encode("utf-8"))

    ids: List[int] = []
    for seg in segments:
        if isinstance(seg, ControlToken):
            ids.append(seg.token_id)
        elif isinstance(seg, str):
            ids.extend(seg.encode("utf-8"))
        else:
            raise TypeError(f"Unsupported segment type: {type(seg)!r}")
    return ids


def decode_bytes_with_controls(
    token_ids: Sequence[int],
    include_controls: bool = False,
) -> str:
    """Decodes 0..271 IDs back to UTF-8 text (lossless for byte spans)."""
    out_parts: List[str] = []
    byte_buf = bytearray()

    def _flush_bytes() -> None:
        if byte_buf:
            out_parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
            byte_buf.clear()

    for tid in token_ids:
        tid_int = int(tid)
        if 0 <= tid_int < BYTE_VOCAB_SIZE:
            byte_buf.append(tid_int)
        elif tid_int in ID_TO_CONTROL_TOKEN:
            _flush_bytes()
            if include_controls:
                out_parts.append(ID_TO_CONTROL_TOKEN[tid_int])
        else:
            raise ValueError(f"Token ID {tid_int} out of range [0, {TOTAL_VOCAB_SIZE - 1}]")

    _flush_bytes()
    return "".join(out_parts)


@dataclass
class SpectralTokenizerConfig:
    """Configuration for Spectral Dynamic Chunking (SDC v0.1)."""
    vocab_size: int = TOTAL_VOCAB_SIZE
    surface_dim: int = 640
    local_kernel_size: int = 3
    trans_embed_dim: int = 32
    target_chunk_len: float = 4.0
    boundary_threshold: float = 0.5
    use_spectral_features: bool = True
    use_spectral_pooling: bool = False  # Variant A (mean pooling) baseline
    use_residual_bypass: bool = True
    max_chunks_cap: Optional[int] = None  # None -> safe M_max = L


def init_spectral_tokenizer_params(
    key: jax.Array,
    config: SpectralTokenizerConfig,
) -> Dict[str, jnp.ndarray]:
    """Initializes Phase 0 & Phase 1 SDC parameters."""
    D = config.surface_dim
    V = config.vocab_size
    K_conv = config.local_kernel_size
    d_trans = config.trans_embed_dim

    keys = jax.random.split(key, 12)

    # Separate initialization for byte embeddings (0..255) and control tokens (256..271)
    byte_emb = jax.random.normal(keys[0], (BYTE_VOCAB_SIZE, D)) * 0.02
    ctrl_emb = jax.random.normal(keys[1], (NUM_CONTROL_TOKENS, D)) * 0.04
    emb_table = jnp.concatenate([byte_emb, ctrl_emb], axis=0)

    # Transition embedding factored as prev_byte + curr_byte projections -> d_trans
    # Avoids a V*V*d_trans table while capturing whitespace/punctuation/UTF-8 transitions.
    trans_prev = jax.random.normal(keys[2], (V, d_trans)) * 0.02
    trans_curr = jax.random.normal(keys[3], (V, d_trans)) * 0.02

    # Gate input dimension: [d_L, f_H, d_local] (3 scalars) + d_trans + D (curr embed)
    gate_in_dim = 3 + d_trans + D

    # SwiGLU hidden dim for local encoder and byte decoder (compact 2*D)
    ffn_dim = 2 * D

    # Initialize bias so initial boundary rate is near 1 / target_chunk_len
    rho_target = min(max(1.0 / max(config.target_chunk_len, 1.0), 1e-3), 1.0 - 1e-3)
    init_gamma = jnp.log(rho_target / (1.0 - rho_target))

    params: Dict[str, jnp.ndarray] = {
        "sdc.embedding.weight": emb_table,
        "sdc.conv_dw.weight": jax.random.normal(keys[4], (K_conv, D)) * (1.0 / jnp.sqrt(float(K_conv))),
        "sdc.conv_dw.bias": jnp.zeros((D,), dtype=jnp.float32),
        "sdc.enc_swiglu.fc_gate.weight": jax.random.normal(keys[5], (ffn_dim, D)) * 0.02,
        "sdc.enc_swiglu.fc_val.weight": jax.random.normal(keys[6], (ffn_dim, D)) * 0.02,
        "sdc.enc_swiglu.fc_down.weight": jax.random.normal(keys[7], (D, ffn_dim)) * 0.02,
        "sdc.enc_norm.weight": jnp.ones((D,), dtype=jnp.float32),
        "sdc.trans_prev.weight": trans_prev,
        "sdc.trans_curr.weight": trans_curr,
        "sdc.gate.weight": jax.random.normal(keys[8], (gate_in_dim,)) * 0.01,
        "sdc.gate.bias": jnp.array(init_gamma, dtype=jnp.float32),
        "sdc.pool_band_gains": jnp.ones((3,), dtype=jnp.float32),
        "sdc.dec_swiglu.fc_gate.weight": jax.random.normal(keys[9], (ffn_dim, 2 * D)) * 0.02,
        "sdc.dec_swiglu.fc_val.weight": jax.random.normal(keys[10], (ffn_dim, 2 * D)) * 0.02,
        "sdc.dec_swiglu.fc_down.weight": jax.random.normal(keys[11], (D, ffn_dim)) * 0.02,
        "sdc.dec_norm.weight": jnp.ones((D,), dtype=jnp.float32),
        "sdc.temperature_scale": jnp.array(1.0, dtype=jnp.float32),
    }
    return params


def causal_depthwise_conv1d(
    x: jnp.ndarray,
    weight: jnp.ndarray,
    bias: jnp.ndarray,
) -> jnp.ndarray:
    """Strictly causal depthwise 1D convolution with left padding only.

    Args:
        x: [B, L, D]
        weight: [K, D]
        bias: [D]
    Returns:
        [B, L, D] where output at t depends only on x[:, max(0, t-K+1):t+1, :].
    """
    K = weight.shape[0]
    B, L, D = x.shape
    if K > 1:
        x_padded = jnp.pad(x, ((0, 0), (K - 1, 0), (0, 0)), mode="constant")
    else:
        x_padded = x

    # Explicit causal tap summation (exact, zero future leakage, XLA-friendly for K=3)
    acc = jnp.zeros((B, L, D), dtype=x.dtype)
    for k in range(K):
        # k = 0 -> oldest tap (t - (K - 1)), k = K - 1 -> current tap (t)
        sl = x_padded[:, k : k + L, :]
        acc = acc + sl * weight[k][None, None, :].astype(x.dtype)
    return acc + bias[None, None, :].astype(x.dtype)


def causal_local_encoder(
    params: Dict[str, jnp.ndarray],
    token_ids: jnp.ndarray,
    config: SpectralTokenizerConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Phase 0 & Stage 2: Causal byte embedding + Conv1D + SwiGLU + RMSNorm."""
    emb = params["sdc.embedding.weight"][token_ids]  # [B, L, D]
    q = causal_depthwise_conv1d(emb, params["sdc.conv_dw.weight"], params["sdc.conv_dw.bias"])
    sw = swiglu(
        q,
        params["sdc.enc_swiglu.fc_gate.weight"],
        params["sdc.enc_swiglu.fc_val.weight"],
        params["sdc.enc_swiglu.fc_down.weight"],
        use_swiglu=True,
    )
    h = rms_norm(emb + sw, params["sdc.enc_norm.weight"])
    return h, emb


def extract_spectral_transition_features(
    h: jnp.ndarray,
    token_ids: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    config: SpectralTokenizerConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Computes strictly causal spectral and local transition features.

    Returns:
        u_t: [B, L, 3 + d_trans + D] boundary gate input features.
        h_hat: [B, L, D] feature-axis orthonormal DCT-II representation.
    """
    B, L, D = h.shape
    eps = 1e-6
    dct_mat = create_dct_matrix_jax(D).astype(h.dtype)
    h_hat = jnp.matmul(h, dct_mat.T)  # [B, L, D]

    low_d = D // 4
    mid_d = D // 2

    # Shift right by 1 with zero-pad at t=0 (strictly causal: only uses t-1 and t)
    h_prev = jnp.concatenate([jnp.zeros((B, 1, D), dtype=h.dtype), h[:, :-1, :]], axis=1)
    h_hat_prev = jnp.concatenate([jnp.zeros((B, 1, D), dtype=h.dtype), h_hat[:, :-1, :]], axis=1)
    prev_ids = jnp.concatenate([jnp.full((B, 1), CONTROL_TOKENS["<pad>"], dtype=token_ids.dtype), token_ids[:, :-1]], axis=1)

    if config.use_spectral_features:
        # Low-band cosine distance in [0, 2]
        low_curr = h_hat[..., :low_d].astype(jnp.float32)
        low_prev = h_hat_prev[..., :low_d].astype(jnp.float32)
        dot = jnp.sum(low_curr * low_prev, axis=-1)
        denom = jnp.linalg.norm(low_curr, axis=-1) * jnp.linalg.norm(low_prev, axis=-1) + eps
        d_low = 1.0 - (dot / denom)

        # High-band log relative spectral flux
        high_curr = h_hat[..., low_d + mid_d :].astype(jnp.float32)
        high_prev = h_hat_prev[..., low_d + mid_d :].astype(jnp.float32)
        flux_num = jnp.linalg.norm(high_curr - high_prev, axis=-1)
        flux_den = jnp.linalg.norm(high_prev, axis=-1) + eps
        f_high = jnp.log1p(flux_num / flux_den)
    else:
        d_low = jnp.zeros((B, L), dtype=jnp.float32)
        f_high = jnp.zeros((B, L), dtype=jnp.float32)

    # Local temporal transition in hidden space
    d_local = jnp.linalg.norm((h - h_prev).astype(jnp.float32), axis=-1) / (
        jnp.linalg.norm(h_prev.astype(jnp.float32), axis=-1) + eps
    )

    # Byte-level transition embedding (prev_id + curr_id)
    q_trans = (
        params["sdc.trans_prev.weight"][prev_ids]
        + params["sdc.trans_curr.weight"][token_ids]
    ).astype(jnp.float32)

    emb_curr = params["sdc.embedding.weight"][token_ids].astype(jnp.float32)

    u_t = jnp.concatenate(
        [
            d_low[..., None],
            f_high[..., None],
            d_local[..., None],
            q_trans,
            emb_curr,
        ],
        axis=-1,
    )
    return u_t, h_hat


def predict_boundaries(
    u_t: jnp.ndarray,
    token_ids: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    config: SpectralTokenizerConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Predicts start-of-chunk probabilities and STE hard boundaries.

    Conventions:
      - b_t = 1 iff byte t starts a new chunk.
      - b_0 = 1 always.
      - Control tokens (ID >= 256) always start a new chunk (p_t = 1, b_t = 1).

    Returns:
      b_ste: [B, L] straight-through boundary indicator (db_ste/dp = 1).
      b_hard: [B, L] discrete {0.0, 1.0} boundary mask.
      p_t: [B, L] continuous boundary probabilities in [0, 1].
    """
    B, L, _ = u_t.shape
    logits = jnp.matmul(u_t.astype(jnp.float32), params["sdc.gate.weight"].astype(jnp.float32)) + params["sdc.gate.bias"].astype(jnp.float32)
    p_raw = jax.nn.sigmoid(logits)

    # Enforce b_0 = 1 and atomic control token boundaries (ID >= 256)
    is_start = jnp.zeros((B, L), dtype=bool).at[:, 0].set(True)
    is_ctrl = token_ids >= BYTE_VOCAB_SIZE
    forced = is_start | is_ctrl

    p_t = jnp.where(forced, 1.0, p_raw)
    b_hard = jnp.where(forced, 1.0, (p_t >= config.boundary_threshold).astype(jnp.float32))
    b_ste = b_hard + (p_t - lax.stop_gradient(p_t))
    return b_ste, b_hard, p_t


def segment_and_pool_chunks(
    h: jnp.ndarray,
    h_hat: jnp.ndarray,
    b_hard: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    config: SpectralTokenizerConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Assigns static chunk IDs and pools byte states into [B, M_max, D].

    Uses M_max = L by default for overflow-free static XLA shapes.
    Never silently merges overflowed chunks; returns explicit `overflow` flag.

    Returns:
      chunks: [B, M_max, D] pooled chunk representations.
      chunk_mask: [B, M_max] boolean mask of active chunks.
      chunk_id: [B, L] integer chunk index c_t = cumsum(b_hard) - 1.
      overflow: [B] boolean flag indicating if any chunk_id >= M_max.
    """
    B, L, D = h.shape
    M_max = L if config.max_chunks_cap is None else config.max_chunks_cap

    b_int = b_hard.astype(jnp.int32)
    chunk_id = jnp.cumsum(b_int, axis=-1) - 1  # [B, L]
    num_chunks = jnp.sum(b_int, axis=-1)  # [B]
    overflow = jnp.any(chunk_id >= M_max, axis=-1)  # [B]

    # Route valid tokens [0, M_max - 1]; overflow tokens go to scratch bin M_max (discarded)
    valid = (chunk_id >= 0) & (chunk_id < M_max)
    safe_idx = jnp.where(valid, chunk_id, M_max)
    assign_oh = jax.nn.one_hot(safe_idx, M_max + 1, dtype=jnp.float32)[..., :M_max]  # [B, L, M_max]

    counts = jnp.sum(assign_oh, axis=1)  # [B, M_max]
    safe_counts = jnp.maximum(counts, 1.0)[..., None]  # [B, M_max, 1]

    if config.use_spectral_pooling:
        # Variant B ablation: band-weighted spectral pooling
        spec_sum = jnp.einsum("bld,blm->bmd", h_hat.astype(jnp.float32), assign_oh)
        spec_mean = spec_sum / safe_counts
        low_d = D // 4
        mid_d = D // 2
        gains = params["sdc.pool_band_gains"].astype(jnp.float32)
        g_vec = jnp.concatenate([
            jnp.full((low_d,), gains[0]),
            jnp.full((mid_d,), gains[1]),
            jnp.full((D - low_d - mid_d,), gains[2]),
        ])
        dct_mat = create_dct_matrix_jax(D).astype(jnp.float32)
        chunks = jnp.matmul(spec_mean * g_vec[None, None, :], dct_mat).astype(h.dtype)
    else:
        # Variant A baseline: direct mean pooling of causal local hidden states
        h_sum = jnp.einsum("bld,blm->bmd", h.astype(jnp.float32), assign_oh)
        chunks = (h_sum / safe_counts).astype(h.dtype)

    chunk_mask = jnp.arange(M_max, dtype=jnp.int32)[None, :] < num_chunks[:, None]
    chunks = jnp.where(chunk_mask[..., None], chunks, 0.0)
    return chunks, chunk_mask, chunk_id, overflow


def causal_dechunk_and_emit(
    chunks_core: jnp.ndarray,
    h: jnp.ndarray,
    chunk_id: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    config: SpectralTokenizerConfig,
) -> jnp.ndarray:
    """Strictly causal chunk-to-byte decoder and 272-way byte motor head.

    At byte t predicting x_{t+1}, uses only:
      - u_t = chunks_core[c_t - 1] (last completed chunk strictly before current chunk c_t, or 0 if c_t == 0)
      - r_t = h_t (causal local byte state)
    """
    B, L, D = h.shape
    M_max = chunks_core.shape[1]

    prev_chunk_idx = jnp.clip(chunk_id - 1, 0, M_max - 1)
    u_gathered = jnp.take_along_axis(
        chunks_core,
        prev_chunk_idx[..., None],
        axis=1,
    )
    has_prev = (chunk_id >= 1)[..., None]
    u_t = jnp.where(has_prev, u_gathered, 0.0)

    r_t = h if config.use_residual_bypass else jnp.zeros_like(h)

    dec_in = jnp.concatenate([u_t, r_t], axis=-1)  # [B, L, 2*D]
    dec_sw = swiglu(
        dec_in,
        params["sdc.dec_swiglu.fc_gate.weight"],
        params["sdc.dec_swiglu.fc_val.weight"],
        params["sdc.dec_swiglu.fc_down.weight"],
        use_swiglu=True,
    )
    y_t = rms_norm(r_t + dec_sw, params["sdc.dec_norm.weight"])

    temp = jnp.clip(params["sdc.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(y_t.dtype)
    w_emb = params["sdc.embedding.weight"].astype(y_t.dtype)
    logits = jnp.matmul(y_t / temp, w_emb.T)  # [B, L, 272]
    return logits


def forward_byte_baseline(
    params: Dict[str, jnp.ndarray],
    token_ids: jnp.ndarray,
    config: SpectralTokenizerConfig,
) -> jnp.ndarray:
    """Phase 0 baseline forward (no dynamic chunking): local causal encoder -> 272-way logits."""
    h, _ = causal_local_encoder(params, token_ids, config)
    temp = jnp.clip(params["sdc.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(h.dtype)
    w_emb = params["sdc.embedding.weight"].astype(h.dtype)
    return jnp.matmul(h / temp, w_emb.T)


def forward_sdc_prototype(
    params: Dict[str, jnp.ndarray],
    token_ids: jnp.ndarray,
    config: SpectralTokenizerConfig,
    core_fn: Optional[Any] = None,
) -> Dict[str, jnp.ndarray]:
    """Phase 1 end-to-end SDC forward pass returning logits and segmentation diagnostics."""
    h, _ = causal_local_encoder(params, token_ids, config)
    u_t, h_hat = extract_spectral_transition_features(h, token_ids, params, config)
    b_ste, b_hard, p_t = predict_boundaries(u_t, token_ids, params, config)
    chunks, chunk_mask, chunk_id, overflow = segment_and_pool_chunks(h, h_hat, b_hard, params, config)
    chunks_core = core_fn(chunks, chunk_mask) if core_fn is not None else chunks
    logits = causal_dechunk_and_emit(chunks_core, h, chunk_id, params, config)
    return {
        "logits": logits,
        "b_ste": b_ste,
        "b_hard": b_hard,
        "p_t": p_t,
        "chunks": chunks,
        "chunk_mask": chunk_mask,
        "chunk_id": chunk_id,
        "overflow": overflow,
    }


def boundary_rate_loss(
    p_t: jnp.ndarray,
    target_chunk_len: float,
) -> jnp.ndarray:
    """Explicit target-rate loss: (mean(p_t) - 1 / N_target)^2."""
    rho_target = 1.0 / max(float(target_chunk_len), 1.0)
    return jnp.square(jnp.mean(p_t.astype(jnp.float32)) - rho_target)


def compute_segmentation_metrics(
    b_hard: jnp.ndarray,
    chunk_id: jnp.ndarray,
    overflow: jnp.ndarray,
) -> Dict[str, float]:
    """Computes Phase 1 segmentation & compression telemetry."""
    B, L = b_hard.shape
    lengths: List[int] = []
    for b in range(B):
        c_row = chunk_id[b]
        num_c = int(jnp.sum(b_hard[b]))
        for m in range(num_c):
            lengths.append(int(jnp.sum(c_row == m)))
    lengths_arr = jnp.array(lengths, dtype=jnp.float32) if lengths else jnp.array([0.0])
    total_chunks = max(len(lengths), 1)
    return {
        "boundary_rate": float(jnp.mean(b_hard)),
        "compression_ratio": float((B * L) / total_chunks),
        "mean_chunk_len": float(jnp.mean(lengths_arr)),
        "median_chunk_len": float(jnp.median(lengths_arr)),
        "min_chunk_len": float(jnp.min(lengths_arr)),
        "max_chunk_len": float(jnp.max(lengths_arr)),
        "overflow_rate": float(jnp.mean(overflow.astype(jnp.float32))),
    }
