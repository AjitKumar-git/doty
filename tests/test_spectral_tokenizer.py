"""
Mandatory Unit Tests for Spectral H-Net Tokenizer (SDC v0.1)
============================================================

Implements all 10 required verification tests from the rectified specification:
  1. Future perturbation causality
  2. Chunk leakage
  3. Boundary indexing
  4. Chunk pooling
  5. Empty chunks (zero-safe, no NaNs)
  6. Overflow detection (explicit, no silent merging, static shape)
  7. STE gradient (db_t / dp_t == 1)
  8. Boundary-rate gradient (non-zero gate parameter gradients)
  9. Atomic control tokens (never fragmented, isolated from literal text)
 10. UTF-8 round-trip integrity (ASCII, Hindi, Chinese, Emoji, mixed)
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.jax.spectral_tokenizer import (
    BYTE_VOCAB_SIZE,
    CONTROL_TOKENS,
    ControlToken,
    SpectralTokenizerConfig,
    TOTAL_VOCAB_SIZE,
    boundary_rate_loss,
    causal_dechunk_and_emit,
    causal_local_encoder,
    decode_bytes_with_controls,
    encode_bytes_with_controls,
    extract_spectral_transition_features,
    forward_byte_baseline,
    forward_sdc_prototype,
    init_spectral_tokenizer_params,
    predict_boundaries,
    segment_and_pool_chunks,
)


def _make_test_setup(dim: int = 32, target_chunk_len: float = 4.0):
    cfg = SpectralTokenizerConfig(
        surface_dim=dim,
        local_kernel_size=3,
        trans_embed_dim=16,
        target_chunk_len=target_chunk_len,
    )
    params = init_spectral_tokenizer_params(jax.random.PRNGKey(42), cfg)
    return cfg, params


def test_01_future_perturbation_causality():
    """Modifying bytes after position t must not change logits at 0..t."""
    cfg, params = _make_test_setup(dim=32)
    x = jnp.array([[115, 112, 101, 99, 116, 114, 97, 108]], dtype=jnp.int32)  # "spectral"
    out_orig = forward_sdc_prototype(params, x, cfg)["logits"]
    base_orig = forward_byte_baseline(params, x, cfg)

    L = x.shape[1]
    for t in range(L - 1):
        # Perturb all bytes strictly after t
        x_pert = x.at[:, t + 1 :].set((x[:, t + 1 :] + 37) % BYTE_VOCAB_SIZE)
        out_pert = forward_sdc_prototype(params, x_pert, cfg)["logits"]
        base_pert = forward_byte_baseline(params, x_pert, cfg)

        np.testing.assert_allclose(
            np.asarray(out_orig[:, : t + 1, :]),
            np.asarray(out_pert[:, : t + 1, :]),
            atol=1e-5,
            err_msg=f"SDC causality violation at t={t}",
        )
        np.testing.assert_allclose(
            np.asarray(base_orig[:, : t + 1, :]),
            np.asarray(base_pert[:, : t + 1, :]),
            atol=1e-5,
            err_msg=f"Phase 0 causality violation at t={t}",
        )


def test_02_chunk_leakage():
    """Chunk A=[a,b,c], Chunk B=[d,e,f]: changing e,f must not alter predictions before or at d."""
    cfg, params = _make_test_setup(dim=32)
    x1 = jnp.array([[97, 98, 99, 100, 101, 102]], dtype=jnp.int32)  # a,b,c,d,e,f
    x2 = jnp.array([[97, 98, 99, 100, 120, 121]], dtype=jnp.int32)  # a,b,c,d,x,y

    # Simulate a causal chunk core (prefix cumulative mean over chunks)
    def causal_core(chunks: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        masked = jnp.where(mask[..., None], chunks, 0.0)
        return jnp.cumsum(masked, axis=1)

    out1 = forward_sdc_prototype(params, x1, cfg, core_fn=causal_core)["logits"]
    out2 = forward_sdc_prototype(params, x2, cfg, core_fn=causal_core)["logits"]

    # Predictions at indices 0, 1, 2, 3 (up to 'd') must be identical
    np.testing.assert_allclose(
        np.asarray(out1[:, :4, :]),
        np.asarray(out2[:, :4, :]),
        atol=1e-5,
    )


def test_03_boundary_indexing():
    """b = [1,0,0,1,0,1,0] must produce c = [0,0,0,1,1,2,2]."""
    cfg, params = _make_test_setup(dim=32)
    b_hard = jnp.array([[1, 0, 0, 1, 0, 1, 0]], dtype=jnp.float32)
    h = jnp.ones((1, 7, 32), dtype=jnp.float32)
    _, chunk_mask, chunk_id, overflow = segment_and_pool_chunks(h, h, b_hard, params, cfg)

    np.testing.assert_array_equal(np.asarray(chunk_id[0]), np.array([0, 0, 0, 1, 1, 2, 2]))
    np.testing.assert_array_equal(
        np.asarray(chunk_mask[0]),
        np.array([True, True, True, False, False, False, False]),
    )
    assert not bool(overflow[0])


def test_04_chunk_pooling():
    """Manually calculated chunk means must match JAX segment_and_pool_chunks output."""
    cfg, params = _make_test_setup(dim=16)
    b_hard = jnp.array([[1, 0, 0, 1, 0, 1]], dtype=jnp.float32)
    h = jnp.arange(1 * 6 * 16, dtype=jnp.float32).reshape(1, 6, 16)
    chunks, _, _, _ = segment_and_pool_chunks(h, h, b_hard, params, cfg)

    expected_c0 = jnp.mean(h[0, 0:3, :], axis=0)
    expected_c1 = jnp.mean(h[0, 3:5, :], axis=0)
    expected_c2 = h[0, 5, :]

    np.testing.assert_allclose(np.asarray(chunks[0, 0]), np.asarray(expected_c0), atol=1e-5)
    np.testing.assert_allclose(np.asarray(chunks[0, 1]), np.asarray(expected_c1), atol=1e-5)
    np.testing.assert_allclose(np.asarray(chunks[0, 2]), np.asarray(expected_c2), atol=1e-5)
    np.testing.assert_allclose(np.asarray(chunks[0, 3:]), 0.0, atol=1e-6)


def test_05_empty_chunks_no_nans():
    """Unused chunk slots must produce zero vectors without division-by-zero or NaNs."""
    cfg, params = _make_test_setup(dim=32)
    b_hard = jnp.array([[1, 0, 0, 0, 0, 0]], dtype=jnp.float32)  # Only 1 chunk of length 6
    h = jax.random.normal(jax.random.PRNGKey(0), (1, 6, 32))
    chunks, chunk_mask, _, _ = segment_and_pool_chunks(h, h, b_hard, params, cfg)

    assert not bool(jnp.any(jnp.isnan(chunks)))
    assert not bool(jnp.any(jnp.isinf(chunks)))
    np.testing.assert_array_equal(np.asarray(chunk_mask[0]), np.array([True, False, False, False, False, False]))
    np.testing.assert_allclose(np.asarray(chunks[0, 1:]), 0.0, atol=1e-6)


def test_06_overflow_detection():
    """Forcing all boundaries=1 with capped M_max < L must flag overflow without silent merging."""
    cfg = SpectralTokenizerConfig(surface_dim=32, max_chunks_cap=4)
    params = init_spectral_tokenizer_params(jax.random.PRNGKey(1), cfg)
    L = 8
    b_hard = jnp.ones((1, L), dtype=jnp.float32)
    h = jnp.ones((1, L, 32), dtype=jnp.float32)
    chunks, chunk_mask, chunk_id, overflow = segment_and_pool_chunks(h, h, b_hard, params, cfg)

    assert chunks.shape == (1, 4, 32)
    assert chunk_mask.shape == (1, 4)
    assert bool(overflow[0]) is True
    # Last valid chunk (m=3) must only hold 1 token (not silently merged with tokens 4..7)
    np.testing.assert_allclose(np.asarray(chunks[0, 3]), np.ones((32,)), atol=1e-5)


def test_07_ste_gradient():
    """Verify db_ste / dp_t == 1 for the Straight-Through Estimator surrogate."""
    cfg, params = _make_test_setup(dim=32)
    token_ids = jnp.array([[97, 98, 99, 100]], dtype=jnp.int32)
    h, _ = causal_local_encoder(params, token_ids, cfg)
    u_t, _ = extract_spectral_transition_features(h, token_ids, params, cfg)

    def sum_b_ste(gate_w):
        p = {**params, "sdc.gate.weight": gate_w}
        b_ste, _, _ = predict_boundaries(u_t, token_ids, p, cfg)
        return jnp.sum(b_ste)

    def sum_p_t(gate_w):
        p = {**params, "sdc.gate.weight": gate_w}
        _, _, p_t = predict_boundaries(u_t, token_ids, p, cfg)
        return jnp.sum(p_t)

    grad_ste = jax.grad(sum_b_ste)(params["sdc.gate.weight"])
    grad_p = jax.grad(sum_p_t)(params["sdc.gate.weight"])

    np.testing.assert_allclose(np.asarray(grad_ste), np.asarray(grad_p), atol=1e-6)


def test_08_boundary_rate_gradient():
    """Verify dL_rate / d(gate_params) != 0 so the boundary gate actually learns."""
    cfg, params = _make_test_setup(dim=32, target_chunk_len=4.0)
    token_ids = jnp.array([[104, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100]], dtype=jnp.int32)

    def loss_fn(p):
        out = forward_sdc_prototype(p, token_ids, cfg)
        return boundary_rate_loss(out["p_t"], cfg.target_chunk_len)

    grads = jax.grad(loss_fn)(params)
    assert float(jnp.linalg.norm(grads["sdc.gate.weight"])) > 0.0
    assert float(jnp.abs(grads["sdc.gate.bias"])) > 0.0


def test_09_atomic_control_tokens():
    """Protocol control tokens must be atomic, force boundaries, and never match literal text."""
    # Literal text resembling a control token must stay raw UTF-8 bytes (< 256)
    literal_ids = encode_bytes_with_controls("<|tool_call|>")
    assert all(0 <= tid < BYTE_VOCAB_SIZE for tid in literal_ids)
    assert len(literal_ids) == len("<|tool_call|>".encode("utf-8"))

    # Explicit protocol ControlToken markers map to 256..271 and force b_hard = 1
    proto_ids = encode_bytes_with_controls([
        ControlToken("<|im_start|>"),
        "user\n",
        ControlToken("<think>"),
        "a+b",
        ControlToken("</think>"),
        ControlToken("<tool_call>"),
        ControlToken("<tool_response>"),
    ])
    assert CONTROL_TOKENS["<|im_start|>"] in proto_ids
    assert CONTROL_TOKENS["<think>"] in proto_ids
    assert CONTROL_TOKENS["</think>"] in proto_ids
    assert CONTROL_TOKENS["<tool_call>"] in proto_ids
    assert CONTROL_TOKENS["<tool_response>"] in proto_ids

    cfg, params = _make_test_setup(dim=32)
    ids_arr = jnp.array([proto_ids], dtype=jnp.int32)
    out = forward_sdc_prototype(params, ids_arr, cfg)
    b_hard = np.asarray(out["b_hard"][0])
    for idx, tid in enumerate(proto_ids):
        if tid >= BYTE_VOCAB_SIZE:
            assert b_hard[idx] == 1.0, f"Control token at {idx} (id={tid}) did not force boundary"


def test_10_utf8_round_trip():
    """Lossless UTF-8 round-trip for ASCII, Hindi, Chinese, Emoji, and mixed text."""
    samples = [
        "Hello, CerebroSpheroid! def f(x): return x**2 + 1",
        "नमस्ते दुनिया, यह एक परीक्षण है।",
        "你好世界，这是一个光谱分词测试。",
        "🚀🧠🔬✨ 12345 != 67890",
        "Mixed: Hello नमस्ते 你好 🚀 <think>literal</think>",
    ]
    for s in samples:
        encoded = encode_bytes_with_controls(s)
        assert all(0 <= tid < TOTAL_VOCAB_SIZE for tid in encoded)
        decoded = decode_bytes_with_controls(encoded)
        assert decoded == s
