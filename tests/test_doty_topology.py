import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from src.jax.doty_model import (
    DotyConfig as JAXDotyConfig,
    DOTY_PRESETS,
    deliberate_step,
    generate_small_world_indices,
    init_params_doty,
)
from src.pytorch.doty_model import (
    DotyConfig as PTDotyConfig,
    DotyModel,
    VolumetricSpheroidCoreV5,
)


def test_doty_v01_presets_and_configs():
    expected = [
        ("doty_micro", 8, 384, 192, 20, 6, "doty_micro.json"),
        ("doty_small", 16, 768, 384, 40, 12, "doty_small.json"),
        ("doty_medium", 32, 1536, 768, 80, 16, "doty_medium.json"),
        ("doty_full", 48, 2560, 1536, 120, 20, "doty_full.json"),
    ]
    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    for name, k, d, dr, t, h, fname in expected:
        assert name in DOTY_PRESETS
        p = DOTY_PRESETS[name]
        assert p["num_shells"] == k
        assert p["surface_dim"] == d
        assert p["radial_dim"] == dr
        assert p["num_shortcut_tracts"] == t
        assert p["num_heads"] == h
        assert p["use_outward_only_topology"] is True
        assert p["prohibit_adjacent_outward"] is True

        cfg_path = cfg_dir / fname
        assert cfg_path.exists(), f"Missing {cfg_path}"
        data = json.loads(cfg_path.read_text())
        assert data["preset"] == name
        assert data["version"] == "0.1.0"
        assert data["num_shells"] == k
        assert data["surface_dim"] == d

    cfg_micro = JAXDotyConfig(**DOTY_PRESETS["doty_micro"])
    shapes_m, _ = jax.eval_shape(init_params_doty, jax.random.PRNGKey(0), cfg_micro)
    micro_params = sum(x.size for x in jax.tree_util.tree_leaves(shapes_m))
    assert 25e6 <= micro_params <= 50e6, f"Expected 25-50M params for doty_micro, got {micro_params:,}"

    cfg_full = JAXDotyConfig(**DOTY_PRESETS["doty_full"])
    shapes, _ = jax.eval_shape(init_params_doty, jax.random.PRNGKey(0), cfg_full)
    total_params = sum(x.size for x in jax.tree_util.tree_leaves(shapes))
    assert 3.5e9 <= total_params <= 3.6e9, f"Expected ~3.54B params for doty_full, got {total_params:,}"


def test_doty_micro_forward_jax_and_pytorch():
    cfg_pt = PTDotyConfig(**{**DOTY_PRESETS["doty_micro"], "vocab_size": 1024})
    model = DotyModel(cfg_pt)
    assert model.config.num_shells == 8
    tokens = torch.randint(0, 1024, (2, 12))
    out = model(tokens, targets=tokens)
    loss = out[0] if isinstance(out, tuple) else out["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)

    cfg_jax = JAXDotyConfig(**{**DOTY_PRESETS["doty_micro"], "vocab_size": 1024})
    params, buffers = init_params_doty(jax.random.PRNGKey(0), cfg_jax)
    assert params["core.shell_gains"].shape == (8,)
    state = jnp.ones((2, 8, cfg_jax.surface_dim), dtype=jnp.float32) * 0.1
    next_state = deliberate_step(params, state, buffers, config=cfg_jax)
    assert next_state.shape == (2, 8, cfg_jax.surface_dim)


def test_doty_outward_only_tract_wiring_parity():
    for K, T in [(8, 20), (16, 40)]:
        j_src, j_dst = generate_small_world_indices(K, T, outward_only=True, min_skip=2)
        p_src, p_dst = VolumetricSpheroidCoreV5._generate_small_world_tracts(
            K, T, outward_only=True, min_skip=2
        )
        assert np.array_equal(np.asarray(j_src), p_src.numpy())
        assert np.array_equal(np.asarray(j_dst), p_dst.numpy())
        edges = list(zip(p_src.tolist(), p_dst.tolist()))
        assert len(edges) == len(set(edges)), f"Duplicate edges found for K={K}, T={T}"
        diffs = p_dst.numpy() - p_src.numpy()
        assert np.all(diffs >= 2), f"Found forbidden edge with delta < 2: {edges}"


def test_doty_default_outward_only_and_readout_jacobian():
    # Default DotyConfig enables outward-only skip topology and full-mantle readout
    default_cfg = PTDotyConfig()
    assert default_cfg.use_outward_only_topology is True
    assert default_cfg.prohibit_adjacent_outward is True
    assert default_cfg.use_centralized_readout is False

    # 1. When outward-only is disabled, prohibit_adjacent_outward=True is ignored
    cfg_a = PTDotyConfig(**{**DOTY_PRESETS["doty_test"], "use_outward_only_topology": False, "prohibit_adjacent_outward": True})
    cfg_b = PTDotyConfig(**{**DOTY_PRESETS["doty_test"], "use_outward_only_topology": False, "prohibit_adjacent_outward": False})
    torch.manual_seed(7)
    m_a = DotyModel(cfg_a).eval()
    torch.manual_seed(7)
    m_b = DotyModel(cfg_b).eval()
    toks = torch.randint(0, 512, (2, 8))
    with torch.no_grad():
        assert torch.allclose(m_a(toks, targets=toks)[0], m_b(toks, targets=toks)[0], atol=0.0)

    # 2. Full-mantle readout gives non-zero d_logits / d_S_k for all K shells
    cfg_m2 = PTDotyConfig(**DOTY_PRESETS["doty_test"])
    m2 = DotyModel(cfg_m2).eval()
    B, K, D = 2, cfg_m2.num_shells, cfg_m2.surface_dim
    H, Dh = cfg_m2.num_heads, D // cfg_m2.num_heads
    sensory_kv = (torch.randn(B, H, 4, Dh), torch.randn(B, H, 4, Dh))
    plan = m2.motor_decoder.init_plan(B, torch.device("cpu"))
    s0 = torch.randn(B, K, D, requires_grad=True)
    s_delib = s0
    for _ in range(4):
        s_delib = m2.volumetric_core.deliberate_step(s_delib)
    logits, _, _, _ = m2.motor_decoder(s_delib, sensory_kv, m2.sensory_dnn.embedding.weight, plan=plan, step_idx=0)
    grad_s0 = torch.autograd.grad((logits * torch.randn_like(logits)).sum(), s0)[0]
    for k in range(K):
        assert grad_s0[:, k, :].norm().item() > 0.0, f"Shell {k} has zero logit gradient!"


def test_doty_outward_only_blocks_inward_and_adjacent_outward():
    cfg_strict = PTDotyConfig(**DOTY_PRESETS["doty_test"])
    core = VolumetricSpheroidCoreV5(
        num_shells=cfg_strict.num_shells,
        surface_dim=cfg_strict.surface_dim,
        radial_dim=cfg_strict.radial_dim,
        num_shortcut_tracts=cfg_strict.num_shortcut_tracts,
        use_sparse_mot=cfg_strict.use_sparse_mot,
        top_k_tracts=cfg_strict.top_k_tracts,
        use_outward_only_topology=True,
        prohibit_adjacent_outward=True,
        outward_skip_min_delta=2,
    )
    x = torch.randn(2, cfg_strict.num_shells, cfg_strict.surface_dim)
    y1 = core.deliberate_step(x)
    with torch.no_grad():
        core.w_radial_in.zero_()
        core.w_radial_out.zero_()
    y2 = core.deliberate_step(x)
    assert torch.allclose(y1, y2, atol=1e-6)

    loss = y1.pow(2).mean()
    loss.backward()
    assert core.shortcut_gate.grad is not None
    assert core.shortcut_gate.grad.abs().sum().item() > 0.0

    cfg_jax = JAXDotyConfig(**DOTY_PRESETS["doty_test"])
    params, buffers = init_params_doty(jax.random.PRNGKey(42), cfg_jax)
    jx = jnp.ones((2, cfg_jax.num_shells, cfg_jax.surface_dim), dtype=jnp.float32) * 0.25
    jy1 = deliberate_step(params, jx, buffers, config=cfg_jax)
    params_zero = dict(params)
    params_zero["core.w_radial_in"] = jnp.zeros_like(params["core.w_radial_in"])
    params_zero["core.w_radial_out"] = jnp.zeros_like(params["core.w_radial_out"])
    jy2 = deliberate_step(params_zero, jx, buffers, config=cfg_jax)
    assert jnp.allclose(jy1, jy2, atol=1e-6)
