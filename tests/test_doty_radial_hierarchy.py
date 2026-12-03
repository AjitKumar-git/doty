"""Tests for bidirectional radial hierarchy with outer sensory entry (S_{K-1} -> S_0)."""

import os
import sys
import numpy as np
import pytest
import torch
import jax
import jax.numpy as jnp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.doty_config import DotyConfig, DOTY_PRESETS
from src.jax.doty_model import (
    _init_sensory_shell_state_jax,
    deliberate_step,
    deliberate_cycles_jax,
    emit_step,
    init_params_doty,
    training_rollout,
)
from src.pytorch.doty_model import CerebroSpheroidV5


def _small_radial_cfg(**overrides) -> DotyConfig:
    kw = dict(
        vocab_size=128,
        surface_dim=32,
        radial_dim=16,
        num_shells=8,
        num_shortcut_tracts=12,
        num_heads=4,
        top_k_tracts=6,
        max_phase_steps=64,
        sensory_position_steps=64,
        max_seq_len=64,
        thinking_cycles=4,
        use_outward_only_topology=False,
        use_laminar_transport=True,
        use_bidirectional_tracts=True,
        use_centralized_readout=True,
        use_shell_tap=False,
        use_adaptive_thinking=False,
        use_contractive_deliberation=False,
        use_deliberation_probe=True,
        sensory_entry_shell="outer",
    )
    kw.update(overrides)
    return DotyConfig(**kw)


def test_doty_radial_micro_preset_and_baseline_preserved():
    """Verify doty_radial_micro semantics and that doty_micro baseline is unchanged."""
    rm = DOTY_PRESETS["doty_radial_micro"]
    assert rm["use_outward_only_topology"] is False
    assert rm["use_laminar_transport"] is True
    assert rm["use_bidirectional_tracts"] is True
    assert rm["use_centralized_readout"] is True
    assert rm["use_shell_tap"] is False
    assert rm["sensory_entry_shell"] == "outer"

    dm = DOTY_PRESETS["doty_micro"]
    assert dm["use_outward_only_topology"] is True
    assert dm["prohibit_adjacent_outward"] is True
    assert dm["outward_skip_min_delta"] == 2
    assert dm.get("sensory_entry_shell", "core") == "core"


def test_sensory_placement_outer_vs_core():
    """Input enters exclusively at S_{K-1} in 'outer' mode, and preserves radial profile in 'core' mode."""
    cfg_outer = _small_radial_cfg(sensory_entry_shell="outer")
    cfg_core = _small_radial_cfg(sensory_entry_shell="core")

    rng = np.random.default_rng(11)
    centroid_np = rng.normal(size=(2, cfg_outer.surface_dim)).astype(np.float32)

    # JAX initialization
    s_out_j = np.asarray(_init_sensory_shell_state_jax(jnp.asarray(centroid_np), cfg_outer.num_shells, cfg_outer, jnp.float32))
    assert np.allclose(s_out_j[:, :-1, :], 0.0)
    assert np.allclose(s_out_j[:, -1, :], centroid_np)

    s_core_j = np.asarray(_init_sensory_shell_state_jax(jnp.asarray(centroid_np), cfg_core.num_shells, cfg_core, jnp.float32))
    assert np.all(np.abs(s_core_j[:, 0, :]) > 0.0)

    # PyTorch initialization + deliberation probe isolation
    pt_outer = CerebroSpheroidV5(cfg_outer).eval()
    pt_core = CerebroSpheroidV5(cfg_core).eval()
    centroid_t = torch.from_numpy(centroid_np)

    s_out_pt = pt_outer._init_sensory_shell_state(centroid_t).detach().numpy()
    assert np.allclose(s_out_pt[:, :-1, :], 0.0)
    assert np.allclose(s_out_pt[:, -1, :], centroid_np)
    assert np.allclose(s_out_pt, s_out_j, atol=1e-6)

    s_core_pt = pt_core._init_sensory_shell_state(centroid_t).detach().numpy()
    assert np.allclose(s_core_pt, s_core_j, atol=1e-6)

    # Probe must only modify S_{K-1} in outer mode
    dummy_kv = (
        torch.randn(2, cfg_outer.num_heads, 4, cfg_outer.surface_dim // cfg_outer.num_heads),
        torch.randn(2, cfg_outer.num_heads, 4, cfg_outer.surface_dim // cfg_outer.num_heads),
    )
    s_before = torch.from_numpy(s_out_pt.copy())
    s_probed = pt_outer._apply_deliberation_probe(s_before, dummy_kv, cycle=0)
    assert torch.allclose(s_probed[:, :-1, :], s_before[:, :-1, :])
    assert not torch.allclose(s_probed[:, -1, :], s_before[:, -1, :])


def test_directional_jacobian_and_bidirectional_transport():
    """Verify inward transport (S_{K-1} -> S_0) and outward feedback (S_0 -> S_{K-1}) via Jacobian."""
    cfg = _small_radial_cfg(thinking_cycles=4)
    params, buffers = init_params_doty(jax.random.PRNGKey(3), cfg)
    # Activate laminar gates slightly above 0 so sigmoid(gate) != 0.5 is non-trivial too
    params["core.laminar_in_gate"] = jnp.full((cfg.num_shells - 1,), 0.5, dtype=jnp.float32)
    params["core.laminar_out_gate"] = jnp.full((cfg.num_shells - 1,), 0.5, dtype=jnp.float32)

    state0 = jnp.asarray(np.random.default_rng(5).normal(size=(1, cfg.num_shells, cfg.surface_dim)).astype(np.float32))

    # Multi-cycle state transition Jacobian d(S_final) / d(S_init)
    def run_cycles(s):
        out, _ = deliberate_cycles_jax(params, s, buffers, config=cfg, is_training=False)
        return out[0]  # [K, D]

    jac = np.asarray(jax.jacobian(run_cycles)(state0))  # [K, D, 1, K, D]
    jac_mat = np.linalg.norm(jac[:, :, 0, :, :], axis=(1, 3))  # [K, K] Frobenius norm of J_{ij}

    # Inward: S_{K-1} -> S_0 must be nonzero
    assert jac_mat[0, -1] > 1e-5, f"Expected nonzero inward Jacobian J[0, K-1], got {jac_mat[0, -1]}"
    # Outward: S_0 -> S_{K-1} must be nonzero
    assert jac_mat[-1, 0] > 1e-5, f"Expected nonzero outward Jacobian J[K-1, 0], got {jac_mat[-1, 0]}"
    # Adjacent inward and outward steps must be nonzero
    for k in range(cfg.num_shells - 1):
        assert jac_mat[k, k + 1] > 1e-5, f"Missing inward Jacobian J[{k}, {k+1}]"
        assert jac_mat[k + 1, k] > 1e-5, f"Missing outward Jacobian J[{k+1}, {k}]"


def test_readout_isolation_core_only():
    """With use_centralized_readout=True and use_shell_tap=False, motor output depends only on S_0."""
    cfg = _small_radial_cfg(use_centralized_readout=True, use_shell_tap=False)
    params, buffers = init_params_doty(jax.random.PRNGKey(9), cfg)
    rng = np.random.default_rng(13)

    s1 = jnp.asarray(rng.normal(size=(2, cfg.num_shells, cfg.surface_dim)).astype(np.float32))
    s2 = s1.at[:, 1:, :].set(jnp.asarray(rng.normal(size=(2, cfg.num_shells - 1, cfg.surface_dim)).astype(np.float32)))
    h_dim = cfg.surface_dim // cfg.num_heads
    sensory_kv = (
        jnp.asarray(rng.normal(size=(2, cfg.num_heads, 4, h_dim)).astype(np.float32)),
        jnp.asarray(rng.normal(size=(2, cfg.num_heads, 4, h_dim)).astype(np.float32)),
    )
    plan = jnp.zeros((2, cfg.surface_dim), dtype=jnp.float32)

    l1, _, _, _ = emit_step(params, s1, sensory_kv, plan, None, 0, buffers, config=cfg)
    l2, _, _, _ = emit_step(params, s2, sensory_kv, plan, None, 0, buffers, config=cfg)
    assert np.allclose(np.asarray(l1), np.asarray(l2), atol=1e-6)


def test_jax_pytorch_deliberate_step_parity_and_gradients():
    """Verify JAX and PyTorch deliberate_step agree on forward outputs and gradients in radial mode."""
    cfg = _small_radial_cfg(thinking_cycles=1, use_sparse_mot=False)
    params, buffers = init_params_doty(jax.random.PRNGKey(21), cfg)
    pt_model = CerebroSpheroidV5(cfg).eval()
    core = pt_model.volumetric_core

    with torch.no_grad():
        for k in range(cfg.num_shells):
            core.intra_norms[k].weight.copy_(torch.from_numpy(np.array(params["core.intra_norms.weight"][k])))
            core.intra_shell_swiglu[k].fc_gate.weight.copy_(torch.from_numpy(np.array(params["core.intra_swiglu.w_gate"][k].T)))
            core.intra_shell_swiglu[k].fc_val.weight.copy_(torch.from_numpy(np.array(params["core.intra_swiglu.w_val"][k].T)))
            core.intra_shell_swiglu[k].fc_down.weight.copy_(torch.from_numpy(np.array(params["core.intra_swiglu.w_down"][k].T)))
        core.shell_gains.copy_(torch.from_numpy(np.array(params["core.shell_gains"])))
        core.radial_norm.weight.copy_(torch.from_numpy(np.array(params["core.radial_norm.weight"])))
        core.radial_in_proj.weight.copy_(torch.from_numpy(np.array(params["core.radial_in_proj.weight"])))
        core.radial_out_proj.weight.copy_(torch.from_numpy(np.array(params["core.radial_out_proj.weight"])))
        core.radial_up.weight.copy_(torch.from_numpy(np.array(params["core.radial_up.weight"])))
        core.radial_up_out.weight.copy_(torch.from_numpy(np.array(params["core.radial_up_out.weight"])))
        core.w_radial_in.copy_(torch.from_numpy(np.array(params["core.w_radial_in"])))
        core.w_radial_out.copy_(torch.from_numpy(np.array(params["core.w_radial_out"])))
        core.laminar_in_gate.copy_(torch.from_numpy(np.array(params["core.laminar_in_gate"])))
        core.laminar_out_gate.copy_(torch.from_numpy(np.array(params["core.laminar_out_gate"])))
        core.radial_mix_scale.copy_(torch.from_numpy(np.array(params["core.radial_mix_scale"])))
        core.shortcut_mix_scale.copy_(torch.from_numpy(np.array(params["core.shortcut_mix_scale"])))
        core.src_indices.copy_(torch.from_numpy(np.array(buffers[0])))
        core.dst_indices.copy_(torch.from_numpy(np.array(buffers[1])))
        core.shortcut_weight.copy_(torch.from_numpy(np.array(params["core.shortcut_weight"])))
        core.shortcut_gate.copy_(torch.from_numpy(np.array(params["core.shortcut_gate"])))

    x_np = np.random.default_rng(7).normal(size=(2, cfg.num_shells, cfg.surface_dim)).astype(np.float32)
    y_j = np.asarray(deliberate_step(params, jnp.asarray(x_np), buffers, config=cfg))

    x_t = torch.from_numpy(x_np.copy()).requires_grad_(True)
    y_pt = core.deliberate_step(x_t)
    assert np.max(np.abs(y_j - y_pt.detach().numpy())) < 1e-4

    # Gradient parity
    grad_j = np.asarray(jax.grad(lambda s: jnp.sum(deliberate_step(params, s, buffers, config=cfg) ** 2))(jnp.asarray(x_np)))
    (y_pt ** 2).sum().backward()
    grad_pt = x_t.grad.numpy()
    assert np.max(np.abs(grad_j - grad_pt)) < 1e-4


def test_multicycle_ablation_and_core_sensitivity():
    """Compare 1, 2, 4, and 8 thinking cycles: state evolution, gradients, and core sensitivity."""
    rng = np.random.default_rng(99)
    prompts = jnp.asarray(rng.integers(1, 128, size=(2, 6), dtype=np.int32))
    targets = jnp.asarray(rng.integers(1, 128, size=(2, 8), dtype=np.int32))

    base_cfg = _small_radial_cfg(thinking_cycles=1)
    params, buffers = init_params_doty(jax.random.PRNGKey(42), base_cfg)

    losses = {}
    core_norms = {}
    for cyc in (1, 2, 4, 8):
        cfg_c = _small_radial_cfg(thinking_cycles=cyc)
        def loss_fn(p):
            return training_rollout(
                p, prompts, targets.shape[1], buffers, config=cfg_c, pad_id=0, targets=targets, pure_teacher_forcing=True
            )
        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        losses[cyc] = float(loss_val)
        assert np.isfinite(losses[cyc])
        shell_grad_norms = np.linalg.norm(np.asarray(grads["core.intra_swiglu.w_gate"]), axis=(1, 2))
        core_norms[cyc] = shell_grad_norms
        assert shell_grad_norms[-1] > 0.0, f"Zero outer shell gradient at cycles={cyc}"
        if cyc >= 4:
            assert np.all(shell_grad_norms > 0.0), f"Zero shell gradient at cycles={cyc}: {shell_grad_norms}"

    # Verify later cycles produce distinct states/losses from cycle 1
    assert not np.isclose(losses[1], losses[4], atol=1e-6)
    assert not np.isclose(losses[4], losses[8], atol=1e-6)


def test_sync_inward_cascade_jax_pytorch_parity():
    """Verify use_sync_inward_cascade forward and gradient parity between JAX and PyTorch."""
    cfg = _small_radial_cfg(use_sync_inward_cascade=True, thinking_cycles=1)
    params, buffers = init_params_doty(jax.random.PRNGKey(77), cfg)
    pt_model = CerebroSpheroidV5(cfg).eval()
    core = pt_model.volumetric_core

    with torch.no_grad():
        for k in range(cfg.num_shells):
            core.intra_norms[k].weight.copy_(torch.from_numpy(np.array(params["core.intra_norms.weight"][k])))
            core.intra_shell_swiglu[k].fc_gate.weight.copy_(torch.from_numpy(np.array(params["core.intra_swiglu.w_gate"][k].T)))
            core.intra_shell_swiglu[k].fc_val.weight.copy_(torch.from_numpy(np.array(params["core.intra_swiglu.w_val"][k].T)))
            core.intra_shell_swiglu[k].fc_down.weight.copy_(torch.from_numpy(np.array(params["core.intra_swiglu.w_down"][k].T)))
        core.shell_gains.copy_(torch.from_numpy(np.array(params["core.shell_gains"])))
        core.sync_inward_norm.weight.copy_(torch.from_numpy(np.array(params["core.sync_inward_norm.weight"])))
        core.sync_inward_alpha.copy_(torch.from_numpy(np.array(params["core.sync_inward_alpha"])))
        core.sync_inward_beta.copy_(torch.from_numpy(np.array(params["core.sync_inward_beta"])))
        for k in range(cfg.num_shells - 1):
            core.sync_inward_phi[k].fc_gate.weight.copy_(torch.from_numpy(np.array(params["core.sync_inward_phi.w_gate"][k].T)))
            core.sync_inward_phi[k].fc_val.weight.copy_(torch.from_numpy(np.array(params["core.sync_inward_phi.w_val"][k].T)))
            core.sync_inward_phi[k].fc_down.weight.copy_(torch.from_numpy(np.array(params["core.sync_inward_phi.w_down"][k].T)))

    x_np = np.random.default_rng(19).normal(size=(2, cfg.num_shells, cfg.surface_dim)).astype(np.float32)
    y_j = np.asarray(deliberate_step(params, jnp.asarray(x_np), buffers, config=cfg))

    x_t = torch.from_numpy(x_np.copy()).requires_grad_(True)
    y_pt = core.deliberate_step(x_t)
    assert np.max(np.abs(y_j - y_pt.detach().numpy())) < 1e-4

    grad_j = np.asarray(jax.grad(lambda s: jnp.sum(deliberate_step(params, s, buffers, config=cfg) ** 2))(jnp.asarray(x_np)))
    (y_pt ** 2).sum().backward()
    assert np.max(np.abs(grad_j - x_t.grad.numpy())) < 1e-4

