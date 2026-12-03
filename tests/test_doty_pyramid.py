import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from src.jax.doty_model import (
    DotyConfig as JAXDotyConfig,
    DOTY_PRESETS,
    compute_band_specs,
    deliberate_pyramid_step_jax,
    generate_small_world_indices,
    init_pyramid_params_doty,
)
from src.pytorch.doty_model import (
    DotyConfig as PTDotyConfig,
    PyramidSpheroidCore,
)


def test_doty_pyramid_config_and_param_count():
    assert "doty_pyramid" in DOTY_PRESETS
    cfg = JAXDotyConfig(**DOTY_PRESETS["doty_pyramid"])
    bands = compute_band_specs(cfg.get_shell_dims())
    assert bands == ((0, 8, 384), (8, 16, 768), (16, 32, 1536), (32, 48, 2560))

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "doty_pyramid.json"
    assert cfg_path.exists()
    data = json.loads(cfg_path.read_text())
    assert data["preset"] == "doty_pyramid"
    assert data["num_shells"] == 48

    shapes, _ = jax.eval_shape(init_pyramid_params_doty, jax.random.PRNGKey(0), cfg)
    core_params = sum(x.size for x in jax.tree_util.tree_leaves(shapes))
    # Much leaner than uniform 2560d (3.54B), while keeping 2560d outer mantle
    assert 0.5e9 <= core_params <= 2.0e9, f"Unexpected pyramid core params: {core_params:,}"
    src_idx, dst_idx = generate_small_world_indices(cfg.num_shells, cfg.num_shortcut_tracts, outward_only=True, min_skip=2)
    edges = list(zip(np.asarray(src_idx).tolist(), np.asarray(dst_idx).tolist()))
    assert len(edges) == len(set(edges))
    assert np.all(np.asarray(dst_idx) - np.asarray(src_idx) >= 2)
    # Multi-scale distance classes {2, 4, 8, 16, 24, 32} all populated
    deltas = {d - s for s, d in edges}
    assert {2, 4, 8, 16, 24, 32}.issubset(deltas)
    # Every shell in Bands 0-2 reaches Band 3 (S32-S47) in <= 4 hops
    from collections import deque
    adj = {i: [] for i in range(48)}
    for s, d in edges:
        adj[s].append(d)
    for s in range(32):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        b3_hops = [dist[t] for t in range(32, 48) if t in dist]
        assert b3_hops and min(b3_hops) <= 4, f"Shell {s} cannot reach Band 3 in <=4 hops"


def test_doty_pyramid_jax_pytorch_parity_and_gradients():
    # Compact 4-band pyramid for fast CPU parity & gradient check:
    # Band 0: 2x32, Band 1: 2x64, Band 2: 2x96, Band 3: 2x128
    shell_dims = (32, 32, 64, 64, 96, 96, 128, 128)
    kw = dict(
        surface_dim=32,
        radial_dim=24,
        num_shells=8,
        num_shortcut_tracts=16,
        num_heads=4,
        shell_dims=shell_dims,
        use_outward_only_topology=True,
        prohibit_adjacent_outward=True,
        outward_skip_min_delta=2,
    )
    cfg_j = JAXDotyConfig(**kw)
    cfg_p = PTDotyConfig(**kw)

    params, buffers = init_pyramid_params_doty(jax.random.PRNGKey(0), cfg_j)
    core = PyramidSpheroidCore(cfg_p).eval()

    # Copy JAX weights into PyTorch PyramidSpheroidCore
    with torch.no_grad():
        for b_idx in range(len(core.bands)):
            core.band_intra_norms[b_idx].copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.intra_norms"])))
            core.band_w_gate[b_idx].copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.w_gate"])))
            core.band_w_val[b_idx].copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.w_val"])))
            core.band_w_down[b_idx].copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.w_down"])))
            core.band_shell_gains[b_idx].copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.shell_gains"])))
            core.band_rad_norms[b_idx].weight.copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.rad_norm"])))
            core.band_rad_proj[b_idx].weight.copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.rad_proj"])))
            core.band_rad_up[b_idx].weight.copy_(torch.from_numpy(np.array(params[f"pyramid.band_{b_idx}.rad_up"])))
        core.shortcut_weight.copy_(torch.from_numpy(np.array(params["pyramid.shortcut_weight"])))
        core.shortcut_gate.copy_(torch.from_numpy(np.array(params["pyramid.shortcut_gate"])))
        core.shortcut_mix_scale.copy_(torch.from_numpy(np.array(params["pyramid.shortcut_mix_scale"])))

    rng = np.random.default_rng(7)
    x_np = tuple(rng.normal(size=(2, s1 - s0, d_b)).astype(np.float32) for s0, s1, d_b in core.bands)
    y_j = deliberate_pyramid_step_jax(params, tuple(jnp.asarray(x) for x in x_np), buffers, cfg_j)

    x_t = tuple(torch.from_numpy(x.copy()).requires_grad_(True) for x in x_np)
    y_p = core.deliberate_step(x_t)

    for b_idx in range(len(core.bands)):
        diff = np.max(np.abs(np.asarray(y_j[b_idx]) - y_p[b_idx].detach().numpy()))
        assert diff < 1e-4, f"Band {b_idx} JAX/PyTorch mismatch: {diff}"

    # Verify non-zero gradients across all 4 bands and shortcut_gate
    loss = sum(y.pow(2).mean() for y in y_p)
    loss.backward()
    for b_idx in range(len(core.bands)):
        assert x_t[b_idx].grad.norm().item() > 0.0, f"Band {b_idx} has zero gradient"
    assert core.shortcut_gate.grad.norm().item() > 0.0
