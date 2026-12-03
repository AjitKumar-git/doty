import torch

from src.adaptive_shell_growth import (
    AdaptiveShellEmploymentMonitor,
    grow_doty_model_by_one_shell,
)
from src.pytorch.doty_model import DotyConfig, DotyModel


def test_adaptive_growth_preserves_weights_and_optimizer_state():
    torch.manual_seed(0)
    cfg = DotyConfig(
        vocab_size=512,
        surface_dim=64,
        radial_dim=32,
        num_shells=2,
        num_shortcut_tracts=0,
        num_heads=4,
        top_k_tracts=0,
        thinking_cycles=2,
        use_sparse_mot=False,
        use_deliberation_probe=False,
        use_adaptive_thinking=False,
        use_energy_regularization=False,
    )
    model = DotyModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    tokens = torch.randint(0, 512, (2, 8))

    # Run 3 optimizer steps so AdamW state (step, exp_avg, exp_avg_sq) is populated
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model(tokens, targets=tokens)
        loss.backward()
        optimizer.step()

    # Grow K=2 -> 3 -> 4 -> 5
    for expected_k in (3, 4, 5):
        model.eval()
        with torch.no_grad():
            loss_before = model(tokens, targets=tokens)[0].item()

        prev_s0_p = model.volumetric_core.intra_shell_swiglu[0].fc_gate.weight
        prev_s0_w = prev_s0_p.detach().clone()
        prev_exp_avg = optimizer.state[prev_s0_p]["exp_avg"].detach().clone()
        prev_step = optimizer.state[prev_s0_p]["step"].detach().clone()

        model, optimizer, info = grow_doty_model_by_one_shell(
            model, optimizer=optimizer, tracts_per_new_shell=2
        )
        assert model.config.num_shells == expected_k
        assert info["new_shells"] == expected_k
        assert info["preserved_opt_tensors"] > 0

        # Existing shell weights & AdamW state preserved 1:1, no stale param refs
        new_param_ids = {id(p) for p in model.parameters()}
        opt_param_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
        assert opt_param_ids == new_param_ids, "Optimizer param_groups contain stale or missing params"
        for p, st in optimizer.state.items():
            assert id(p) in new_param_ids, "Stale parameter found in optimizer.state"
            if "exp_avg" in st:
                assert st["exp_avg"].shape == p.shape
                assert st["exp_avg_sq"].shape == p.shape

        new_s0_p = model.volumetric_core.intra_shell_swiglu[0].fc_gate.weight
        assert torch.allclose(new_s0_p, prev_s0_w)
        assert torch.allclose(optimizer.state[new_s0_p]["exp_avg"], prev_exp_avg)
        assert torch.equal(optimizer.state[new_s0_p]["step"], prev_step)

        # New tracts strictly outward skip (dst - src >= 2) targeting S_{expected_k - 1}
        for s, d in info["added_edges"]:
            assert d == expected_k - 1
            assert d - s >= 2

        # Strategy C: negligible immediate loss shock on growth
        model.eval()
        with torch.no_grad():
            loss_after = model(tokens, targets=tokens)[0].item()
        assert abs(loss_after - loss_before) < 0.02, f"Loss shock too large: {loss_before} -> {loss_after}"

        # Step optimizer once on expanded model to confirm state continuity
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model(tokens, targets=tokens)
        loss.backward()
        for k in range(model.config.num_shells):
            g_norm = model.volumetric_core.intra_shell_swiglu[k].fc_gate.weight.grad.norm().item()
            assert g_norm > 0.0, f"Shell {k} has zero gradient!"
        assert model.volumetric_core.shortcut_gate.grad.abs().sum().item() > 0.0
        optimizer.step()


def test_adaptive_monitor_requires_val_plateau_and_healthy_grads():
    mon = AdaptiveShellEmploymentMonitor(
        max_shells=3,
        check_interval=10,
        min_steps_before_first_growth=20,
        cooldown_steps=10,
        min_rel_improve=0.01,
        min_grad_health=1e-4,
        patience_windows=2,
    )
    # Collapsed gradients must NOT trigger growth even when val loss plateaus
    for step in (10, 20, 30, 40):
        assert not mon.update(step, train_loss=5.0, current_shells=2, val_loss=5.0, mean_shell_grad=0.0)

    # Healthy gradients + 2 consecutive plateau windows MUST trigger K=2 -> 3
    assert not mon.update(50, train_loss=5.0, current_shells=2, val_loss=5.0, mean_shell_grad=1e-2)
    assert mon.update(60, train_loss=5.0, current_shells=2, val_loss=5.0, mean_shell_grad=1e-2)
