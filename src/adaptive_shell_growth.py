"""
Adaptive Shell Employment (Neurogenesis) for Doty v0.1
======================================================
Starts training with minimal shells (K=2: S0 and S1) and dynamically employs
additional shells (S2, S3, ..., S_{K_max-1}) when held-out validation loss
plateaus while shell gradients remain healthy, preserving:
  1. All existing shell weights and outward skip tract indices 1:1.
  2. Optimizer momentum (exp_avg, exp_avg_sq, step) for all unchanged/sliced params.
  3. Function-preserving expansion (Strategy C: negligible immediate NLL shock).
  4. 100% unlocked shells (AGENTS.md Directive #7).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.doty_config import DotyConfig
from src.pytorch.doty_model import DotyModel


class AdaptiveShellEmploymentMonitor:
    """Monitors held-out validation plateau + gradient health across multiple windows."""

    def __init__(
        self,
        max_shells: int = 3,
        check_interval: int = 50,
        min_steps_before_first_growth: int = 100,
        cooldown_steps: int = 100,
        min_rel_improve: float = 0.005,
        min_grad_health: float = 1e-6,
        patience_windows: int = 2,
        ema_alpha: float = 0.1,
    ):
        self.max_shells = int(max_shells)
        self.check_interval = int(check_interval)
        self.min_steps_before_first_growth = int(min_steps_before_first_growth)
        self.cooldown_steps = int(cooldown_steps)
        self.min_rel_improve = float(min_rel_improve)
        self.min_grad_health = float(min_grad_health)
        self.patience_windows = int(patience_windows)
        self.ema_alpha = float(ema_alpha)

        self.ema_loss: Optional[float] = None
        self.last_val_loss: Optional[float] = None
        self.consecutive_plateau_windows: int = 0
        self.last_growth_step: int = 0
        self.history: List[Dict[str, Any]] = []

    def update(
        self,
        step: int,
        train_loss: float,
        current_shells: int,
        val_loss: Optional[float] = None,
        mean_shell_grad: float = 1.0,
    ) -> bool:
        """
        Returns True if a new shell should be employed at `step`:
          (val_loss plateau for `patience_windows` consecutive evals) AND (grad_health > min_grad_health).
        """
        if self.ema_loss is None:
            self.ema_loss = float(train_loss)
        else:
            self.ema_loss = (1.0 - self.ema_alpha) * self.ema_loss + self.ema_alpha * float(train_loss)

        metric = float(val_loss) if val_loss is not None else self.ema_loss

        if current_shells >= self.max_shells:
            return False
        if step < self.min_steps_before_first_growth:
            if step % self.check_interval == 0:
                self.last_val_loss = metric
            return False
        if (step - self.last_growth_step) < self.cooldown_steps:
            return False
        if step % self.check_interval != 0:
            return False

        if self.last_val_loss is None:
            self.last_val_loss = metric
            return False

        rel_improve = (self.last_val_loss - metric) / max(abs(self.last_val_loss), 1e-8)
        self.last_val_loss = metric

        if rel_improve < self.min_rel_improve and float(mean_shell_grad) > self.min_grad_health:
            self.consecutive_plateau_windows += 1
        else:
            self.consecutive_plateau_windows = 0

        if self.consecutive_plateau_windows >= self.patience_windows:
            self.consecutive_plateau_windows = 0
            self.last_growth_step = step
            self.history.append({
                "step": step,
                "from_shells": current_shells,
                "to_shells": current_shells + 1,
                "val_loss": metric,
                "rel_improve": rel_improve,
                "mean_shell_grad": float(mean_shell_grad),
            })
            return True
        return False


def _select_new_outward_tracts(new_shell_idx: int, num_new_tracts: int, min_skip: int = 2) -> Tuple[List[int], List[int]]:
    """Selects outward skip sources (src <= new_shell_idx - min_skip) targeting `new_shell_idx`."""
    max_src = new_shell_idx - min_skip
    if max_src < 0:
        return [], []
    candidates = list(range(0, max_src + 1))
    srcs = [candidates[(i * len(candidates)) // max(1, num_new_tracts) % len(candidates)] for i in range(num_new_tracts)]
    dsts = [new_shell_idx] * len(srcs)
    return srcs, dsts


def _transfer_adamw_state(
    old_model: DotyModel,
    new_model: DotyModel,
    old_optimizer: Optional[torch.optim.Optimizer],
    new_optimizer: torch.optim.Optimizer,
    K_old: int,
    T_old: int,
) -> int:
    """Preserves AdamW moments (step, exp_avg, exp_avg_sq) for all existing parameters."""
    if old_optimizer is None:
        return 0
    old_named = dict(old_model.named_parameters())
    new_named = dict(new_model.named_parameters())
    preserved = 0

    for name, new_p in new_named.items():
        if name not in old_named:
            continue
        old_p = old_named[name]
        if old_p not in old_optimizer.state:
            continue
        ost = old_optimizer.state[old_p]
        if not ost:
            continue

        nst: Dict[str, Any] = {}
        for k, val in ost.items():
            if not torch.is_tensor(val) or val.ndim == 0:
                nst[k] = val.clone() if torch.is_tensor(val) else val
                continue
            if val.shape == new_p.shape:
                nst[k] = val.clone().to(device=new_p.device, dtype=val.dtype)
            else:
                buf = torch.zeros_like(new_p, dtype=val.dtype, device=new_p.device)
                if name in ("volumetric_core.shell_gains", "motor_decoder.shell_score"):
                    buf[:K_old].copy_(val)
                elif name in (
                    "volumetric_core.laminar_in_gate",
                    "volumetric_core.laminar_out_gate",
                    "volumetric_core.w_radial_in",
                    "volumetric_core.w_radial_out",
                ):
                    buf[: K_old - 1].copy_(val)
                elif name in (
                    "volumetric_core.shortcut_weight",
                    "volumetric_core.shortcut_gate",
                    "volumetric_core.tract_router.weight",
                ):
                    buf[:T_old].copy_(val)
                nst[k] = buf
        new_optimizer.state[new_p] = nst
        preserved += 1
    return preserved


def grow_doty_model_by_one_shell(
    model: DotyModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    tracts_per_new_shell: int = 3,
    new_shell_gain_init: float = 1e-3,
    new_gate_init: float = -6.0,
    new_score_init: float = -8.0,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> Tuple[DotyModel, Optional[torch.optim.Optimizer], Dict[str, Any]]:
    """
    Function-preserving expansion (Strategy C) from K -> K+1 shells.
    Preserves all existing weights, tract wiring, and AdamW optimizer state.
    """
    old_cfg: DotyConfig = model.config
    K_old = int(old_cfg.num_shells)
    K_new = K_old + 1
    T_old = int(old_cfg.num_shortcut_tracts)

    min_skip = int(getattr(old_cfg, "outward_skip_min_delta", 2)) if bool(getattr(old_cfg, "prohibit_adjacent_outward", True)) else 1
    new_srcs, new_dsts = _select_new_outward_tracts(K_old, tracts_per_new_shell, min_skip=min_skip)
    T_new = T_old + len(new_srcs)

    new_cfg = replace(
        old_cfg,
        num_shells=K_new,
        num_shortcut_tracts=T_new,
        top_k_tracts=min(int(old_cfg.top_k_tracts) + len(new_srcs), T_new),
    )

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    new_model = DotyModel(new_cfg).to(device=device, dtype=dtype)

    old_sd = model.state_dict()
    new_sd = new_model.state_dict()

    with torch.no_grad():
        for k, v in new_sd.items():
            if k not in old_sd:
                continue
            ov = old_sd[k]
            if ov.shape == v.shape:
                v.copy_(ov)
            elif k == "volumetric_core.shell_gains":
                v[:K_old].copy_(ov)
                v[K_old].fill_(new_shell_gain_init)
            elif k == "motor_decoder.shell_score":
                v[:K_old].copy_(ov)
                v[K_old].fill_(new_score_init)
            elif k in (
                "volumetric_core.laminar_in_gate",
                "volumetric_core.laminar_out_gate",
                "volumetric_core.w_radial_in",
                "volumetric_core.w_radial_out",
            ):
                v[: K_old - 1].copy_(ov)
            elif k == "volumetric_core.shortcut_weight":
                v[:T_old].copy_(ov)
            elif k == "volumetric_core.shortcut_gate":
                v[:T_old].copy_(ov)
                if T_new > T_old:
                    v[T_old:].fill_(new_gate_init)
            elif k == "volumetric_core.tract_router.weight":
                v[:T_old].copy_(ov)

        new_model.load_state_dict(new_sd)

        old_src = model.volumetric_core.src_indices.to(device=device)
        old_dst = model.volumetric_core.dst_indices.to(device=device)
        if new_srcs:
            add_src = torch.tensor(new_srcs, dtype=old_src.dtype, device=device)
            add_dst = torch.tensor(new_dsts, dtype=old_dst.dtype, device=device)
            new_model.volumetric_core.src_indices = torch.cat([old_src, add_src], dim=0)
            new_model.volumetric_core.dst_indices = torch.cat([old_dst, add_dst], dim=0)
        else:
            new_model.volumetric_core.src_indices = old_src
            new_model.volumetric_core.dst_indices = old_dst

    new_optimizer: Optional[torch.optim.Optimizer] = None
    preserved_states = 0
    if optimizer is not None:
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=lr, weight_decay=weight_decay)
        preserved_states = _transfer_adamw_state(model, new_model, optimizer, new_optimizer, K_old, T_old)

    info = {
        "old_shells": K_old,
        "new_shells": K_new,
        "old_tracts": T_old,
        "new_tracts": T_new,
        "added_edges": list(zip(new_srcs, new_dsts)),
        "preserved_opt_tensors": preserved_states,
    }
    return new_model, new_optimizer, info
