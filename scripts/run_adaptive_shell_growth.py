#!/usr/bin/env python3
"""
Controlled Adaptive Shell Employment Experiment (K=2 -> K=3 vs Fixed K=2)
=========================================================================
Trains a Doty v0.1 model starting at K=2 (S0, S1) on AjitKumar-Bio/Deep*
with held-out validation evaluation, gradient-health gating, Strategy C
function-preserving expansion, and full AdamW optimizer-state preservation.
"""

import argparse
import os
import subprocess
import sys
import time
from collections import Counter
from typing import Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.adaptive_shell_growth import AdaptiveShellEmploymentMonitor, grow_doty_model_by_one_shell
from src.corpus import build_tokenizer
from src.doty_config import DotyConfig
from src.pytorch.doty_model import DotyModel
from src.rectified_streamer import RectifiedContiguousPretrainStreamer


def audit_connectivity(model: DotyModel, label: str) -> None:
    K = model.config.num_shells
    srcs = model.volumetric_core.src_indices.tolist()
    dsts = model.volumetric_core.dst_indices.tolist()
    edges = list(zip(srcs, dsts))
    in_deg = Counter(dsts)
    out_deg = Counter(srcs)
    deg_str = ", ".join(f"S{k}:(in={in_deg[k]},out={out_deg[k]})" for k in range(K))
    print(f"🔍 [Connectivity Audit: {label}] K={K}, T={len(edges)} (unique={len(set(edges))}), edges={edges}")
    print(f"   Per-shell degree: {deg_str}")


def _gpu_telemetry() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        if out:
            temp, util = [x.strip() for x in out.split(",")[:2]]
            return f"{temp}C/{util}%"
    except Exception:
        pass
    return "n/a"


@torch.no_grad()
def evaluate_heldout(model: DotyModel, val_batches, device: torch.device) -> Tuple[float, list]:
    model.eval()
    losses = []
    K = model.config.num_shells
    D = model.config.surface_dim
    probe_s = torch.randn(2, K, D, device=device, dtype=next(model.parameters()).dtype)
    next_s = model.volumetric_core.deliberate_step(probe_s)
    r_k = [
        round(((next_s[:, k, :] - probe_s[:, k, :]).norm() / (probe_s[:, k, :].norm() + 1e-8)).item(), 4)
        for k in range(K)
    ]
    for prompts, targets in val_batches:
        loss, _ = model(prompts.to(device), targets=targets.to(device))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses)), r_k


def measure_shell_logit_sensitivity(model: DotyModel, device: torch.device) -> list:
    model.eval()
    K = model.config.num_shells
    D = model.config.surface_dim
    H = model.config.num_heads
    Dh = D // H
    dtype = next(model.parameters()).dtype
    s0 = torch.randn(2, K, D, device=device, dtype=dtype, requires_grad=True)
    s_delib = s0
    for _ in range(model.config.thinking_cycles):
        s_delib = model.volumetric_core.deliberate_step(s_delib)
    sensory_kv = (
        torch.randn(2, H, 4, Dh, device=device, dtype=dtype),
        torch.randn(2, H, 4, Dh, device=device, dtype=dtype),
    )
    plan = model.motor_decoder.init_plan(2, device)
    logits, _, _, _ = model.motor_decoder(
        s_delib, sensory_kv, model.sensory_dnn.embedding.weight, plan=plan, step_idx=0
    )
    grad_s0 = torch.autograd.grad((logits * torch.randn_like(logits)).sum(), s0)[0]
    norms = [grad_s0[:, k, :].norm().item() for k in range(K)]
    tot2 = sum(x * x for x in norms) + 1e-12
    model.train()
    return [round((x * x) / tot2 * 100.0, 2) for x in norms]


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled K=2->3 adaptive shell growth vs fixed K=2 baseline")
    parser.add_argument("--surface-dim", type=int, default=384)
    parser.add_argument("--radial-dim", type=int, default=192)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--start-shells", type=int, default=2)
    parser.add_argument("--max-shells", type=int, default=3)
    parser.add_argument("--fixed-k", action="store_true", help="Disable growth for matched fixed-K baseline")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--min-steps-first-growth", type=int, default=150)
    parser.add_argument("--cooldown-steps", type=int, default=100)
    parser.add_argument("--min-rel-improve", type=float, default=0.005)
    parser.add_argument("--patience-windows", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tok = build_tokenizer("llama")

    cfg = DotyConfig(
        vocab_size=32000,
        surface_dim=args.surface_dim,
        radial_dim=args.radial_dim,
        num_shells=args.start_shells,
        num_shortcut_tracts=3 if args.start_shells >= 3 else 0,
        num_heads=args.num_heads,
        top_k_tracts=3 if args.start_shells >= 3 else 0,
        thinking_cycles=4,
        use_sensory_self_attn=True,
        use_sparse_mot=False,
        use_deliberation_probe=False,
        use_adaptive_thinking=False,
        use_energy_regularization=False,
        use_outward_only_topology=True,
        prohibit_adjacent_outward=True,
        outward_skip_min_delta=2,
    )
    model = DotyModel(cfg).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    streamer = RectifiedContiguousPretrainStreamer(
        tokenizer=tok,
        batch_size=args.batch_size,
        block_size=args.seq_len,
        stage="pretrain",
    )
    # Fixed held-out validation batches drawn before step 1
    heldout = []
    for _ in range(args.val_batches):
        b = streamer.get_batch()
        heldout.append((torch.as_tensor(b[0], dtype=torch.long), torch.as_tensor(b[1], dtype=torch.long)))

    max_shells = args.start_shells if args.fixed_k else args.max_shells
    monitor = AdaptiveShellEmploymentMonitor(
        max_shells=max_shells,
        check_interval=args.eval_interval,
        min_steps_before_first_growth=args.min_steps_first_growth,
        cooldown_steps=args.cooldown_steps,
        min_rel_improve=args.min_rel_improve,
        patience_windows=args.patience_windows,
    )

    mode_str = f"FIXED K={args.start_shells}" if args.fixed_k else f"ADAPTIVE K={args.start_shells}->{max_shells}"
    print(f"Starting {mode_str} on {device} ({dtype}) | Steps={args.steps} | Eval every {args.eval_interval}")
    audit_connectivity(model, f"init_{mode_str}")
    t0 = time.time()
    tokens_seen = 0
    prev_val = None

    for step in range(1, args.steps + 1):
        b = streamer.get_batch()
        prompts = torch.as_tensor(b[0], device=device, dtype=torch.long)
        targets = torch.as_tensor(b[1], device=device, dtype=torch.long)
        tokens_seen += int(targets.numel())

        optimizer.zero_grad(set_to_none=True)
        loss, _ = model(prompts, targets=targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_loss = float(loss.item())
        shell_grads = [
            round(model.volumetric_core.intra_shell_swiglu[k].fc_gate.weight.grad.norm().item(), 5)
            for k in range(model.config.num_shells)
        ]
        mean_grad = sum(shell_grads) / max(1, len(shell_grads))

        if step % args.eval_interval == 0 or step == 1:
            val_loss, r_k = evaluate_heldout(model, heldout, device)
            rel_imp = ((prev_val - val_loss) / max(abs(prev_val), 1e-8)) if prev_val is not None else 0.0
            prev_val = val_loss
            shell_scores = [round(torch.sigmoid(s).item(), 3) for s in model.motor_decoder.shell_score.detach()]
            sc_gates = [round(torch.sigmoid(g).item(), 4) for g in model.volumetric_core.shortcut_gate.detach()]
            elapsed = max(time.time() - t0, 1e-6)
            tps = tokens_seen / elapsed
            extra = ""
            if step in (1, 1000, 1250, 1500, 1750, 2000):
                sens = measure_shell_logit_sensitivity(model, device)
                extra = f" | LogitSens%={sens} | Gates={sc_gates} | GPU={_gpu_telemetry()}"
            print(
                f"[Step {step:4d}/{args.steps} | Tok={tokens_seen:,} | {tps:.0f} tok/s] K={model.config.num_shells} | "
                f"Train={train_loss:.4f} | Val={val_loss:.4f} (Δrel={rel_imp:+.4f}) | "
                f"R_k={r_k} | Scores={shell_scores} | Grads={shell_grads}{extra}"
            )
            if monitor.update(step, train_loss, model.config.num_shells, val_loss=val_loss, mean_shell_grad=mean_grad):
                val_before = val_loss
                model, optimizer, info = grow_doty_model_by_one_shell(
                    model, optimizer=optimizer, tracts_per_new_shell=3, lr=args.lr, weight_decay=0.01
                )
                val_after, r_after = evaluate_heldout(model, heldout, device)
                print(
                    f"🌱 [GROWTH @ Step {step} | Tok={tokens_seen:,}] S{info['new_shells']-1} employed "
                    f"(K: {info['old_shells']}->{info['new_shells']}, edges={info['added_edges']}, "
                    f"preserved_opt={info['preserved_opt_tensors']}) | "
                    f"Val shock: {val_before:.4f} -> {val_after:.4f} (Δ={val_after - val_before:+.5f}) | R_k={r_after}"
                )
                audit_connectivity(model, f"post_growth_step_{step}")

    print(f"Completed {args.steps} steps ({tokens_seen:,} tokens) in {time.time() - t0:.1f}s | Final K={model.config.num_shells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
