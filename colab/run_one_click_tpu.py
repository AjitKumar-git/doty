#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Doty v0.1 (doty_micro): One-Click Cloud TPU Runner
==================================================
Complete, self-contained one-click training script for Google Colab TPU v5e/lite.
Automatically handles:
  1. Cloud TPU device verification (JAX + native TPU v5 lite MXU bfloat16)
  2. Hugging Face Hub authentication (dynamically fetched from website vault)
  3. Bioflo.in cloud synchronization token setup
  4. Checkpoint directory resolution (local scratch storage, zero Google Drive dependency)
  5. Autonomous resumption from highest step milestone or remote latest.pt
  6. Pure 100% Loss-Bearing Contiguous Pretraining (SmolLM2 4-stage curriculum)
  7. Lightweight cloud sync (bare BF16 weights-only, non-blocking upload)
"""

import argparse
import os
import sys

# Keep PyTorch CPU-only for .pt checkpoint I/O so JAX owns the TPU and torch_tpu doesn't autoload.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def setup_colab_environment(preset: str = "doty_micro"):
    """Configures system hugepages, TPU backend, Hugging Face auth, and directories."""
    print("=" * 80)
    print(f"⚡ DOTY v0.1 ({preset}): PURE JAX HIGH-THROUGHPUT CLOUD TPU RUNNER")
    print("=" * 80)

    # 1. Enable Linux Transparent Hugepages
    os.system("sudo sh -c 'echo always > /sys/kernel/mm/transparent_hugepage/enabled' 2>/dev/null || true")

    # 2. Verify JAX and TPU acceleration
    try:
        import jax
        devices = jax.devices()
        dev_kind = devices[0].device_kind if devices else "CPU"
        is_tpu = any("TPU" in d.device_kind.upper() for d in devices)
        print(f"JAX Version     : {jax.__version__}")
        print(f"JAX Backend     : {jax.default_backend().upper()}")
        print(f"Active Devices  : {len(devices)} x {dev_kind}")
        if is_tpu:
            print("Precision       : bfloat16 (Native TPU v5 lite MXU)")
        else:
            print("⚠️ Warning: Running on CPU/GPU. In Colab, select: Runtime -> Change runtime type -> TPU v5e.")
    except Exception as e_jax:
        print(f"⚠️ JAX device detection notice: {e_jax}")

    # 3. Setup Bioflo Cloud Sync Token
    from src.cloud_sync import get_sync_token
    from src.hf_utils import get_hf_token

    bioflo_tok = get_sync_token()
    os.environ["BIOFLO_SYNC_TOKEN"] = bioflo_tok
    os.environ["CEREBRO_SYNC_TOKEN"] = bioflo_tok
    print("🌐 Bioflo Cloud Sync Token configured.")

    # 4. Authenticate Hugging Face Hub (Dynamically fetched from website vault)
    hf_tok = get_hf_token()
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok
        try:
            from huggingface_hub import login
            login(token=hf_tok, add_to_git_credential=False)
            print(f"🔑 Hugging Face Hub dynamically authenticated from website vault ({hf_tok[:4]}...{hf_tok[-4:]}).")
        except Exception as e_login:
            print(f"ℹ️ Hugging Face login notice: {e_login}")
    else:
        print("⚠️ Hugging Face Hub token could not be resolved.")

    # 5. Resolve Local Checkpoint Directory (Zero Google Drive dependency, synced directly to bioflo.in)
    if os.path.exists("/content"):
        ckpt_dir = f"/content/checkpoints/{preset}"
        print(f"📁 Checkpoint Destination: Colab Scratch Storage ({ckpt_dir})")
    else:
        ckpt_dir = os.path.join(REPO_ROOT, "checkpoints", preset)
        print(f"📁 Checkpoint Destination: Local Directory ({ckpt_dir})")

    os.makedirs(ckpt_dir, exist_ok=True)
    print("=" * 80 + "\n")
    return ckpt_dir, bioflo_tok


def main():
    parser = argparse.ArgumentParser(description="Doty v0.1 Cloud TPU Runner")
    parser.add_argument(
        "--preset",
        type=str,
        default=os.environ.get("PRESET", "doty_micro"),
        choices=["doty_micro", "doty_small", "doty_medium", "doty_full", "doty_pyramid"],
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        default=os.environ.get("FROM_SCRATCH", "false").lower() in ("true", "1"),
    )
    parser.add_argument("--target-tokens", type=int, default=int(os.environ.get("TARGET_TOKENS", str(1_000_000_000))))
    parser.add_argument("--effective-batch-size", type=int, default=int(os.environ.get("EFFECTIVE_BATCH_SIZE", "128")))
    parser.add_argument("--seq-len", type=int, default=int(os.environ.get("SEQ_LEN", "2048")))
    parser.add_argument("--save-interval", type=int, default=int(os.environ.get("SAVE_INTERVAL", "100")))
    parser.add_argument("--dataset-source", type=str, default=os.environ.get("DATASET_SOURCE", "pretrain"))
    args = parser.parse_args()

    ckpt_dir, bioflo_tok = setup_colab_environment(preset=args.preset)

    # Import training runner
    from training.train_doty_tpu_jax import run_training

    run_training(
        preset=args.preset,                    # Model preset (default: doty_micro, ~37.6M params)
        from_scratch=args.from_scratch,        # True: Clean start from Step 0; False: Resume
        auto_tune=True,                        # Auto-tunes batch size & remat for active TPU
        force_tune=False,                      # Bypasses micro-benchmarks when cached
        effective_batch_size=args.effective_batch_size,
        save_interval=args.save_interval,      # Back up every N steps
        target_tokens=args.target_tokens,      # Default: 1.0B tokens for doty_micro
        dataset_source=args.dataset_source,    # Pure Contiguous Pretraining (SmolLM2 4-stage curriculum)
        elastic_window=False,                  # Pure contiguous 100% loss-bearing sequences (zero prompt masking)
        thinking_cycles=4,                     # Matches doty_micro preset deliberation depth
        min_context_window=args.seq_len,       # Fixed horizon from Step 0
        context_curriculum=False,              # Fixed horizon (no window ramp)
        total_window=args.seq_len,             # Max horizon
        sensory_position_steps=args.seq_len,   # Learned position step horizon
        max_phase_steps=args.seq_len,          # Learned phase clock horizon
        checkpoint_dir=ckpt_dir,               # Checkpoint destination
        cloud_sync=True,                       # Bioflo.in bi-directional live sync
        cloud_weights_only=True,               # Bare BF16 weights-only fast uploads
        save_optimizer_state=True,             # Preserves Spheroid moments locally on disk
        cloud_token=bioflo_tok,
        resume_target="latest",                # Prioritizes latest checkpoint
        resume_warmup_steps=100,               # Smooth 100-step warmup on resume
        scmer_lambda=0.05,                     # SCMER anti-anisotropy regularizer strength
        scmer_margin=0.12,                     # Cosine margin threshold m
        scmer_subsample=512,                   # Subsampled vocabulary rows per event
        scmer_pair_samples=8192,               # Subsampled unique token pairs
        run_id=os.environ.get("RUN_ID", None), # Explicit run identifier (or auto-generated and persistent)
        scmer_interval=16,                     # SCMER execution interval
    )


if __name__ == "__main__":
    main()
