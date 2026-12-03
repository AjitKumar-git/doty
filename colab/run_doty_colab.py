#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Doty v0.1: One-Click Google Colab Runner (GPU / TPU)
====================================================
Clones/syncs the public `doty` repository, authenticates Hugging Face Hub,
and launches Doty v0.1 training on `AjitKumar-Bio/DeepWeb` + `DeepCode` + `DeepMath` + `DeepSynth`.
"""

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def setup_environment() -> None:
    from src.hf_utils import get_hf_token

    hf_tok = get_hf_token()
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok
        try:
            from huggingface_hub import login
            login(token=hf_tok, add_to_git_credential=False)
            print(f"Authenticated Hugging Face Hub ({hf_tok[:4]}...{hf_tok[-4:]}).")
        except Exception as exc:
            print(f"Hugging Face login notice: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Doty v0.1 One-Click Colab Runner")
    parser.add_argument(
        "--preset",
        type=str,
        default="doty_micro",
        choices=["doty_micro", "doty_small", "doty_medium", "doty_full"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--target-batch-size", type=int, default=32)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--thinking-cycles", type=int, default=4)
    parser.add_argument("--from-scratch", action="store_true", default=True)
    args = parser.parse_args()

    setup_environment()

    cmd = [
        sys.executable,
        "-u",
        os.path.join(REPO_ROOT, "scripts", "train_v5_graded_curriculum.py"),
        "--model-preset", args.preset,
        "--dataset-source", "pretrain",
        "--batch-size", str(args.batch_size),
        "--target-batch-size", str(args.target_batch_size),
        "--prompt-len", str(args.prompt_len),
        "--seq-len", str(args.seq_len),
        "--amp-dtype", "bfloat16",
        "--no-adaptive-thinking",
        "--thinking-cycles", str(args.thinking_cycles),
        "--checkpoint-dir", f"checkpoints/{args.preset}",
    ]
    if args.from_scratch:
        cmd.append("--from-scratch")

    print("Launching:", " ".join(cmd))
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
