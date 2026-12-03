"""
CerebroSpheroid V5: High-Performance Cortical Architecture
==========================================================
Unified functional namespace providing modular isolation across core subsystems:

1. MODEL & COGNITIVE ARCHITECTURE (`src.model` / `spheroid_v5`, `cortical_expansion`, `cerebro_reward_model`)
   - Concentric cortical shells, radial manifold dynamics, and recurrent latent deliberation cycles.
   - Net2Net cortical expansion with parameter inheritance.
   - Cognitive reasoning and exploration reward verification.

2. OPTIMIZATION & MANIFOLD REGULARIZATION (`src.optimizer` / `spheroid_optimizer`, `src.jax.scmer_optimizer`)
   - SCMER (Selective Cosine-Margin Embedding Regularization) with Polar Order-5 Newton-Schulz orthogonalization.
   - Spectral norm clamping and rank-adaptive gating acceleration.
   - Native JAX TPU SCMER and optax training step builders.

3. DATA & CONTEXT CURRICULUM (`src.data` / `rectified_streamer`, `corpus`, `elastic_window`, `graded_curriculum`)
   - 100% loss-bearing contiguous pretraining data streamer.
   - SmolLM2 4-stage developmental context curriculum (512 -> 1024 -> 2048 -> 4096 tokens).
   - Multi-corpus streaming abstractions (FineWeb, The Stack v2, Cosmopedia v2).
   - Elastic context window scheduling and teacher distillation digestion.

4. CLOUD SYNCHRONIZATION & REMOTE VAULT (`src.cloud` / `cloud_sync`, `hf_utils`, `src.jax.checkpoint`)
   - Sequential chunked streaming checkpoint mirror to bioflo.in (Cloudflare 100MB safe).
   - 0ms TPU pause asynchronous checkpoint management (bare BF16 remote, full local state).
   - Centralized website vault credential management and authenticated HuggingFace streaming.

5. AGENTIC & REASONING INFRASTRUCTURE (`src.agentic` / `agentic_harness`, `factual_knowledge_engine`)
   - Standardized 3-tier reasoning boundary (<think> -> <tool_call> -> response).
   - Factual table grounding and knowledge retrieval.
"""

import importlib
from typing import Any, Dict, Tuple

_SUBMODULE_ALIASES: Dict[str, str] = {
    "cloud": "cloud_sync",
    "streamer": "rectified_streamer",
    "corpus": "corpus",
    "elastic_window": "elastic_window",
    "hf_utils": "hf_utils",
    "model": "doty_model",
    "optimizer": "spheroid_optimizer",
    "agentic": "agentic_harness",
    "jax": "jax",
}

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # cloud_sync
    "push_checkpoint": ("cloud_sync", "push_checkpoint"),
    "push_checkpoint_async": ("cloud_sync", "push_checkpoint_async"),
    "pull_checkpoint": ("cloud_sync", "pull_checkpoint"),
    "get_sync_token": ("cloud_sync", "get_sync_token"),
    "notify_training_start": ("cloud_sync", "notify_training_start"),
    "push_remote_token_tracker": ("cloud_sync", "push_remote_token_tracker"),
    "fetch_remote_token_tracker": ("cloud_sync", "fetch_remote_token_tracker"),
    "clear_remote_tokens": ("cloud_sync", "clear_remote_tokens"),
    # hf_utils
    "get_hf_token": ("hf_utils", "get_hf_token"),
    "fetch_hf_token_from_website": ("hf_utils", "fetch_hf_token_from_website"),
    # rectified_streamer
    "RectifiedContiguousPretrainStreamer": ("rectified_streamer", "RectifiedContiguousPretrainStreamer"),
    # spheroid_optimizer
    "SCMEROptimizer": ("spheroid_optimizer", "SCMEROptimizer"),
    "newton_schulz5": ("spheroid_optimizer", "newton_schulz5"),
    "build_scmer_optimizer": ("spheroid_optimizer", "build_scmer_optimizer"),
    # cortical_expansion
    "build_cortical_expansion_masks": ("cortical_expansion", "build_cortical_expansion_masks"),
    "apply_net2net_cortical_init": ("cortical_expansion", "apply_net2net_cortical_init"),
    "generate_expanded_tract_wiring": ("cortical_expansion", "generate_expanded_tract_wiring"),
    "count_cortical_expansion_params": ("cortical_expansion", "count_cortical_expansion_params"),
    "compute_cortical_anneal_factor": ("cortical_expansion", "compute_cortical_anneal_factor"),
    # cerebro_reward_model
    "CerebroExplorationRewardModel": ("cerebro_reward_model", "CerebroExplorationRewardModel"),
    "CerebroCuriosityRND": ("cerebro_reward_model", "CerebroCuriosityRND"),
    "ConcentricManifoldExplorer": ("cerebro_reward_model", "ConcentricManifoldExplorer"),
    # agentic_harness
    "AgenticSpheroidHarness": ("agentic_harness", "AgenticSpheroidHarness"),
    "SandboxedToolExecutor": ("agentic_harness", "SandboxedToolExecutor"),
    "execute_agentic_tool": ("agentic_harness", "execute_agentic_tool"),
    # factual_knowledge_engine
    "FactualKnowledgeEngine": ("factual_knowledge_engine", "FactualKnowledgeEngine"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULE_ALIASES:
        mod = importlib.import_module(f".{_SUBMODULE_ALIASES[name]}", __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_EXPORTS:
        submod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f".{submod_name}", __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    # Namespaces
    "cloud",
    "streamer",
    "corpus",
    "elastic_window",
    "hf_utils",
    "model",
    "optimizer",
    "agentic",
    "jax",
    # Functions & Classes
    "push_checkpoint",
    "push_checkpoint_async",
    "pull_checkpoint",
    "get_sync_token",
    "notify_training_start",
    "push_remote_token_tracker",
    "fetch_remote_token_tracker",
    "clear_remote_tokens",
    "get_hf_token",
    "fetch_hf_token_from_website",
    "RectifiedContiguousPretrainStreamer",
    "SCMEROptimizer",
    "newton_schulz5",
    "build_scmer_optimizer",
    "build_cortical_expansion_masks",
    "apply_net2net_cortical_init",
    "generate_expanded_tract_wiring",
    "count_cortical_expansion_params",
    "compute_cortical_anneal_factor",
    "CerebroExplorationRewardModel",
    "CerebroCuriosityRND",
    "ConcentricManifoldExplorer",
    "AgenticSpheroidHarness",
    "SandboxedToolExecutor",
    "execute_agentic_tool",
    "FactualKnowledgeEngine",
]
