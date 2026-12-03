"""
Doty v0.1: Pure JAX Spheroid Engine Package.
"""

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # doty_model
    "DotyConfig": (".doty_model", "DotyConfig"),
    "DOTY_PRESETS": (".doty_model", "DOTY_PRESETS"),
    "init_params_doty": (".doty_model", "init_params_doty"),
    "ModelConfigV5": (".doty_model", "ModelConfigV5"),
    "PRESETS_V5": (".doty_model", "PRESETS_V5"),
    "init_params_v5": (".doty_model", "init_params_v5"),
    "generate_small_world_indices": (".doty_model", "generate_small_world_indices"),
    "encode_sensory": (".doty_model", "encode_sensory"),
    "deliberate_step": (".doty_model", "deliberate_step"),
    "deliberate_cycles_jax": (".doty_model", "deliberate_cycles_jax"),
    "emit_step": (".doty_model", "emit_step"),
    "training_rollout": (".doty_model", "training_rollout"),
    "compute_manifold_diagnostics_jax": (".doty_model", "compute_manifold_diagnostics_jax"),
    "generate_text_jax": (".doty_model", "generate_text_jax"),
    # spheroid_optimizer
    "zeropower_via_newtonschulz5_jax": (".spheroid_optimizer", "zeropower_via_newtonschulz5_jax"),
    "clamp_spectral_norm_jax": (".spheroid_optimizer", "clamp_spectral_norm_jax"),
    "init_spheroid_opt_state": (".spheroid_optimizer", "init_spheroid_opt_state"),
    "build_spheroid_train_engine": (".spheroid_optimizer", "build_spheroid_train_engine"),
    "build_train_step_spheroid": (".spheroid_optimizer", "build_train_step_spheroid"),
    # scmer_optimizer & scmer
    "init_scmer_opt_state": (".scmer_optimizer", "init_scmer_opt_state"),
    "build_scmer_train_engine": (".scmer_optimizer", "build_scmer_train_engine"),
    "build_train_step_scmer": (".scmer_optimizer", "build_train_step_scmer"),
    "build_pmap_local_sgd_step_scmer": (".scmer_optimizer", "build_pmap_local_sgd_step_scmer"),
    "compute_scmer_step": (".scmer", "compute_scmer_step"),
    # checkpoint
    "save_jax_to_torch_pt": (".checkpoint", "save_jax_to_torch_pt"),
    "load_torch_pt_to_jax": (".checkpoint", "load_torch_pt_to_jax"),
    "adapt_and_load_checkpoint_weights": (".checkpoint", "adapt_and_load_checkpoint_weights"),
    "adapt_jax_to_torch_state_dict": (".checkpoint", "adapt_jax_to_torch_state_dict"),
    "discover_latest_checkpoint": (".checkpoint", "discover_latest_checkpoint"),
    "AsyncCheckpointManager": (".checkpoint", "AsyncCheckpointManager"),
    # data_streamer & autotune
    "LinguisticDataStreamer": (".data_streamer", "LinguisticDataStreamer"),
    "run_auto_tuner": ("autotune.auto_tuner", "run_auto_tuner"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_path, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path, __name__ if mod_path.startswith(".") else None)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "DotyConfig",
    "DOTY_PRESETS",
    "init_params_doty",
    "ModelConfigV5",
    "PRESETS_V5",
    "init_params_v5",
    "generate_small_world_indices",
    "encode_sensory",
    "deliberate_step",
    "deliberate_cycles_jax",
    "emit_step",
    "training_rollout",
    "compute_manifold_diagnostics_jax",
    "generate_text_jax",
    "zeropower_via_newtonschulz5_jax",
    "clamp_spectral_norm_jax",
    "init_spheroid_opt_state",
    "build_spheroid_train_engine",
    "build_train_step_spheroid",
    "save_jax_to_torch_pt",
    "load_torch_pt_to_jax",
    "adapt_and_load_checkpoint_weights",
    "adapt_jax_to_torch_state_dict",
    "discover_latest_checkpoint",
    "AsyncCheckpointManager",
    "LinguisticDataStreamer",
    "run_auto_tuner",
]
