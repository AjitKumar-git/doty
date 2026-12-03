"""
Shared CerebroSpheroid V5 Configuration & Presets
=================================================

Single source of truth for ModelConfigV5 and PRESETS_V5 imported by both
PyTorch (src/spheroid_v5.py) and JAX (src/jax/v5_model.py) implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


# Archived pre-V5.1 defaults (preserved for historical reference only; no longer used as active fallback)
LEGACY_V5_CONFIG_ARCHIVE: Dict[str, Any] = {
    "max_phase_steps": 4096,
    "sensory_position_steps": 1024,
    "num_sensory_layers": 1,
    "max_seq_len": 32768,
    "top_k_resonance": 16,
    "use_centralized_readout": True,
    "use_core_halting": True,
    "use_bidirectional_tracts": False,
    "preserve_shell_norm_clamp": True,
}


@dataclass
class DotyConfig:
    """Architectural hyperparameters for Doty v0.1 (PyTorch & JAX)."""
    vocab_size: int = 32000            # LLaMA Byte-Fallback BPE
    surface_dim: int = 768             # Spheroid boundary dimension (D)
    radial_dim: int = 512              # Radial wave channel depth (D_r)
    num_shells: int = 32               # Concentric spherical laminae (K)
    num_shortcut_tracts: int = 96      # Axonal shortcut tracts
    num_heads: int = 8                 # Arcuate Fasciculus cross-resonance heads
    max_phase_steps: int = 2048        # Premotor phase clock horizon
    sensory_position_steps: int = 2048 # Learned sensory position embedding capacity
    thinking_cycles: int = 4           # Subconscious deliberation steps before emission
    phase_scale: float = 2.0           # Normalized phase clock signal amplitude
    dropout: float = 0.0               # Regularization dropout (PyTorch)
    use_tied_embeddings: bool = True   # Affine-tied sensory-motor dictionary
    use_swiglu: bool = True            # SwiGLU non-linear gating
    use_shell_tap: bool = True         # Multi-shell efferent tap
    use_plan: bool = True              # Recurrent premotor executive plan
    use_sensory_self_attn: bool = True # Contextual inter-token self-attention in SensoryInputDNN
    num_sensory_layers: int = 4        # Stacked self-attention blocks in sensory encoder (V5.1)
    use_rope: bool = True              # Rotary Position Embeddings in Arcuate cross-resonance
    rope_theta: float = 500000.0       # Rotary Position Embedding base (32k+ horizon)
    max_seq_len: int = 2048            # Precomputed rotary horizon
    top_k_resonance: int = 0           # Full dense resonance in V5.1 (0 disables top-k truncation)
    use_deliberation_probe: bool = True        # Subconscious core probe of sensory KV buffer
    use_per_token_efference: bool = False      # Per-token motor efference feedback into core
    use_centralized_readout: bool = False      # Full-mantle readout in V5.1 (False)
    use_contractive_deliberation: bool = True  # Contractive state estimation
    contractive_delib_decay: float = 0.75      # Exponential decay rate for deliberation step size
    deliberation_early_halt_thresh: float = 0.025  # Early halt threshold on Shell 0 innovation
    use_spectral_core_readout: bool = True     # Orthonormal DCT multi-band spectral decomposition on Shell 0
    spectral_band_splits: Optional[Tuple[int, int, int]] = None  # Optional Low/Mid/High band splits
    use_core_inquiry: bool = True              # Deliberation probe inquiry driven by Shell 0
    use_dual_evidence_grounding: bool = True   # Dual evidence grounding (Core S0 + Mantle S15)
    sensory_evidence_core_scale: float = 0.05  # Evidence injection step scale
    use_core_halting: bool = False             # Disabled in V5.1
    deliberation_oscillation_halt: bool = True # Detect limit cycle / oscillation in deliberation
    use_laminar_transport: bool = True         # Learned depth-dependent inter-shell laminar transport gates
    # Frontier 2026 Architectural Upgrades
    use_adaptive_thinking: bool = True         # Dynamic halting gate during subconscious deliberation
    max_thinking_cycles: int = 8               # Upper bound for adaptive deliberation
    thinking_halt_threshold: float = 0.75      # Halting confidence threshold
    thinking_cost_weight: float = 0.001        # Mild ACT ponder regularization
    num_mtp_heads: int = 1                     # Multi-Token Prediction heads
    use_sparse_mot: bool = True                # Mixture-of-Tracts sparse axonal routing
    top_k_tracts: int = 24                     # Active shortcut tracts routed per step
    use_energy_regularization: bool = True     # Contrastive fixed-point energy guard
    enable_multimodal: bool = True             # Multimodal continuous sensory projection
    visual_dim: int = 512                      # Perceptual / Visual patch dimension
    audio_dim: int = 512                       # Acoustic / Audio frame dimension
    num_visual_patches: int = 16               # Default visual tokens per perceptual stimulus
    image_patch_size: int = 16                 # Pixel patch size (16x16)
    tool_token_id: Optional[int] = 31          # Token ID for tool execution trigger
    act_token_id: Optional[int] = 31           # Backward-compatible alias for tool_token_id
    think_token_id: Optional[int] = 29
    think_end_token_id: Optional[int] = 30
    tool_end_token_id: Optional[int] = 32
    act_end_token_id: Optional[int] = 32
    router_loss_weight: float = 0.0
    energy_reg_weight: float = 0.01
    use_selective_loss: bool = False           # Noise-capped selective token weighting
    selective_focal_gamma: float = 0.5         # Mild focal exponent on mastered tokens
    selective_noise_cap: float = 8.5           # Soft CE cap attenuating web-noise spikes
    z_loss_weight: float = 0.0                 # Logit Z-loss regularizer
    use_bidirectional_tracts: bool = True      # Bidirectional Option B tracts (V5.1)
    use_sequential_cascade: bool = False       # Sequential K-1 -> 0 shell cascade
    use_sync_inward_cascade: bool = False      # Synchronous (K-1)-hop inward cascade with mixed identity+SwiGLU connectors
    use_sensory_core_coupling: bool = False    # Per-token sensory-core coupling without recurrent h_t drift
    use_parallel_plan_scan: bool = False       # Parallel associative scan for plan recurrence
    preserve_shell_norm_clamp: bool = False    # Disabled in V5.1
    # Doty v0.1 Outward-Only Topology (native default for Doty v0.1)
    use_outward_only_topology: bool = True     # Remove all inward radial connections (S_{k+1} -> S_k) & inward tracts
    prohibit_adjacent_outward: bool = True     # Prohibit S_k -> S_{k+1} (e.g. S0 -> S1) when outward-only is active
    outward_skip_min_delta: int = 2            # Minimum shell jump (dst - src >= delta) for outward shortcut tracts
    # Optional per-shell / banded pyramid widths: (d_0, d_1, ..., d_{K-1})
    shell_dims: Optional[Tuple[int, ...]] = None
    # Sensory entry shell: "core" (legacy S0/radial profile) or "outer" (S_{K-1} outer-entry -> S_0 readout)
    sensory_entry_shell: str = "core"

    def get_shell_dims(self) -> Tuple[int, ...]:
        """Returns per-shell widths; defaults to uniform surface_dim across num_shells."""
        if self.shell_dims is not None:
            return tuple(self.shell_dims)
        return (int(self.surface_dim),) * int(self.num_shells)


DOTY_PRESETS: Dict[str, Dict[str, Any]] = {
    "doty_micro": {
        "surface_dim": 384,
        "radial_dim": 192,
        "num_shells": 8,
        "num_shortcut_tracts": 20,
        "num_heads": 6,
        "top_k_tracts": 10,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_outward_only_topology": True,
        "prohibit_adjacent_outward": True,
        "outward_skip_min_delta": 2,
    },
    "doty_radial_micro": {
        "surface_dim": 384,
        "radial_dim": 192,
        "num_shells": 8,
        "num_shortcut_tracts": 20,
        "num_heads": 6,
        "top_k_tracts": 10,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_outward_only_topology": False,
        "use_laminar_transport": True,
        "use_bidirectional_tracts": True,
        "use_centralized_readout": True,
        "use_shell_tap": False,
        "sensory_entry_shell": "outer",
    },
    "doty_small": {
        "surface_dim": 768,
        "radial_dim": 384,
        "num_shells": 16,
        "num_shortcut_tracts": 40,
        "num_heads": 12,
        "top_k_tracts": 20,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_outward_only_topology": True,
        "prohibit_adjacent_outward": True,
        "outward_skip_min_delta": 2,
    },
    "doty_medium": {
        "surface_dim": 1536,
        "radial_dim": 768,
        "num_shells": 32,
        "num_shortcut_tracts": 80,
        "num_heads": 16,
        "top_k_tracts": 40,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_outward_only_topology": True,
        "prohibit_adjacent_outward": True,
        "outward_skip_min_delta": 2,
    },
    "doty_full": {
        "surface_dim": 2560,
        "radial_dim": 1536,
        "num_shells": 48,
        "num_shortcut_tracts": 120,
        "num_heads": 20,
        "top_k_tracts": 60,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_outward_only_topology": True,
        "prohibit_adjacent_outward": True,
        "outward_skip_min_delta": 2,
    },
    "doty_pyramid": {
        "surface_dim": 384,
        "radial_dim": 192,
        "num_shells": 48,
        "num_shortcut_tracts": 120,
        "num_heads": 6,
        "top_k_tracts": 60,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_outward_only_topology": True,
        "prohibit_adjacent_outward": True,
        "outward_skip_min_delta": 2,
        "shell_dims": (
            (384,) * 8
            + (768,) * 8
            + (1536,) * 16
            + (2560,) * 16
        ),
    },
    "doty_test": {
        "vocab_size": 2048,
        "surface_dim": 128,
        "radial_dim": 64,
        "num_shells": 8,
        "num_shortcut_tracts": 8,
        "num_heads": 4,
        "max_phase_steps": 128,
        "thinking_cycles": 2,
        "phase_scale": 2.0,
        "top_k_tracts": 4,
        "visual_dim": 128,
        "use_outward_only_topology": True,
        "prohibit_adjacent_outward": True,
        "outward_skip_min_delta": 2,
    },
    "v5_micro": {
        "surface_dim": 2560,
        "radial_dim": 1536,
        "num_shells": 8,
        "num_shortcut_tracts": 20,
        "num_heads": 20,
        "top_k_tracts": 10,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": False,
        "use_deliberation_probe": False,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "v5_2_small": {
        "surface_dim": 2560,
        "radial_dim": 1536,
        "num_shells": 16,
        "num_shortcut_tracts": 40,
        "num_heads": 20,
        "top_k_tracts": 16,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
    },
    "v5_medium": {
        "surface_dim": 2560,
        "radial_dim": 1536,
        "num_shells": 32,
        "num_shortcut_tracts": 96,
        "num_heads": 20,
        "top_k_tracts": 24,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
    },
    "v5_full": {
        "surface_dim": 2560,
        "radial_dim": 1536,
        "num_shells": 48,
        "num_shortcut_tracts": 192,
        "num_heads": 20,
        "top_k_tracts": 48,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
    },
    "v5_small": {
        "surface_dim": 640,
        "radial_dim": 256,
        "num_shells": 16,
        "num_shortcut_tracts": 40,
        "num_heads": 8,
        "top_k_tracts": 16,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": False,
        "use_deliberation_probe": False,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
        "use_outward_only_topology": False,
    },
    "tpu_v5e_1": {
        "surface_dim": 640,
        "radial_dim": 256,
        "num_shells": 16,
        "num_shortcut_tracts": 40,
        "num_heads": 8,
        "top_k_tracts": 16,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": False,
        "use_deliberation_probe": False,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "tpu_v6e_1": {
        "surface_dim": 640,
        "radial_dim": 256,
        "num_shells": 16,
        "num_shortcut_tracts": 40,
        "num_heads": 8,
        "top_k_tracts": 16,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": False,
        "use_deliberation_probe": False,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "tpu_v6e": {
        "surface_dim": 640,
        "radial_dim": 256,
        "num_shells": 16,
        "num_shortcut_tracts": 40,
        "num_heads": 8,
        "top_k_tracts": 16,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": False,
        "use_deliberation_probe": False,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "v5_compact": {
        "surface_dim": 768,
        "radial_dim": 512,
        "num_shells": 32,
        "num_shortcut_tracts": 96,
        "num_heads": 8,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
    },
    "v5_base": {
        "surface_dim": 1024,
        "radial_dim": 768,
        "num_shells": 48,
        "num_shortcut_tracts": 160,
        "num_heads": 16,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
    },
    "v5_large": {
        "surface_dim": 2560,
        "radial_dim": 1536,
        "num_shells": 48,
        "num_shortcut_tracts": 192,
        "num_heads": 20,
        "top_k_tracts": 48,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
    },
    "v5_test": {
        "vocab_size": 2048,
        "surface_dim": 128,
        "radial_dim": 64,
        "num_shells": 8,
        "num_shortcut_tracts": 8,
        "num_heads": 4,
        "max_phase_steps": 128,
        "thinking_cycles": 2,
        "phase_scale": 2.0,
        "top_k_tracts": 4,
        "visual_dim": 128,
        "use_outward_only_topology": False,
    },
}


# Doty v0.1 canonical symbols & compatibility aliases
ModelConfigV5 = DotyConfig
PRESETS_V5 = DOTY_PRESETS
