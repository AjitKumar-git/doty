# Spectral H-Net Tokenizer — SDC v0.1 (Rectified Specification)

## 1. Core Architectural Hypothesis

Replace the static 32,000-token BPE vocabulary in CerebroSpheroid with a **learned, causal, spectrally informed byte-to-chunk encoder (Spectral Dynamic Chunking, SDC)** trained end-to-end on the fly, while allowing the Spheroid core to deliberate at compressed chunk resolution and preserving a 272-way byte-level autoregressive output head.

> **Research Claim**: CerebroSpheroid can learn its own hierarchical temporal segmentation, allocate computational depth to completed information-bearing chunks, and preserve fine-grained local information through a causal byte pathway.

---

## 2. Frozen Specification (SDC v0.1)

| Component | Specification |
| :--- | :--- |
| **Input** | UTF-8 byte stream (`0..255`) + 16 atomic protocol control tokens (`256..271`) |
| **Vocabulary** | $V = 272$ (tied input embedding & byte motor head) |
| **Local Encoder** | Causal Conv1D ($k = 3$, left-padded) + SwiGLU residual + RMSNorm |
| **Spectral Features** | Feature-axis orthonormal DCT-II (`create_dct_matrix_jax(D)`), 3-band split ($D/4, D/2, D/4$), used as learned transition signals |
| **Boundary Gate** | Lightweight linear gate $p_t = \sigma(W_b u_t + \gamma)$ over $[d_t^L, \tilde{f}_t^H, d_t^{\text{local}}, q_t^{\text{trans}}, e_t]$ |
| **Segmentation** | Start-of-chunk indicator $b_t^{\text{hard}} = \mathbb{I}(p_t \ge \tau)$ with $b_0 = 1$, STE surrogate $b_t = b_t^{\text{hard}} + p_t - \operatorname{sg}(p_t)$ |
| **Chunk Indexing** | $c_t = \sum_{i=0}^{t} b_i^{\text{hard}} - 1$, $\mathcal{I}_m = \{t : c_t = m\}$, $M = \sum_t b_t^{\text{hard}}$ |
| **Pooling** | Mean pooling baseline (Variant A); feature-axis spectral band pooling as ablation (Variant B) |
| **Chunk Buffer** | Static XLA shape $[B, M_{\max}, D]$ with $M_{\max} = L$ (safe prototype bound) and explicit overflow detection |
| **Chunk Core** | Causal Spheroid core ($K$ unlocked shells) with `chunk_mask` and causal chunk mixing |
| **Decoder** | Previous completed chunk state $u_t = \tilde{z}_{c_t - 1}$ ($0$ if $c_t = 0$) + causal local state $r_t = h_t$ |
| **Refractory Trace** | Byte-level `refractory_trace` **removed** (incompatible with 272-way byte emissions) |
| **Target Compression** | Discrete integer targets $N_{\text{target}} \in \{2, 4, 6, 8\}$ ($\rho_{\text{target}} = 1 / N_{\text{target}}$) |
| **Objective** | $\mathcal{L} = \mathcal{L}_{\text{byte-CE}} + \lambda_{\text{rate}}\mathcal{L}_{\text{rate}} + \lambda_{\text{aux}}\mathcal{L}_{\text{boundary}} + \lambda_{\text{SCMER}}\mathcal{L}_{\text{chunk}}$ |

---

## 3. Parameter Budget Impact

- **Tied Embedding / Head ($V = 32{,}000 \to 272$)**:
  - `v5_small` ($D = 640$): $20.48\text{M} \to 0.174\text{M}$ (**$-20.31\text{M}$ gross savings**).
  - `v5_compact` ($D = 768$): $24.58\text{M} \to 0.209\text{M}$ (**$-24.37\text{M}$ gross savings**).
- Note: Byte-level processing increases sequence length $L$, so net compute savings depend on the achieved chunk compression ratio $R = L / M$.

---

## 4. Key Mathematical Rectifications

1. **Start-of-Chunk Boundary Definition**: $b_t = 1$ iff byte $t$ *starts* a new chunk ($b_0 = 1$). Expected boundary rate for target chunk length $N_{\text{target}}$ is $\rho_{\text{target}} = 1 / N_{\text{target}}$.
2. **Parser-Level Control Token Isolation**: Literal text like `"<|tool_call|>"` is encoded as raw UTF-8 bytes unless explicitly emitted by the protocol parser as an atomic control ID (`256..271`). Control tokens force $b_t = 1$.
3. **Feature-Axis DCT Interpretation**: `create_dct_matrix_jax(D)` is a strictly causal orthonormal feature transform, not an assumed semantic frequency decomposition. High-band flux uses relative log-scaled flux $\tilde{f}_t^H = \log(1 + \|\hat{h}_t^H - \hat{h}_{t-1}^H\|_2 / (\|\hat{h}_{t-1}^H\|_2 + \epsilon))$.
4. **STE Scope**: STE propagates boundary-rate and auxiliary gradients into the gate, while hard segment assignment (`cumsum` + masked scatter) is discrete in Phase 1.
5. **Explicit Target-Rate Loss**: $\mathcal{L}_{\text{rate}} = \left(\frac{1}{L}\sum_t p_t - \frac{1}{N_{\text{target}}}\right)^2$ replaces unverified ratio losses.
6. **Strict Causality**: Decoder at step $t$ predicting $x_{t+1}$ conditions only on $h_t$ and the last *completed* chunk $\tilde{z}_{c_t - 1}$, never on the incomplete chunk $c_t$.

---

## 5. Implementation Phases & Verification

- **Phase 0**: Baseline 272-vocab byte model (`ByteSpheroid` local encoder + Spheroid core, no chunking).
- **Phase 1**: Offline SDC segmentation prototype (`src/jax/spectral_tokenizer.py`) + 10 mandatory causality/integrity tests (`tests/test_spectral_tokenizer.py`).
- **Phase 2**: Fixed-boundary baselines ($2, 4, 8$ bytes).
- **Phase 3**: Learned boundary gate + STE + $\mathcal{L}_{\text{rate}}$.
- **Phase 4**: Chunk-level causal Spheroid core + SCMER ablations.
- **Phase 5**: Causal byte decoder with previous-chunk alignment + residual bypass.
- **Phase 6**: End-to-end joint training & ablations (Experiments A–J, measured in Bits Per Byte $\text{BPB} = \mathcal{L}_{\text{byte}} / \ln 2$).
