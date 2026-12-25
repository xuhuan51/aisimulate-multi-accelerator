# Methodology: Lightweight Anchor-Based Multi-Accelerator Simulation

## 1. Motivation

Operator-table simulators (e.g., per-kernel lookup tables for GEMM, Attention, MoE, and collectives) achieve strong accuracy once calibrated on a fixed hardware/model pair, but porting a new model or accelerator typically requires **4–5 days and ≥65 accelerator-hours** of operator collection and residual tuning.

Our approach keeps AISimulate v0.16's **Rust `SglangCore` discrete-event scheduler** intact while replacing per-operator lookup tables with a lightweight, physically grounded **`AnchorTimingProvider`** (`timing.type = "anchor"`).

---

## 2. Timing & Handoff Formulation

### 2.1 Dynamic Decode Step (`B(t)` & Context-Aware)

For an active batch of $B$ decode requests with mean context length $L_{\text{ctx}}$ (in 1K tokens) at tensor-parallel width $\text{TP}$ relative to calibrated reference width $\text{TP}_{\text{ref}}$:

$$
T_{\text{decode}}(B, L_{\text{ctx}}, \text{TP}) = \left(T_{b1} + (B - 1)\cdot s_{\text{batch}} + B \cdot L_{\text{ctx}} \cdot s_{\text{kv}}\right) \cdot \left(\frac{\text{TP}_{\text{ref}}}{\text{TP}}\right)^{\gamma_d}
$$

- $T_{b1}$: single-request decode latency at reference context;
- $s_{\text{batch}}$: marginal latency per additional concurrent decode request;
- $s_{\text{kv}}$: KV-cache read latency per 1K context tokens per active request;
- $\gamma_d$: empirical decode TP scaling exponent (Dense models typically `~0.60–0.65`; MoE models `~0.35`; cross-chip W8A8 on 910C can approach `~0.02` when inter-chip AllReduce offsets HBM bandwidth gain).

### 2.2 Shared-MoE DP-Attention Decode (`dp_decode_shared_moe`)

Under SGLang's `--enable-dp-attention` on large MoE models (e.g., Qwen3-235B, Intern-S1), Attention/KV is sharded across $D$ DP ranks (`B_r` requests per rank), while MoE FFN layers AllGather all $B_{\text{total}} = \sum_{r=1}^D B_r$ tokens across the shared device group (`effective_tp = target_tp * D`):

- **Shared FFN/MoE cost**: priced at $B_{\text{total}}$ across `effective_tp`;
- **Per-rank Attention KV read**: priced per rank $r$ at `target_tp` (taking the slowest rank);
- **Lockstep synchronization overhead**: `+ dp_attn_sync_ms` per step (scales with layer depth: `~2 ms` on 48–64L models, `~7–11 ms` on 94L MoE).

Implemented natively in `patches/0003-feat-timing-shared-moe-dp-attention-decode.patch` (backward-compatible default `false`).

### 2.3 Disaggregated P→D KV Handoff (`PR #1329`)

$$
T_{\text{kv}} = \alpha_{\text{fixed}} + \frac{\text{KV\_bytes} \times w_{\text{amp}}}{\text{BW}_{\text{eff}}}
$$

- $\alpha_{\text{fixed}}$ (`fixed_overhead_ms`): per-request transport handshake / bootstrap overhead;
- $w_{\text{amp}}$ (`write_amplification`): analytical write amplification when `TP_P != TP_D` or KV heads are replicated across target ranks;
- $\text{BW}_{\text{eff}}$: effective node/interconnect transfer bandwidth (SDMA on Ascend 910C, RDMA/Mooncake on MetaX C550).

---

## 3. Standard Calibration SOP (<15–30 min, 1–2 Nodes)

To avoid blind power-law extrapolation across hardware boundaries (such as 910C 8-Die intra-chip vs 16-Die inter-chip HCCL), follow this 3-probe SOP:

1. **Primary Single-Node Anchor**: Measure warmed Prefill (`4K`, `8K`, `14K`) and pure Decode (`B=1, 8, 16` at both `512` and `4K` context), plus available KV blocks (and Mamba/GDN state slots for hybrid models). *Always pre-warm ≥3 requests per target input length on Triton/Ascend backends to eliminate cold JIT compilation spikes.*
2. **Cross-TP & DPA Short Probes** *(when search space spans multiple TP widths or DPA)*:
   - Run one short target-TP probe (`8K` Prefill + `B=1` Decode) to fit real `prefill_tp_exp` and `decode_tp_exp`;
   - Run one 30-second `DPA2` `B=1` probe to measure layer-depth `dp_attn_sync_ms`.
3. **Minimal `1P1D` Transfer Probe**: Measure `kv_transfer_latency_ms` on one `1P1D` pair to solve $(\alpha_{\text{fixed}}, \text{BW}_{\text{eff}})$; reusable across models sharing the exact same container image and transfer stack.

---

## 4. Known Boundaries & Honest Scope

- **Best suited for**: Pre-deployment topology screening (narrowing 20–60 candidate `TP × DP/DPA × xP yD` configurations to Top-2/Top-3 for final hardware verification).
- **Not yet closed**:
  - Large Expert Parallelism (`EP16/EP32`) All-to-All communication primitives and router-logit load skew (`AnchorTimingConfig` reserves `ep_size`, `ep_all2all_ms`, `ep_skew` hooks for future calibration);
  - Multi-Prefill to single-Decode receiver-side NIC fan-in contention (observed as `+25.7%` optimistic error on MetaX C550 `3P1D` saturating a single `mlx5_0` NIC).
