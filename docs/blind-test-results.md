# Hardware Blind-Test Validation Details & SHA256 Provenance

All frozen JSON artifacts and measured results referenced below are stored under [`benchmarks/`](../benchmarks/).

---

## 1. SHA256 Frozen Prediction Manifest

| Benchmark Suite | Hardware | Frozen Artifact | SHA256 |
| :--- | :--- | :--- | :--- |
| **Intern-S1-W8A8 (64 Dies, 15 pts)** | Ascend 910C | [`benchmarks/ascend910c_intern_s1_w8a8_64die/frozen_is1w8_aisim_anchor.json`](../benchmarks/ascend910c_intern_s1_w8a8_64die/frozen_is1w8_aisim_anchor.json) | `20a0d3a0e6a26ba59f1746c7388a5182a399592a8b0f6ff760e75dc82f5b611a` |
| **Qwen3-235B-A22B (64 Dies, 438 GB)** | Ascend 910C | [`benchmarks/ascend910c_qwen3_235b_64die/frozen_q235b_aisim_anchor.json`](../benchmarks/ascend910c_qwen3_235b_64die/frozen_q235b_aisim_anchor.json) | `393c2669ee832651e38492c5c4e48b88e8e6a1d8c06131619d138a4652c6f2a0` |
| **Qwen3-32B (BF16 Dense, 9 pts)** | Ascend 910C | [`benchmarks/ascend910c_qwen3_32b/frozen_q32b_aisim_anchor.json`](../benchmarks/ascend910c_qwen3_32b/frozen_q32b_aisim_anchor.json) | `3cc3a9d0e40def8de0647e2a1028d12a4daa3ae6fd6aeea5e0b3b669b935cde8` |
| **Qwen3.5-122B-A10B (W8A8 Hybrid)** | Ascend 910C | [`benchmarks/ascend910c_qwen35_122b/frozen_32die_hetero_3p1d.json`](../benchmarks/ascend910c_qwen35_122b/frozen_32die_hetero_3p1d.json) | `5d74bf2ce30c7ec0...531b84345a` |

---

## 2. 64-Die `Qwen3-235B-A22B` (438 GB BF16 MoE, Ascend 910C)

Calibrated solely from a single-node `TP16` anchor (`12862`) + cross-model SDMA transfer baseline, then extrapolated to 4-node 64-Die deployments:

### Homogeneous `3P1D (TP16)` — Strict Frozen (`5.92%` MAPE)

| Workload | Frozen Pred (tok/s) | Measured (tok/s) | Error | Pred / Meas TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Load A (`4K/1K C=16`) | `405.70` | `397.22` | **`+2.1%`** | `37.72 / 38.31` (`-1.5%`) |
| Load B (`12K/128 C=16`) | `206.85` | `191.23` | **`+8.2%`** | `32.04 / 38.04` (`-15.8%`) |
| Load C (`8K/512 C=32`, unseen) | `464.58` | `502.02` | **`-7.5%`** | `60.06 / 52.08` (`+15.3%`) |

### Heterogeneous `3P(TP16) + 1D(TP16/DP4)` — Shared-MoE Fix Verification

Treating `TP16/DP4` as 4 independent DP replicas caused `+48.7% / +59.3%` error on Load A/C. Enabling native `dp_decode_shared_moe=True` (zero re-calibration, zero regression on Intern-S1 `6.84%` MAPE):

| Workload | Old Independent-DP Pred | Shared-MoE Fix Pred | Measured | Error After Fix |
| :--- | ---: | ---: | ---: | ---: |
| Load A (`4K/1K C=16`) | `570.89` (`+48.7%`) | **`404.45`** | `383.95` | **`+5.3%`** *(TPOT `-1.2%`)* |
| Load B (`12K/128 C=16`) | `210.92` (`+41.6%`) | `206.26` | `149.00` | `+38.4%` *(short-output bootstrap wait)* |
| Load C (`8K/512 C=32`) | `764.21` (`+59.3%`) | **`498.74`** | `479.73` | **`+4.0%`** |

---

## 3. 64-Die `Intern-S1-W8A8` (241B, 94 Layers, 15 Points, Ascend 910C)

Zero-reuse calibration from single-node `TP8` (`13158`) + `1P1D TP8` SDMA probe (`13159`), evaluated across 5 topologies (`T1, T2, T4, T5, T6`) × 3 workloads (`Load A/B/C`):

| Metric | Initial Frozen (Blind `TP8→TP16` prior) | After 15-min `TP16` (`13171`) + `DPA2` (`13173`) Probes | Improvement |
| :--- | :---: | :---: | :---: |
| **15-pt Throughput MAPE / Median** | `37.15%` | **`10.41%` / `7.72%`** | **3.6× lower error** |
| **15-pt TPOT MAPE** | `20.01%` | **`11.67%`** | **1.7× lower error** |
| **All Pairwise Ranking** | `21/30 (70.0%)` | **`26/30 (86.7%)`** | Load A `9/10`, Load B `9/10` |
| **Significant-Gap (`>5%`) Ranking** | `20/26 (76.9%)` | **`25/26 (96.2%)`** | `T5` Load A `+1.0%` / C `+0.3%`; `T6` Load A `-4.2%` / C `-7.0%` |

---

## 4. `Qwen3-32B` (BF16 Dense) Across Ascend 910C & MetaX C550

### Ascend 910C (9/9 Points, Unified `aisim v0.16`)
- Overall 9-pt MAPE: **`11.75%`** (excluding 1 outlier on `2P(TP2)+1D(TP4)` Load B, **8/9 pts = `6.91%`**).
- Unseen Load C (`8K/512 C=24`): **`4.20%` MAPE** (`-0.6%`, `+8.6%`, `-3.4%`) and **3/3 (100%)** topology ranking.

### MetaX C550 (8×64 GB, SGLang + Mooncake RDMA, 8 Points)
- Calibrated on 2–4 GPUs in **8 min 39 s**, extrapolated to 8-GPU `1P3D`, `2P2D`, `3P1D`, and heterogeneous `1P(TP4)+1D(TP2/DP2)`:
- **8-pt MAPE = `8.94%`**; 7/8 points fall within **`+1.6% – +9.4%`** (heterogeneous `TP4+TP2/DP2`: `+8.3%` on `4K/1K`, `+2.5%` on `8K/256`); the single `+25.7%` point is `3P1D` saturating a single `mlx5_0` NIC on the D node.
