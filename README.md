<h1 align="center">AISimulate Multi-Accelerator</h1>

<p align="center">
  <strong>Lightweight Cross-Hardware LLM Serving Performance Simulation &amp; Disaggregated PD Topology Optimization</strong>
</p>

<p align="center">
  Ascend 910C (up to 64 Dies) &nbsp;·&nbsp; MetaX C550 &nbsp;·&nbsp; Native Rust <code>AnchorTimingProvider</code> (AISimulate v0.16) &nbsp;·&nbsp; SGLang Replay &nbsp;·&nbsp; SHA256-Frozen Blind Tests
</p>

<p align="center">
  <a href="#key-results">Key Results</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#64-die-topology-selection-case-study">64-Die Case Study</a> &nbsp;·&nbsp;
  <a href="#upstream-contributions">Upstream PRs</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

An engineering extension and hardware-validated benchmark suite built on [NVIDIA Dynamo / AISimulate (`v0.16`)](https://github.com/ai-dynamo/aisim). Instead of building fragile per-model operator lookup tables that take days of multi-node profiling, this work decouples **Rust discrete-event SGLang scheduling (`SglangCore`)** from a native **`AnchorTimingProvider`** and an **$\alpha$–$\beta$ disaggregated KV handoff model**—enabling **8–30 minute single-node calibration** and pure-CPU screening of homogeneous and heterogeneous `TP × DP/DPA × xP yD` deployments across **Ascend 910C** and **MetaX C550**.

<table>
  <tr>
    <td align="center" width="25%"><h2>5.9%–10.5%</h2>Throughput MAPE<br/><sub>5 architectures · 2 accelerators</sub></td>
    <td align="center" width="25%"><h2>96.2%</h2>64-Die Ranking Accuracy<br/><sub>25/26 (&gt;5% gap) · Intern-S1 W8A8</sub></td>
    <td align="center" width="25%"><h2>8–30 min</h2>Zero-Reuse Calibration<br/><sub>Down from 4–5 days operator tables</sub></td>
    <td align="center" width="25%"><h2>3 Merged + 1 PR</h2>Upstream <code>ai-dynamo/aisim</code><br/><sub>#928 · #785 · #736 · #1329</sub></td>
  </tr>
</table>

<p align="center">
  <img src="./assets/architecture.svg" alt="AISimulate Multi-Accelerator Architecture" width="100%"/>
</p>

---

## Key Results

All blind tests follow a strict **calibrate on 1–2 nodes → SHA256-freeze predictions → unblind on live multi-node SGLang clusters** protocol. Both raw frozen accuracy and post-probe / mechanism-fix verification are reported transparently without dropping outliers.

<p align="center">
  <img src="./assets/blind_test_accuracy.svg" alt="Multi-Accelerator Blind-Test MAPE and 64-Die Ranking" width="100%"/>
</p>

| Accelerator | Model &amp; Architecture | Scale &amp; Topologies | Throughput MAPE | TPOT MAPE | Audit Protocol &amp; Highlights |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Ascend 910C** | **Qwen3-235B-A22B** (`BF16`, 438 GB MoE) | **64 Dies** (`3P1D TP16` + hetero `TP16/DP4`) | **`5.92%`** *(3P1D)*<br/>`49.85% → 15.91%` *(DPA4)* | `10.9%`<br/>*(Load A `-1.5%`)* | Single-node `TP16` extrapolated to 64 Dies; adding native `dp_decode_shared_moe` cut Load A/C error from `+48.7%/+59.3%` to **`+5.3%/+4.0%`** |
| **Ascend 910C** | **Intern-S1** (`BF16`, MoE) | **32–64 Dies** (5 P/D &amp; TP/DP layouts) | **`6.84%`** | **`2.59%`** | Unified `aisim v0.16` native Rust engine regression (`4.47%` in standalone prototype) |
| **Ascend 910C** | **Qwen3-32B** (`BF16`, Dense) | 4–12 Dies (`3 topos × 3 loads = 9 pts`) | **`6.91%`** *(8/9 pts)*<br/>`11.75%` *(all 9)* | `3.6%` *(1P3D)* | Unseen Load C (`8K/512 C=24`): **`4.20%` MAPE**, **3/3 (100%)** ranking, **8/9** overall pairwise ranking |
| **Ascend 910C** | **Intern-S1-W8A8** (`241B W8A8`, MoE) | **64 Dies** (`5 topos × 3 loads = 15 pts`) | `37.15% →` **`10.41%`**<br/>*(median `7.72%`)* | `20.01% →` **`11.67%`** | Blind frozen run nailed unseen Load C #1 winner; adding 15-min `TP16`+`DPA2` short probes hit **25/26 (`96.2%`)** significant-gap ranking |
| **Ascend 910C** | **Qwen3.5-122B** (`W8A8`, Hybrid GDN-MoE) | 8–32 Dies (warmed hetero `TP+DP`) | **`10.48%`** | ~`5%` | Warmed-JIT zero-reuse blind test (Load C hetero `+6.0%–+7.7%`, TPOT `-2.7%`) |
| **MetaX C550** | **Qwen3-32B** (`BF16`, Dense, RDMA) | 8 GPUs (`4 topos × 2 loads = 8 pts`) | **`8.94%`** | ~`7%` | 8m39s calibration on 2–4 GPUs; **7/8 points in `+1.6%–+9.4%`** (hetero `TP4+TP2/DP2`: `+2.5%` / `+8.3%`) |

> **Earlier operator-level calibration (GLM-5.2 744B &amp; Qwen3.5-397B on 910C)**: Before shifting to the lightweight `AnchorTimingProvider`, operator-level calibration reduced throughput prediction error on **GLM-5.2** (`+53.4% → +8.6%`) and **Qwen3.5-397B** (`+42–49% → +1.9–4.3%`). Full details and per-point SHA256 tables are in [`docs/blind-test-results.md`](docs/blind-test-results.md).

---

## Architecture

Traditional operator-table simulators require re-profiling hundreds of shapes whenever switching models, quantization formats, or accelerators (4–5 days / ≥65 accelerator-hours). This repository introduces a three-layer decoupled design integrated natively into **AISimulate v0.16**:

1. **Minimal Hardware Anchors (`8–30 min`, 1–2 nodes)**: Measure only end-to-end Prefill lengths (`4K/8K/14K`), pure Decode concurrency/context curves (`B=1/8/16`), empirical cross-TP & DPA sync probes (`~30s`), and a minimal `1P1D` KV transfer probe `(fixed_overhead_ms, BW_eff)`.
2. **Native Rust `AnchorTimingProvider` (`patches/0002` + `patches/0003`)**:
   - Plugs directly into `SglangCore` via `timing.type = "anchor"` without bypassing SGLang's admission queue, Chunked Prefill batching, or KV pool limits.
   - Models dynamic per-step batch size `B(t)`, context-length KV read cost, empirical TP scaling exponents, and **`dp_decode_shared_moe`**—separating per-rank Attention/KV cost from node-wide AllGathered MoE FFN execution under `--enable-dp-attention`.
3. **Disaggregated KV Handoff (`patches/0001` · Upstream PR `#1329`)**:
   - Extends P→D transfer timing with `fixed_overhead_ms` ($\alpha$) and `write_amplification` for heterogeneous `TP_P → TP_D / DPA` KV replication.

See [`docs/methodology.md`](docs/methodology.md) for equations, calibration SOP, and known boundaries (large-EP All-to-All skew & multi-P to single-D NIC fan-in).

---

## 64-Die Topology Selection Case Study

**Scenario**: Deploy **Intern-S1-W8A8 (241B, 94 layers)** on **4 nodes (64 Ascend 910C Dies)** under unseen high-concurrency workload **Load C (`8K input / 512 output, C=32`)**. Predictions were SHA256-frozen before running any 64-Die job:

| 64-Die Topology | Category | Predicted (tok/s) | Measured (tok/s) | Measured TPOT (ms) | Outcome |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`4P(TP8) + 2D(TP16/DPA4)`** | **Cross-TP + DPA4** | **`805.1`** | **`623.6`** | `38.8` | **#1 Winner predicted &amp; verified (+45%–48% vs homo)** |
| `2P(TP16) + 4D(TP8)` | Reverse Cross-TP | `704.7` | `585.4` | **`34.5`** | Lowest TPOT; pure-copy `TP8` beats `TP16` inter-chip AllReduce |
| `2P(TP16) + 2D(TP16/DPA2)` | Shared-MoE DPA2 | `718.3` | `496.4` | `40.4` | Quantified `+11.15 ms/step` 94-layer DPA sync cost |
| `3P1D (TP16)` | Homogeneous | `472.6` | `430.8` | `51.0` | Baseline |
| `1P3D (TP16)` | Homogeneous | `566.8` | `422.2` | `37.3` | Baseline |

**Estimated screening impact**: Screening 20 multi-node deployment candidates (30 min each) down to Top-3 hardware validation cuts serial tuning time from **~10 h → ~2 h (−79%)** and avoids **85%** of full-scale cluster sweeps.

---

## Upstream Contributions

All core scheduling and KV-handoff improvements were contributed upstream to [`ai-dynamo/aisim`](https://github.com/ai-dynamo/aisim):

| PR | Status | Contribution |
| :--- | :---: | :--- |
| [`ai-dynamo/aisim#928`](https://github.com/ai-dynamo/aisim/pull/928) | **Merged** | Model serial SGLang CPU batch selection in replay |
| [`ai-dynamo/aisim#785`](https://github.com/ai-dynamo/aisim/pull/785) | **Merged** | Add SGLang Chunked Prefill size search in Sweeper |
| [`ai-dynamo/aisim#736`](https://github.com/ai-dynamo/aisim/pull/736) | **Merged** | Retain large calibration checkpoints during supervised search |
| [`ai-dynamo/aisim#1329`](https://github.com/ai-dynamo/aisim/pull/1329) | **Open** | Add `fixed_overhead_ms` and `write_amplification` to disaggregated KV handoff timing |

---

## Repository Structure

```text
├── README.md                              # English overview (this file)
├── README.zh-CN.md                        # 简体中文版主页
├── assets/
│   ├── architecture.svg                   # Three-layer decoupled architecture diagram
│   └── blind_test_accuracy.svg            # Multi-accelerator MAPE & 64-Die ranking chart
├── patches/                               # Clean patches on top of ai-dynamo/aisim v0.16.0 (ceb9021)
│   ├── 0001-feat-handoff-fixed-overhead-and-write-amplification.patch
│   ├── 0002-feat-timing-native-anchor-timing-provider.patch
│   └── 0003-feat-timing-shared-moe-dp-attention-decode.patch
├── scripts/
│   ├── general_pd_sim.py                  # Standalone lightweight PD discrete-event simulator
│   └── run_anchor_aisim_regression.py     # Native AISimulate v0.16 AnchorTimingProvider regression runner
├── benchmarks/                            # SHA256-frozen predictions, measured JSONs & topology specs
│   ├── ascend910c_intern_s1_w8a8_64die/   # 64-Die 15-pt cross-TP & DPA blind test
│   ├── ascend910c_qwen3_235b_64die/       # 64-Die 438 GB MoE blind test & shared-MoE fix
│   ├── ascend910c_qwen3_32b/              # 9/9 Dense blind test (unseen Load C 4.20% MAPE)
│   ├── ascend910c_qwen35_122b/            # Hybrid GDN-MoE dual-engine blind test
│   └── metax_c550_qwen3_32b/              # 8-GPU MetaX C550 RDMA blind test
└── docs/
    ├── methodology.md                     # AnchorTimingProvider formulation, shared-MoE DPA & SOP
    └── blind-test-results.md              # Full per-point tables, SHA256 hashes & known boundaries
```

---

## Quick Start

### 1. Apply Native `AnchorTimingProvider` Patches to Upstream `aisim v0.16.0`

```bash
git clone https://github.com/ai-dynamo/aisim.git
cd aisim && git checkout ceb9021

git apply /path/to/aisimulate-multi-accelerator/patches/0001-feat-handoff-fixed-overhead-and-write-amplification.patch
git apply /path/to/aisimulate-multi-accelerator/patches/0002-feat-timing-native-anchor-timing-provider.patch
git apply /path/to/aisimulate-multi-accelerator/patches/0003-feat-timing-shared-moe-dp-attention-decode.patch

# Build Rust + Python extension (maturin / uv)
uv sync && uv run maturin develop --release
```

### 2. Run Anchor Timing Regression or Standalone PD Simulation

```bash
# Run native AISimulate v0.16 AnchorTimingProvider regression
python scripts/run_anchor_aisim_regression.py

# Or run the zero-dependency Python PD simulator on C550 / 910C presets
python scripts/general_pd_sim.py --help
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Built on top of [NVIDIA Dynamo / AISimulate](https://github.com/ai-dynamo/aisim).
