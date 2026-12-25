<h1 align="center">AISimulate Multi-Accelerator</h1>

<p align="center">
  <strong>面向国产多加速卡的轻量化 LLM 推理性能仿真与 PD 分离拓扑选型套件</strong>
</p>

<p align="center">
  昇腾 910C（最高 64 Die）&nbsp;·&nbsp; 沐曦 C550 &nbsp;·&nbsp; 原生 Rust <code>AnchorTimingProvider</code> (AISimulate v0.16) &nbsp;·&nbsp; SGLang 调度回放 &nbsp;·&nbsp; SHA256 严格盲测
</p>

<p align="center">
  <a href="#核心实证结果">核心结果</a> &nbsp;·&nbsp;
  <a href="#架构与核心创新">架构设计</a> &nbsp;·&nbsp;
  <a href="#64-die-拓扑选型案例">64-Die 选型案例</a> &nbsp;·&nbsp;
  <a href="#上游社区贡献">上游 PR</a> &nbsp;·&nbsp;
  <a href="#快速复现">快速复现</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

---

本项目基于 [NVIDIA Dynamo / AISimulate (`v0.16`)](https://github.com/ai-dynamo/aisim) 扩展，解决传统算子级仿真在国产异构集群上**适配周期长（4–5 天）、跨拓扑/PD 分离难以泛化**的痛点。通过将 **Rust `SglangCore` 离散事件调度仿真** 与自研原生 **`AnchorTimingProvider` 动态估时器** 及 **$\alpha$–$\beta$ 异构 KV 交接模型** 解耦，仅需 **8–30 分钟单机/双机短标定**，即可在纯 CPU 侧筛选同构与异构 `TP × DP/DPA × xP yD` 部署拓扑，已在 **昇腾 910C（最高 64 Die）** 与 **沐曦 C550** 上完成跨 5 类模型架构的真机盲测闭环。

<table>
  <tr>
    <td align="center" width="25%"><h2>5.9%–10.5%</h2>吞吐预测 MAPE<br/><sub>覆盖 5 类架构 · 双国产平台</sub></td>
    <td align="center" width="25%"><h2>96.2%</h2>64-Die 排序准确率<br/><sub>25/26（&gt;5% 差异）· Intern-S1 W8A8</sub></td>
    <td align="center" width="25%"><h2>8–30 分钟</h2>零复用短标定<br/><sub>对比传统逐算子建表 4–5 天</sub></td>
    <td align="center" width="25%"><h2>3 Merged + 1 PR</h2>上游 <code>ai-dynamo/aisim</code><br/><sub>#928 · #785 · #736 · #1329</sub></td>
  </tr>
</table>

<p align="center">
  <img src="./assets/architecture.svg" alt="AISimulate Multi-Accelerator 架构图" width="100%"/>
</p>

---

## 核心实证结果

所有盲测均严格遵循 **1–2 机短标定 → SHA256 事前冻结预测 → 多机真机 SGLang 揭盲** 口径，原始冻结误差与补探针/架构修复复核结果分列展示、不剔除异常点。

<p align="center">
  <img src="./assets/blind_test_accuracy.svg" alt="多加速卡盲测精度与 64-Die 拓扑排序" width="100%"/>
</p>

| 硬件平台 | 验证模型与架构 | 规模与拓扑 | 吞吐 MAPE | TPOT MAPE | 口径与核心亮点 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **昇腾 910C** | **Qwen3-235B-A22B**（`BF16`, 438 GB MoE） | **64 Die**（`3P1D TP16` + 异构 `TP16/DP4`） | **`5.92%`** *(`3P1D`)*<br/>`49.85% → 15.91%` *(DPA4)* | `10.9%`<br/>*(Load A `-1.5%`)* | 单机 `TP16` 外推 64 Die；新增原生 `dp_decode_shared_moe` 后异构 Load A/C 误差由 `+48.7%/+59.3%` 收敛至 **`+5.3%/+4.0%`** |
| **昇腾 910C** | **Intern-S1**（`BF16`, MoE） | **32–64 Die**（5 种 P/D 与 TP/DP 布局） | **`6.84%`** | **`2.59%`** | 统一版 `aisim v0.16` 原生 Rust 引擎回归（独立 Python 原型 `4.47%`） |
| **昇腾 910C** | **Qwen3-32B**（`BF16`, 纯 Dense） | 4–12 Die（`3 拓扑 × 3 负载 = 9 点`） | **`6.91%`** *(8/9 点)*<br/>`11.75%` *(全 9 点)* | `3.6%` *(`1P3D`)* | 未见负载 Load C（`8K/512 C=24`）MAPE 仅 **`4.20%`** 且排序 **3/3 (100%) 全中**；全量两两排序 **8/9** |
| **昇腾 910C** | **Intern-S1-W8A8**（`241B W8A8`, MoE） | **64 Die**（`5 拓扑 × 3 负载 = 15 点`） | `37.15% →` **`10.41%`**<br/>*(中位 `7.72%`)* | `20.01% →` **`11.67%`** | 冻结盲测精准命中未见 Load C 冠军；补 15 分钟 `TP16`+`DPA2` 短探针后显著差异排序达 **25/26 (`96.2%`)** |
| **昇腾 910C** | **Qwen3.5-122B**（`W8A8`, 混合 GDN-MoE） | 8–32 Die（热态异构 `TP+DP`） | **`10.48%`** | ~`5%` | 热态零复用盲测（Load C 异构 `+6.0%–+7.7%`，TPOT `-2.7%`） |
| **沐曦 C550** | **Qwen3-32B**（`BF16`, Dense, RDMA） | 8 卡（`4 拓扑 × 2 负载 = 8 点`） | **`8.94%`** | ~`7%` | 2–4 卡采 8 分 39 秒外推 8 卡；**7/8 点误差在 `+1.6%–+9.4%`**（异构 `TP4+TP2/DP2`：`+2.5%` / `+8.3%`） |

> **早期算子级校准沉淀（910C GLM-5.2 744B &amp; Qwen3.5-397B）**：切换轻量化路线前，算子级校准将 **GLM-5.2** 吞吐误差由 `+53.4%` 降至 `+8.6%`，**Qwen3.5-397B** 由 `+42–49%` 降至 `+1.9–4.3%`。完整逐点对照与 SHA256 哈希见 [`docs/blind-test-results.md`](docs/blind-test-results.md)。

---

## 架构与核心创新

1. **极简短探针标定（8–30 分钟，仅占 1–2 机）**：仅采集单机 Prefill 长度曲线、纯 Decode 并发/上下文斜率、跨 TP/DPA 同步短探针与最小 `1P1D` 传输标量 $(\alpha, BW_{\text{eff}})$，彻底告别逐模型逐算子建表。
2. **原生 Rust `AnchorTimingProvider`（`patches/0002` + `patches/0003`）**：
   - 通过 `timing.type = "anchor"` 原生接入 `SglangCore` 调度循环，完整保留排队、Chunked Prefill 拼批与 KV 显存上限约束；
   - 支持动态 `B(t)` Decode 步长、上下文 KV 读取斜率、实测 TP 缩放指数，以及 **`dp_decode_shared_moe`**（精确区分 DP-Attention 分 rank KV 读取与节点级共享 MoE FFN 计算）。
3. **异构 PD KV 交接建模（`patches/0001` · 上游 PR `#1329`）**：引入 `fixed_overhead_ms` 与 `write_amplification`，刻画跨 TP/DPA 拓扑的 KV 复制放大与传输耗时。

---

## 64-Die 拓扑选型案例

**场景**：在 **4 机 64 Die 昇腾 910C** 上部署 **Intern-S1-W8A8 (241B)**，面对未见高并发负载 **Load C (`8K/512, C=32`)**，真机运行前冻结预测：

| 64-Die 候选拓扑 | 类型 | 预测吞吐 (tok/s) | 实测吞吐 (tok/s) | 实测 TPOT (ms) | 结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`4P(TP8) + 2D(TP16/DPA4)`** | **跨 TP + DPA4 双重异构** | **`805.1`** | **`623.6`** | `38.8` | **预测与真机一致第一（领先同构 +45%–48%）** |
| `2P(TP16) + 4D(TP8)` | 反向跨 TP | `704.7` | `585.4` | **`34.5`** | 实测 TPOT 最优（规避 TP16 跨片 AllReduce） |
| `2P(TP16) + 2D(TP16/DPA2)` | 共享 MoE DPA2 | `718.3` | `496.4` | `40.4` | 实测定位 94 层 DPA 同步净增 `+11.15 ms/步` |
| `3P1D (TP16)` | 同构基线 | `472.6` | `430.8` | `51.0` | 基线 |
| `1P3D (TP16)` | 同构基线 | `566.8` | `422.2` | `37.3` | 基线 |

以 20 个多机候选（每个 30 分钟）筛至 Top-3 真机复核估算，串行选型时间由 **~10 小时降至 ~2 小时（节省约 79%）**，减少 **85%** 全规模占卡压测。

---

## 上游社区贡献

| PR | 状态 | 贡献内容 |
| :--- | :---: | :--- |
| [`ai-dynamo/aisim#928`](https://github.com/ai-dynamo/aisim/pull/928) | **Merged** | 补齐 SGLang 串行回放 CPU 批选择建模 |
| [`ai-dynamo/aisim#785`](https://github.com/ai-dynamo/aisim/pull/785) | **Merged** | Sweeper 新增 SGLang Chunked Prefill 尺寸搜索 |
| [`ai-dynamo/aisim#736`](https://github.com/ai-dynamo/aisim/pull/736) | **Merged** | 修复监督搜索阶段大校准检查点丢失问题 |
| [`ai-dynamo/aisim#1329`](https://github.com/ai-dynamo/aisim/pull/1329) | **Open** | PD KV 交接新增 `fixed_overhead_ms` 与 `write_amplification` 建模 |

---

## 快速复现

详见英文版 [`README.md#quick-start`](README.md#quick-start) 及方法论文档 [`docs/methodology.md`](docs/methodology.md)。
