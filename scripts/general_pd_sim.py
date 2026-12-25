"""Generalized PD Disaggregation Performance Predictor & Blind-Test Tool.

Decouples PD disaggregation modeling into three universal layers:
  1. Single-node TP/DP anchor (reuses generalized TP/DP compute & Graph scaling)
  2. Model-agnostic transport primitive (alpha_ms_per_op, bw_node_gb_s) measured
     once per hardware cluster + transfer SDK via a minimal 1P1D micro-probe
  3. Analytical topology geometry (write amplification, chunk op count, KV/state
     bytes) + coupled discrete-event P / TX / D-prealloc queueing simulation

Usage:
  python general_pd_sim.py --verify-910c
  python general_pd_sim.py --sweep-c550 --model-gb 64 --layers 64 --kv-heads 8 --head-dim 128 \\
      --t-prefill-tp2 1.8 --t-decode-b1-tp2 22.0 --alpha-ms 0.05 --bw-gb-s 25.0 \\
      --input-tokens 8192 --output-tokens 1024 --concurrency 32 --requests 64
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ModelGeometry:
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # BF16/FP16 = 2, FP8/INT8 = 1
    state_bytes_per_req: int = 0  # Non-KV recurrent state (e.g. GDN/Conv)
    logical_kv_gb_override: Optional[float] = None  # Optional exact override

    def logical_kv_gb(self, input_tokens: int) -> float:
        if self.logical_kv_gb_override is not None:
            return self.logical_kv_gb_override
        # K + V = 2 tensors per layer
        total_bytes = (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * self.dtype_bytes
            * input_tokens
        )
        return total_bytes / 1e9

    def state_gb(self) -> float:
        return self.state_bytes_per_req / 1e9


@dataclass(frozen=True)
class SingleNodeAnchor:
    """Single-node TP/DP generalization anchor (zero multi-node profiling)."""

    ref_tp: int
    ref_chunk: int
    t_prefill_ref_s: float
    t_decode_b1_ms: float
    decode_slope_ms: float = 1.6  # Added ms per extra active req/DP rank
    prefill_tp_exp: float = 0.50  # Scaling exponent across attn_tp
    decode_tp_exp: float = 0.35   # Scaling exponent when D_tp != ref_tp
    cross_node_d_ms: float = 2.0  # Extra inter-node HCCL/RDMA penalty if D spans >1 node


@dataclass(frozen=True)
class TransportPrimitive:
    """Hardware + transfer SDK primitive measured once via a minimal 1P1D probe."""

    alpha_ms_per_op: float  # Fixed software/SDK overhead per write op on slowest rank
    bw_node_gb_s: float     # Effective egress bandwidth per P host (GB/s)
    is_layer_wise_write: bool = True  # True if SDK issues per-layer writes per chunk


@dataclass(frozen=True)
class PDTopology:
    name: str
    n_p: int
    p_nodes: int
    p_attn_tp: int
    p_dp: int
    n_d: int
    d_nodes: int
    d_attn_tp: int
    d_dp: int
    chunk_size: int
    p_kv_slots: int
    d_kv_slots: int


def prefill_time_s(
    anchor: SingleNodeAnchor,
    target_attn_tp: int,
    target_chunk: int,
    input_tokens: int,
    ref_input_tokens: int,
) -> float:
    tp_factor = (anchor.ref_tp / float(target_attn_tp)) ** anchor.prefill_tp_exp
    len_factor = input_tokens / float(ref_input_tokens)
    chunk_factor = 1.0 + 0.08 * max(0.0, math.log2(anchor.ref_chunk / float(target_chunk)))
    return anchor.t_prefill_ref_s * tp_factor * len_factor * chunk_factor


def decode_tpot_ms(
    anchor: SingleNodeAnchor,
    d_attn_tp: int,
    active_per_dp: float,
    nnodes_d: int,
) -> float:
    tp_factor = (anchor.ref_tp / float(d_attn_tp)) ** anchor.decode_tp_exp
    base = anchor.t_decode_b1_ms * tp_factor + (
        anchor.cross_node_d_ms if nnodes_d > 1 else 0.0
    )
    return base + anchor.decode_slope_ms * max(0.0, active_per_dp - 1.0)


def split_tp_write_amp(p_attn_tp: int, d_attn_tp: int) -> float:
    """Analytical write amplification when P_attn_tp > D_attn_tp on split-TP path."""
    return max(1.0, p_attn_tp / float(d_attn_tp))


def fit_transport_primitive(
    *,
    tx_time_chunk_a_s: float,
    n_ops_a: int,
    tx_bytes_gb_a: float,
    tx_time_chunk_b_s: float,
    n_ops_b: int,
    tx_bytes_gb_b: float,
) -> TransportPrimitive:
    """Solve (alpha_ms_per_op, bw_node_gb_s) from two minimal 1P1D probe points.

    Probe point A and B should differ in chunk_size (changing n_ops while keeping
    payload bytes identical) OR differ in both payload and n_ops so the 2x2
    linear system is well-conditioned:
        t = (alpha_ms / 1000) * n_ops + tx_bytes_gb * (1 / bw_gb_s)
    """
    det = n_ops_a * tx_bytes_gb_b - n_ops_b * tx_bytes_gb_a
    if abs(det) < 1e-12:
        raise ValueError(
            "Probe points are collinear; vary chunk_size (n_ops) or prompt length."
        )
    alpha_s = (tx_time_chunk_a_s * tx_bytes_gb_b - tx_time_chunk_b_s * tx_bytes_gb_a) / det
    inv_bw = (n_ops_a * tx_time_chunk_b_s - n_ops_b * tx_time_chunk_a_s) / det
    alpha_ms = max(0.0, alpha_s * 1000.0)
    bw_gb_s = 1.0 / max(1e-6, inv_bw)
    return TransportPrimitive(alpha_ms_per_op=alpha_ms, bw_node_gb_s=bw_gb_s)


def simulate_pd(
    *,
    model: ModelGeometry,
    anchor: SingleNodeAnchor,
    transport: TransportPrimitive,
    topo: PDTopology,
    num_requests: int,
    input_tokens: int,
    output_tokens: int,
    ref_input_tokens: Optional[int] = None,
    max_client_concurrency: Optional[int] = None,
) -> Dict[str, Any]:
    """Run coupled discrete-event P + TX + D-prealloc simulation."""
    ref_in = ref_input_tokens or input_tokens
    n_chunks = max(1, math.ceil(input_tokens / float(topo.chunk_size)))
    t_p_req = prefill_time_s(anchor, topo.p_attn_tp, topo.chunk_size, input_tokens, ref_in)
    amp = split_tp_write_amp(topo.p_attn_tp, topo.d_attn_tp)
    logical_kv = model.logical_kv_gb(input_tokens)
    actual_tx_gb = logical_kv * amp + model.state_gb()

    num_ops = n_chunks * (model.num_layers if transport.is_layer_wise_write else 1)
    t_tx_req = (
        (transport.alpha_ms_per_op * num_ops) / 1000.0
        + actual_tx_gb / transport.bw_node_gb_s
    ) / float(topo.p_nodes)

    max_conc = max_client_concurrency or num_requests
    p_free_compute = [[0.0] * topo.p_dp for _ in range(topo.n_p)]
    p_free_tx = [0.0] * topo.n_p
    p_kv_release: List[List[float]] = [[] for _ in range(topo.n_p)]

    d_active: List[List[List[float]]] = [[] for _ in range(topo.n_d)]
    d_pending: List[List[List[float]]] = [[] for _ in range(topo.n_d)]
    d_waitq: List[List[List[Any]]] = [[] for _ in range(topo.n_d)]

    next_req_idx = 0
    in_flight_client = 0
    results: Dict[int, tuple[float, float, float, float]] = {}

    def admit_to_p_and_tx(req_id: int, arr_t: float, pi: int, di: int, prealloc_t: float) -> None:
        p_kv_release[pi].sort()
        kv_ready = 0.0
        if len(p_kv_release[pi]) >= topo.p_kv_slots:
            kv_ready = p_kv_release[pi].pop(0)
        lane = min(range(topo.p_dp), key=lambda l: p_free_compute[pi][l])
        p_start = max(arr_t, prealloc_t, kv_ready, p_free_compute[pi][lane])
        p_end = p_start + t_p_req
        p_free_compute[pi][lane] = p_end
        first_chunk_done = p_start + t_p_req / float(n_chunks)
        tx_start = max(first_chunk_done, p_free_tx[pi])
        tx_end = max(p_end, tx_start + t_tx_req)
        p_free_tx[pi] = tx_end
        p_kv_release[pi].append(tx_end)
        d_pending[di].append([tx_end, float(req_id), arr_t])

    def try_submit_client(now: float) -> None:
        nonlocal next_req_idx, in_flight_client
        while next_req_idx < num_requests and in_flight_client < max_conc:
            rid = next_req_idx
            next_req_idx += 1
            in_flight_client += 1
            pi = rid % topo.n_p
            di = rid % topo.n_d
            d_waitq[di].append([rid, now, pi, di])

    def try_prealloc_d(now: float) -> None:
        for di in range(topo.n_d):
            while d_waitq[di] and (len(d_active[di]) + len(d_pending[di])) < topo.d_kv_slots:
                rid, arr_t, pi, _ = d_waitq[di].pop(0)
                admit_to_p_and_tx(rid, arr_t, pi, di, now)

    t = 0.0
    try_submit_client(0.0)
    try_prealloc_d(0.0)

    while len(results) < num_requests:
        for di in range(topo.n_d):
            still = []
            for item in d_pending[di]:
                if item[0] <= t + 1e-9:
                    d_active[di].append([item[1], item[2], item[0], float(output_tokens)])
                else:
                    still.append(item)
            d_pending[di] = still

        next_t = 1e18
        for di in range(topo.n_d):
            for item in d_pending[di]:
                if item[0] < next_t:
                    next_t = item[0]
            if d_active[di]:
                avg_per_dp = len(d_active[di]) / float(topo.d_dp)
                tpot_s = (
                    decode_tpot_ms(anchor, topo.d_attn_tp, avg_per_dp, topo.d_nodes)
                    / 1000.0
                )
                min_rem = min(r[3] for r in d_active[di])
                finish_t = t + min_rem * tpot_s
                if finish_t < next_t:
                    next_t = finish_t

        if next_t >= 1e17:
            break
        dt = max(0.0, next_t - t)
        completed_any = False
        for di in range(topo.n_d):
            if d_active[di] and dt > 0:
                avg_per_dp = len(d_active[di]) / float(topo.d_dp)
                tpot_s = (
                    decode_tpot_ms(anchor, topo.d_attn_tp, avg_per_dp, topo.d_nodes)
                    / 1000.0
                )
                toks = dt / tpot_s
                still_act = []
                for r in d_active[di]:
                    r[3] -= toks
                    if r[3] <= 1e-5:
                        ttft = r[2] - r[1]
                        tpot_ms = (next_t - r[2]) * 1000.0 / output_tokens
                        results[int(r[0])] = (r[1], ttft, tpot_ms, next_t)
                        in_flight_client -= 1
                        completed_any = True
                    else:
                        still_act.append(r)
                d_active[di] = still_act
        t = next_t
        if completed_any:
            try_submit_client(t)
            try_prealloc_d(t)

    wall_s = max(v[3] for v in results.values())
    tput = (num_requests * output_tokens) / wall_s
    ttfts = sorted(v[1] for v in results.values())
    tpots = sorted(v[2] for v in results.values())
    mid = len(ttfts) // 2
    p50_ttft = (ttfts[mid - 1] + ttfts[mid]) / 2.0 if len(ttfts) % 2 == 0 else ttfts[mid]
    p50_tpot = (tpots[mid - 1] + tpots[mid]) / 2.0 if len(tpots) % 2 == 0 else tpots[mid]
    return {
        "topology": topo.name,
        "output_throughput_tok_s": round(tput, 2),
        "ttft_p50_s": round(p50_ttft, 3),
        "ttft_mean_s": round(sum(ttfts) / len(ttfts), 3),
        "tpot_p50_ms": round(p50_tpot, 2),
        "tpot_mean_ms": round(sum(tpots) / len(tpots), 2),
        "wall_s": round(wall_s, 2),
        "write_amp": amp,
        "actual_tx_gb_per_req": round(actual_tx_gb, 3),
        "t_tx_req_s": round(t_tx_req, 3),
    }


def verify_910c() -> None:
    """Reproduce zero-patch generalization check on 910C Intern-S1 (5 layouts) & Qwen3.5."""
    transport = TransportPrimitive(alpha_ms_per_op=6.0, bw_node_gb_s=2.0)

    intern = ModelGeometry(
        name="Intern-S1-BF16",
        num_layers=94,
        num_kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
        logical_kv_gb_override=9.46,
    )
    intern_anchor = SingleNodeAnchor(
        ref_tp=4, ref_chunk=8192, t_prefill_ref_s=11.799, t_decode_b1_ms=37.50
    )
    intern_cases = [
        (PDTopology("9916 1P1D", 1, 1, 16, 1, 1, 1, 4, 4, 8192, 4, 16), 152.75, 159.82, 40.98),
        (PDTopology("8085 1P3D", 1, 1, 16, 1, 3, 1, 4, 4, 8192, 4, 16), 173.95, 123.38, 36.06),
        (PDTopology("8087 3P1D", 3, 1, 16, 1, 1, 1, 4, 4, 8192, 4, 16), 172.06, 72.14, 40.67),
        (PDTopology("8086 2P2D(TP32)", 1, 2, 32, 1, 1, 2, 4, 8, 8192, 4, 32), 156.30, 129.58, 39.68),
        (PDTopology("8074 2P2D(DP32)", 1, 2, 1, 32, 1, 2, 4, 8, 1024, 8, 32), 164.70, 90.99, 39.50),
    ]
    print("=== 910C Intern-S1 BF16 (5 layouts, single-node 9477 anchor, zero PD patches) ===")
    errs = []
    for topo, real_tput, real_ttft, real_tpot in intern_cases:
        res = simulate_pd(
            model=intern,
            anchor=intern_anchor,
            transport=transport,
            topo=topo,
            num_requests=8,
            input_tokens=49152,
            output_tokens=16384,
        )
        err = (res["output_throughput_tok_s"] / real_tput - 1.0) * 100.0
        errs.append(abs(err))
        print(
            f"{topo.name:<16} Tput {res['output_throughput_tok_s']:6.2f}/{real_tput:6.2f} "
            f"({err:+5.1f}%) | TPOT {res['tpot_p50_ms']:5.2f}/{real_tpot:5.2f}ms | "
            f"TTFT {res['ttft_p50_s']:5.1f}/{real_ttft:5.1f}s"
        )
    print(f"  -> 5-layout Throughput MAPE = {sum(errs)/len(errs):.2f}%\n")

    qwen = ModelGeometry(
        name="Qwen3.5-397B",
        num_layers=15,
        num_kv_heads=4,
        head_dim=128,
        dtype_bytes=2,
        state_bytes_per_req=180_000_000,
        logical_kv_gb_override=0.48,
    )
    qwen_anchor = SingleNodeAnchor(
        ref_tp=4, ref_chunk=8192, t_prefill_ref_s=2.61, t_decode_b1_ms=30.0, decode_slope_ms=1.5
    )
    q_res = simulate_pd(
        model=qwen,
        anchor=qwen_anchor,
        transport=transport,
        topo=PDTopology("Qwen 1P1D", 1, 1, 4, 4, 1, 1, 4, 4, 8192, 16, 12),
        num_requests=128,
        input_tokens=8192,
        output_tokens=1024,
        max_client_concurrency=32,
    )
    q_err = (q_res["output_throughput_tok_s"] / 290.89 - 1.0) * 100.0
    print("=== 910C Qwen3.5 1P1D (Cross-model check, SAME alpha=6.0ms, BW=2.0GB/s) ===")
    print(
        f"Qwen3.5 1P1D     Tput {q_res['output_throughput_tok_s']:6.2f}/290.89 "
        f"({q_err:+5.1f}%) | Mean TPOT {q_res['tpot_mean_ms']:5.2f}/35.60ms | "
        f"Mean TTFT {q_res['ttft_mean_s']:5.1f}/63.6s"
    )


def sweep_c550_8card(args: argparse.Namespace) -> None:
    """Generate frozen blind-test predictions across 8x MetaX C550 (64GB/card) PD layouts."""
    model = ModelGeometry(
        name=args.model_name,
        num_layers=args.layers,
        num_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        dtype_bytes=args.dtype_bytes,
    )
    anchor = SingleNodeAnchor(
        ref_tp=args.ref_tp,
        ref_chunk=args.ref_chunk,
        t_prefill_ref_s=args.t_prefill_ref,
        t_decode_b1_ms=args.t_decode_b1,
        decode_slope_ms=args.decode_slope,
    )
    transport = TransportPrimitive(
        alpha_ms_per_op=args.alpha_ms,
        bw_node_gb_s=args.bw_gb_s,
        is_layer_wise_write=not args.bulk_write,
    )

    # Estimate per-instance KV request slots from 64GB * util - weights/tp
    kv_gb_per_req = model.logical_kv_gb(args.input_tokens + args.output_tokens)
    def est_slots(tp: int) -> int:
        usable_gb = 64.0 * args.mem_util * tp - args.weights_gb
        return max(1, int(usable_gb // max(1e-6, kv_gb_per_req)))

    candidates = [
        # Homogeneous TP2 (4 independent DP1 instances across 8 cards)
        PDTopology("1P3D (TP2/DP1)", 1, 1, 2, 1, 3, 1, 2, 1, args.chunk_size, est_slots(2), est_slots(2)),
        PDTopology("2P2D (TP2/DP1)", 2, 1, 2, 1, 2, 1, 2, 1, args.chunk_size, est_slots(2), est_slots(2)),
        PDTopology("3P1D (TP2/DP1)", 3, 1, 2, 1, 1, 1, 2, 1, args.chunk_size, est_slots(2), est_slots(2)),
        # Homogeneous TP4 (2 instances across 8 cards)
        PDTopology("1P1D (TP4/DP1)", 1, 1, 4, 1, 1, 1, 4, 1, args.chunk_size, est_slots(4), est_slots(4)),
        # Heterogeneous TP (tests cross-TP scaling + split-TP write amp)
        PDTopology("1P(TP4)+2D(TP2)", 1, 1, 4, 1, 2, 1, 2, 1, args.chunk_size, est_slots(4), est_slots(2)),
        PDTopology("2P(TP2)+1D(TP4)", 2, 1, 2, 1, 1, 1, 4, 1, args.chunk_size, est_slots(2), est_slots(4)),
        # TP+DP combinations (tests data-parallel instances vs independent replicas)
        PDTopology("1P(TP4/DP1)+1D(TP2/DP2)", 1, 1, 4, 1, 1, 1, 2, 2, args.chunk_size, est_slots(4), est_slots(2) * 2),
        PDTopology("1P(TP2/DP2)+1D(TP2/DP2)", 1, 1, 2, 2, 1, 1, 2, 2, args.chunk_size, est_slots(2) * 2, est_slots(2) * 2),
        PDTopology("1P(TP2/DP1)+1D(TP2/DP3)", 1, 1, 2, 1, 1, 1, 2, 3, args.chunk_size, est_slots(2), est_slots(2) * 3),
    ]

    rows = []
    for topo in candidates:
        res = simulate_pd(
            model=model,
            anchor=anchor,
            transport=transport,
            topo=topo,
            num_requests=args.requests,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            ref_input_tokens=args.ref_input_tokens or args.input_tokens,
            max_client_concurrency=args.concurrency,
        )
        rows.append(res)

    rows.sort(key=lambda x: x["output_throughput_tok_s"], reverse=True)
    payload = {
        "model": asdict(model),
        "anchor": asdict(anchor),
        "transport": asdict(transport),
        "workload": {
            "input_tokens": args.input_tokens,
            "output_tokens": args.output_tokens,
            "concurrency": args.concurrency,
            "requests": args.requests,
            "chunk_size": args.chunk_size,
        },
        "ranked_predictions": rows,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-910c", action="store_true")
    parser.add_argument("--sweep-c550", action="store_true")
    parser.add_argument("--model-name", default="Qwen3-32B-BF16")
    parser.add_argument("--weights-gb", type=float, default=65.5)
    parser.add_argument("--layers", type=int, default=64)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--mem-util", type=float, default=0.85)
    parser.add_argument("--ref-tp", type=int, default=2)
    parser.add_argument("--ref-chunk", type=int, default=8192)
    parser.add_argument("--ref-input-tokens", type=int, default=None)
    parser.add_argument("--t-prefill-ref", type=float, default=2.0)
    parser.add_argument("--t-decode-b1", type=float, default=25.0)
    parser.add_argument("--decode-slope", type=float, default=1.2)
    parser.add_argument("--alpha-ms", type=float, default=0.05)
    parser.add_argument("--bw-gb-s", type=float, default=25.0)
    parser.add_argument("--bulk-write", action="store_true")
    parser.add_argument("--input-tokens", type=int, default=8192)
    parser.add_argument("--output-tokens", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.verify_910c:
        verify_910c()
    elif args.sweep_c550:
        sweep_c550_8card(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
