#!/usr/bin/env python3
"""Generate a tiny Mistral 5 Nano-compatible safetensors checkpoint (BF16 + native OCP MXFP4)
and exact FP32 reference forward-pass dumps for engine parity verification."""
import array
import base64
import json
import math
import os
import random
import struct
import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "mini_ckpt"

# Mini config: exact Nano structure (all 4 block types M, -, *, E + DSA topk + OCP MXFP4 + MTP)
# Dimensions chosen as multiples of 128/32 so AVX-512 & CUDA kernels exercise identical codepaths.
PARAMS = {
    "dim": 256,
    "n_layers": 8,
    "head_dim": 64,
    "hidden_dim": 512,
    "n_heads": 4,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "vocab_size": 512,
    "tied_embeddings": False,
    "max_position_embeddings": 1024,
    "nope": "nope",
    "dsa": {
        "topk": 4,
        "n_heads": 4,
        "head_dim": 32,
        "rope_head_dim": 0,
        "match_nope": True,
        "norm_eps": 1e-6,
        "fp8_indexer": False,
        "fp8_kv_cache": False,
    },
    "moe": {
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "routed_scale": 3.16,
        "expert_hidden_dim": 256,
        "num_shared_experts": 1,
        "expert_latent_dim": 128,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "mtp": {
        "n_layers": 1,
        "depth": 3,
        "is_moe": True,
        "nope": "nope",
        "shortcut_moe": True,
        "dsa": {
            "topk": 4,
            "n_heads": 4,
            "head_dim": 32,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
        },
    },
    "hybrid_layer_pattern": "M-M*EM*E",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 4,
        "n_v_heads": 4,
        "qk_head_dim": 64,
        "v_head_dim": 32,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
        "num_householder": 3,
    },
    "residual": {
        "wide_residual": {
            "num_residuals": 3,
            "wide_embedding": False,
            "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        }
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}

E2M1_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def f32_to_bf16_round(v: float) -> tuple[int, float]:
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    rounding = 0x7FFF + ((bits >> 16) & 1)
    bf = ((bits + rounding) >> 16) & 0xFFFF
    f_back = struct.unpack("<f", struct.pack("<I", bf << 16))[0]
    return bf, f_back


def pack_bf16(vals: list[float]) -> tuple[bytes, list[float]]:
    out = bytearray(len(vals) * 2)
    deq = [0.0] * len(vals)
    for i, v in enumerate(vals):
        bf, fb = f32_to_bf16_round(v)
        struct.pack_into("<H", out, i * 2, bf)
        deq[i] = fb
    return bytes(out), deq


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def pack_ocp_mxfp4(vals: list[float], nrows: int, ncols: int) -> tuple[bytes, bytes, list[float]]:
    assert ncols % 32 == 0 and len(vals) == nrows * ncols
    nb = ncols // 32
    codes = bytearray(nrows * (ncols // 2))
    scales = bytearray(nrows * nb)
    deq = [0.0] * (nrows * ncols)
    for r in range(nrows):
        for b in range(nb):
            off = r * ncols + b * 32
            amax = max(abs(vals[off + i]) for i in range(32))
            if amax == 0.0:
                e8 = 0
                d = math.ldexp(1.0, -127)
                inv_d = 0.0
            else:
                exp = math.ceil(math.log2(amax / 6.0))
                e8 = max(1, min(254, 127 + exp))
                d = math.ldexp(1.0, e8 - 127)
                inv_d = 1.0 / d
            scales[r * nb + b] = e8
            coff = r * (ncols // 2) + b * 16
            for j in range(16):
                def qnib(x):
                    s = 8 if x < 0.0 else 0
                    a = abs(x)
                    idx = 0
                    for m in E2M1_MIDS:
                        if a >= m:
                            idx += 1
                        else:
                            break
                    return s | idx
                lo = qnib(vals[off + 2 * j] * inv_d)
                hi = qnib(vals[off + 2 * j + 1] * inv_d)
                codes[coff + j] = lo | (hi << 4)
                deq[off + 2 * j] = E2M1_VALS[lo] * d
                deq[off + 2 * j + 1] = E2M1_VALS[hi] * d
    return bytes(codes), bytes(scales), deq


def parse_pattern(pat: str):
    blocks = []
    pos = 0
    while pos < len(pat):
        ch = pat[pos]
        if ch in ("M", "*"):
            if pos + 1 < len(pat) and pat[pos + 1] == "E":
                blocks.append({"blk": len(blocks), "layer_id": pos, "mixer": ch, "ffn": "E"})
                pos += 2
            else:
                blocks.append({"blk": len(blocks), "layer_id": pos, "mixer": ch, "ffn": None})
                pos += 1
        elif ch == "-":
            blocks.append({"blk": len(blocks), "layer_id": pos, "mixer": None, "ffn": "-"})
            pos += 1
    return blocks


def sigmoid(x): return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
def silu(x): return x * sigmoid(x)
def softplus(x): return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))
def logsigmoid(x): return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))

def rmsnorm(x, g, eps):
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * g[i] for i in range(len(x))]

def layernorm(x, g, b, eps):
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [(x[i] - mean) * inv * g[i] + b[i] for i in range(len(x))]

def matvec(w, out_d, in_d, x):
    out = [0.0] * out_d
    for r in range(out_d):
        rb = r * in_d
        s = 0.0
        for c in range(in_d):
            s += w[rb + c] * x[c]
        out[r] = s
    return out

def sqrelu(x, clamp=16.0):
    out = []
    for v in x:
        v = clamp * math.tanh(v / clamp)
        out.append(v * v if v > 0.0 else 0.0)
    return out

def wr_read(R, logits):
    ws = [sigmoid(logits[k]) for k in range(3)]
    return [sum(ws[k] * R[k][d] for k in range(3)) for d in range(len(R[0]))]

def wr_write(R, u, w_l, r_l, max_f=0.1):
    out = []
    for k in range(3):
        gamma = 1.0 - max_f * sigmoid(-r_l[k])
        wr = 2.0 * sigmoid(w_l[k])
        out.append([gamma * R[k][d] + wr * u[d] for d in range(len(u))])
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261217)

    E = PARAMS["dim"]
    V = PARAMS["vocab_size"]
    FD = PARAMS["hidden_dim"]
    H = PARAMS["n_heads"]
    HD = PARAMS["head_dim"]
    EPS = PARAMS["norm_eps"]
    DSA_H = PARAMS["dsa"]["n_heads"]
    DSA_D = PARAMS["dsa"]["head_dim"]
    DSA_K = PARAMS["dsa"]["topk"]
    QK_H = PARAMS["gdp"]["n_qk_heads"]
    V_H = PARAMS["gdp"]["n_v_heads"]
    QK_D = PARAMS["gdp"]["qk_head_dim"]
    V_D = PARAMS["gdp"]["v_head_dim"]
    QK_DIM = QK_H * QK_D
    V_DIM = V_H * V_D
    NH = PARAMS["gdp"]["num_householder"]
    CK = PARAMS["gdp"]["conv_kernel_size"]
    NE = PARAMS["moe"]["num_experts"]
    TOPK = PARAMS["moe"]["num_experts_per_tok"]
    LD = PARAMS["moe"]["expert_latent_dim"]
    FE = PARAMS["moe"]["expert_hidden_dim"]
    SCALE = PARAMS["moe"]["routed_scale"]

    st_raw = {}   # name -> (dtype, shape, bytes)
    W = {}        # name -> list[float] (exact dequantized weights matching checkpoint)

    def add_bf16(name, shape, std=0.06, mean=0.0):
        n = 1
        for s in shape: n *= s
        vals = [mean + rng.gauss(0.0, std) for _ in range(n)]
        raw, deq = pack_bf16(vals)
        st_raw[name] = ("BF16", list(shape), raw)
        W[name] = deq

    def add_f32(name, shape, std=0.05, mean=0.0):
        n = 1
        for s in shape: n *= s
        vals = [mean + rng.gauss(0.0, std) for _ in range(n)]
        st_raw[name] = ("F32", list(shape), pack_f32(vals))
        W[name] = vals

    def add_mxfp4(prefix, nrows, ncols, std=0.06):
        vals = [rng.gauss(0.0, std) for _ in range(nrows * ncols)]
        codes, scales, deq = pack_ocp_mxfp4(vals, nrows, ncols)
        st_raw[prefix + ".weight"] = ("U8", [nrows, ncols // 2], codes)
        st_raw[prefix + ".weight_scale"] = ("U8", [nrows, ncols // 32], scales)
        W[prefix + ".weight"] = deq

    add_bf16("tok_embeddings.weight", [V, E], std=0.2)
    add_bf16("wide_residual_readout.read_logit", [3], std=0.2)
    add_bf16("norm.weight", [E], std=0.05, mean=1.0)
    add_bf16("output.weight", [V, E], std=0.06)

    blocks = parse_pattern(PARAMS["hybrid_layer_pattern"])
    for b in blocks:
        lp = f"layers.{b['layer_id']}"
        if b["mixer"] is not None:
            add_bf16(f"{lp}.attention_connection.reader.read_logit", [3], std=0.3)
            add_bf16(f"{lp}.attention_connection.writer.write_logit", [3], std=0.3, mean=-2.0)
            add_bf16(f"{lp}.attention_connection.writer.discount.retention_logit", [3], std=0.3, mean=2.0)
            add_bf16(f"{lp}.attention_norm.weight", [E], std=0.05, mean=1.0)
            if b["mixer"] == "*":
                add_bf16(f"{lp}.attention.wq.weight", [H * HD, E], std=0.05)
                add_bf16(f"{lp}.attention.wk.weight", [HD, E], std=0.05)
                add_bf16(f"{lp}.attention.wv.weight", [HD, E], std=0.05)
                add_bf16(f"{lp}.attention.wo.weight", [E, H * HD], std=0.05)
                add_bf16(f"{lp}.attention.indexer.q_input_norm.weight", [E], std=0.05, mean=1.0)
                add_bf16(f"{lp}.attention.indexer.q_input_norm.bias", [E], std=0.02)
                add_bf16(f"{lp}.attention.indexer.wq_b.weight", [DSA_H * DSA_D, E], std=0.05)
                add_bf16(f"{lp}.attention.indexer.wk.weight", [DSA_D, E], std=0.05)
                add_bf16(f"{lp}.attention.indexer.k_norm.weight", [DSA_D], std=0.05, mean=1.0)
                add_bf16(f"{lp}.attention.indexer.k_norm.bias", [DSA_D], std=0.02)
                add_bf16(f"{lp}.attention.indexer.weights_proj.weight", [DSA_H, E], std=0.05)
            elif b["mixer"] == "M":
                add_bf16(f"{lp}.attention.wq.weight", [QK_DIM, E], std=0.05)
                add_bf16(f"{lp}.attention.wk.weight", [NH * QK_DIM, E], std=0.05)
                add_bf16(f"{lp}.attention.wv.weight", [NH * V_DIM, E], std=0.05)
                add_bf16(f"{lp}.attention.w_decay.weight", [V_H, E], std=0.05)
                add_bf16(f"{lp}.attention.w_beta.weight", [NH * V_H, E], std=0.05)
                add_bf16(f"{lp}.attention.wo_gate.weight", [V_DIM, E], std=0.05)
                add_bf16(f"{lp}.attention.wo.weight", [E, V_DIM], std=0.05)
                add_bf16(f"{lp}.attention.q_conv1d.weight", [QK_DIM, CK], std=0.15)
                add_bf16(f"{lp}.attention.k_conv1d.weight", [NH * QK_DIM, CK], std=0.15)
                add_bf16(f"{lp}.attention.v_conv1d.weight", [NH * V_DIM, CK], std=0.15)
                add_bf16(f"{lp}.attention.decay.A_log", [V_H], std=0.2, mean=-1.0)
                add_bf16(f"{lp}.attention.decay.dt_bias", [V_H], std=0.2)
                add_bf16(f"{lp}.attention.o_norm.weight", [V_DIM], std=0.05, mean=1.0)
        if b["ffn"] is not None:
            add_bf16(f"{lp}.ffn_connection.reader.read_logit", [3], std=0.3)
            add_bf16(f"{lp}.ffn_connection.writer.write_logit", [3], std=0.3, mean=-2.0)
            add_bf16(f"{lp}.ffn_connection.writer.discount.retention_logit", [3], std=0.3, mean=2.0)
            add_bf16(f"{lp}.ffn_norm.weight", [E], std=0.05, mean=1.0)
            if b["ffn"] == "-":
                add_bf16(f"{lp}.ffn.ffn.w1.weight", [FD, E], std=0.05)
                add_bf16(f"{lp}.ffn.ffn.w2.weight", [E, FD], std=0.05)
            elif b["ffn"] == "E":
                add_bf16(f"{lp}.shortcut_moe_reader.read_logit", [3], std=0.3)
                add_bf16(f"{lp}.shortcut_moe_pre_norm.weight", [E], std=0.05, mean=1.0)
                add_bf16(f"{lp}.gate.weight", [NE, E], std=0.08)
                add_f32(f"{lp}.router_biases", [NE], std=0.05)
                add_bf16(f"{lp}.routed_expert_down_proj.weight", [LD, E], std=0.05)
                add_bf16(f"{lp}.routed_expert_norm.weight", [LD], std=0.05, mean=1.0)
                add_bf16(f"{lp}.routed_expert_up_proj.weight", [E, LD], std=0.05)
                add_bf16(f"{lp}.shared_experts.w1.weight", [FE, E], std=0.05)
                add_bf16(f"{lp}.shared_experts.w2.weight", [E, FE], std=0.05)
                for e in range(NE):
                    add_mxfp4(f"{lp}.experts.{e}.w1", FE, LD, std=0.06)
                    add_mxfp4(f"{lp}.experts.{e}.w2", LD, FE, std=0.06)

    # MTP layer (mtp_layers.0)
    add_bf16("mtp_norm_e.weight", [E], std=0.05, mean=1.0)
    add_bf16("mtp_norm_h.weight", [E], std=0.05, mean=1.0)
    add_bf16("mtp_linear.weight", [E, 2 * E], std=0.05)
    add_bf16("mtp_norm.weight", [E], std=0.05, mean=1.0)
    mp = "mtp_layers.0"
    add_bf16(f"{mp}.attention_norm.weight", [E], std=0.05, mean=1.0)
    add_bf16(f"{mp}.attention.wq.weight", [H * HD, E], std=0.05)
    add_bf16(f"{mp}.attention.wk.weight", [HD, E], std=0.05)
    add_bf16(f"{mp}.attention.wv.weight", [HD, E], std=0.05)
    add_bf16(f"{mp}.attention.wo.weight", [E, H * HD], std=0.05)
    add_bf16(f"{mp}.attention.indexer.q_input_norm.weight", [E], std=0.05, mean=1.0)
    add_bf16(f"{mp}.attention.indexer.q_input_norm.bias", [E], std=0.02)
    add_bf16(f"{mp}.attention.indexer.wq_b.weight", [DSA_H * DSA_D, E], std=0.05)
    add_bf16(f"{mp}.attention.indexer.wk.weight", [DSA_D, E], std=0.05)
    add_bf16(f"{mp}.attention.indexer.k_norm.weight", [DSA_D], std=0.05, mean=1.0)
    add_bf16(f"{mp}.attention.indexer.k_norm.bias", [DSA_D], std=0.02)
    add_bf16(f"{mp}.attention.indexer.weights_proj.weight", [DSA_H, E], std=0.05)
    add_bf16(f"{mp}.ffn_norm.weight", [E], std=0.05, mean=1.0)
    add_bf16(f"{mp}.shortcut_moe_pre_norm.weight", [E], std=0.05, mean=1.0)
    add_bf16(f"{mp}.gate.weight", [NE, E], std=0.08)
    add_f32(f"{mp}.router_biases", [NE], std=0.05)
    add_bf16(f"{mp}.routed_expert_down_proj.weight", [LD, E], std=0.05)
    add_bf16(f"{mp}.routed_expert_norm.weight", [LD], std=0.05, mean=1.0)
    add_bf16(f"{mp}.routed_expert_up_proj.weight", [E, LD], std=0.05)
    add_bf16(f"{mp}.shared_experts.w1.weight", [FE, E], std=0.05)
    add_bf16(f"{mp}.shared_experts.w2.weight", [E, FE], std=0.05)
    for e in range(NE):
        add_mxfp4(f"{mp}.experts.{e}.w1", FE, LD, std=0.06)
        add_mxfp4(f"{mp}.experts.{e}.w2", LD, FE, std=0.06)

    # Write params.json
    (OUT_DIR / "params.json").write_text(json.dumps(PARAMS, indent=2))

    # Write safetensors (single shard + index json matching real layout)
    hdr = {}
    off = 0
    chunks = []
    weight_map = {}
    for name, (dt, sh, raw) in st_raw.items():
        hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
        weight_map[name] = "consolidated-00001-of-00001.safetensors"
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(OUT_DIR / "consolidated-00001-of-00001.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    (OUT_DIR / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    # Run exact reference forward pass on 8 tokens (exercises DSA topk=4 for pos >= 4!)
    tokens = [1, 42, 77, 13, 255, 8, 128, 300]
    kv_k, kv_v, idx_k_cache = {}, {}, {}
    gdp_S, gdp_qh, gdp_kh, gdp_vh = {}, {}, {}, {}
    for b in blocks:
        lid = b["layer_id"]
        if b["mixer"] == "*":
            kv_k[lid], kv_v[lid], idx_k_cache[lid] = [], [], []
        elif b["mixer"] == "M":
            gdp_S[lid] = [[0.0] * (QK_D * V_D) for _ in range(V_H)]
            gdp_qh[lid] = [[0.0] * QK_DIM for _ in range(CK - 1)]
            gdp_kh[lid] = [[0.0] * (NH * QK_DIM) for _ in range(CK - 1)]
            gdp_vh[lid] = [[0.0] * (NH * V_DIM) for _ in range(CK - 1)]

    def conv_step(hist, x, cw):
        C = len(x)
        seq = hist + [x]
        out = [0.0] * C
        for c in range(C):
            cb = c * CK
            s = sum(cw[cb + t] * seq[t][c] for t in range(CK))
            out[c] = silu(s)
        hist[:] = seq[1:]
        return out

    def run_sdsa(lp, x, pos, kk, kv, ikc):
        q = matvec(W[f"{lp}.attention.wq.weight"], H * HD, E, x)
        k = matvec(W[f"{lp}.attention.wk.weight"], HD, E, x)
        v = matvec(W[f"{lp}.attention.wv.weight"], HD, E, x)
        kk.append(k); kv.append(v)
        qin = layernorm(x, W[f"{lp}.attention.indexer.q_input_norm.weight"], W[f"{lp}.attention.indexer.q_input_norm.bias"], 1e-6)
        qi = matvec(W[f"{lp}.attention.indexer.wq_b.weight"], DSA_H * DSA_D, E, qin)
        ki = layernorm(matvec(W[f"{lp}.attention.indexer.wk.weight"], DSA_D, E, x),
                       W[f"{lp}.attention.indexer.k_norm.weight"], W[f"{lp}.attention.indexer.k_norm.bias"], 1e-6)
        ikc.append(ki)
        wi_raw = matvec(W[f"{lp}.attention.indexer.weights_proj.weight"], DSA_H, E, x)
        ws = 1.0 / math.sqrt(DSA_D * DSA_H)
        wi = [z * ws for z in wi_raw]
        n_keys = pos + 1
        if n_keys > DSA_K:
            scored = []
            for j in range(n_keys):
                kj = ikc[j]
                sc = 0.0
                for h in range(DSA_H):
                    dot = sum(qi[h * DSA_D + d] * kj[d] for d in range(DSA_D))
                    if dot > 0.0: sc += wi[h] * dot
                scored.append((sc, j))
            scored.sort(key=lambda t: (-t[0], t[1]))
            sel = [j for _, j in scored[:DSA_K]]
        else:
            sel = list(range(n_keys))
        inv_s = 1.0 / math.sqrt(HD)
        ao = [0.0] * (H * HD)
        for h in range(H):
            qh = q[h * HD : (h + 1) * HD]
            sc = [sum(qh[d] * kk[j][d] for d in range(HD)) * inv_s for j in sel]
            m = max(sc)
            ex = [math.exp(z - m) for z in sc]
            den = sum(ex)
            for idx_j, j in enumerate(sel):
                p = ex[idx_j] / den
                vj = kv[j]
                for d in range(HD): ao[h * HD + d] += p * vj[d]
        return matvec(W[f"{lp}.attention.wo.weight"], E, H * HD, ao)

    def run_moe(lp, rx, sx):
        logits = matvec(W[f"{lp}.gate.weight"], NE, E, rx)
        biases = W[f"{lp}.router_biases"]
        sel_scores = [sigmoid(logits[e]) + biases[e] for e in range(NE)]
        ranked = sorted(range(NE), key=lambda e: (-sel_scores[e], e))[:TOPK]
        lsigs = [logsigmoid(logits[e]) for e in ranked]
        m_ls = max(lsigs)
        exps = [math.exp(v - m_ls) for v in lsigs]
        den = sum(exps)
        wts = [SCALE * exps[i] / den for i in range(TOPK)]
        lat = matvec(W[f"{lp}.routed_expert_down_proj.weight"], LD, E, rx)
        acc = [0.0] * LD
        for ik, e in enumerate(ranked):
            h_e = sqrelu(matvec(W[f"{lp}.experts.{e}.w1.weight"], FE, LD, lat))
            y_e = matvec(W[f"{lp}.experts.{e}.w2.weight"], LD, FE, h_e)
            for d in range(LD): acc[d] += wts[ik] * y_e[d]
        rn = rmsnorm(acc, W[f"{lp}.routed_expert_norm.weight"], EPS)
        ro = matvec(W[f"{lp}.routed_expert_up_proj.weight"], E, LD, rn)
        sh = sqrelu(matvec(W[f"{lp}.shared_experts.w1.weight"], FE, E, sx))
        so = matvec(W[f"{lp}.shared_experts.w2.weight"], E, FE, sh)
        return [ro[d] + so[d] for d in range(E)]

    all_logits = []
    all_h = []
    block_dumps = {}
    emb = W["tok_embeddings.weight"]

    for pos, tok in enumerate(tokens):
        e0 = emb[tok * E : (tok + 1) * E]
        R = [list(e0) for _ in range(3)]
        for b in blocks:
            lid = b["layer_id"]
            lp = f"layers.{lid}"
            R_in = [list(s) for s in R]
            if b["mixer"] is not None:
                x = rmsnorm(wr_read(R, W[f"{lp}.attention_connection.reader.read_logit"]), W[f"{lp}.attention_norm.weight"], EPS)
                if b["mixer"] == "*":
                    u = run_sdsa(lp, x, pos, kv_k[lid], kv_v[lid], idx_k_cache[lid])
                else:
                    q_r = matvec(W[f"{lp}.attention.wq.weight"], QK_DIM, E, x)
                    k_r = matvec(W[f"{lp}.attention.wk.weight"], NH * QK_DIM, E, x)
                    v_r = matvec(W[f"{lp}.attention.wv.weight"], NH * V_DIM, E, x)
                    dec_r = matvec(W[f"{lp}.attention.w_decay.weight"], V_H, E, x)
                    bet_r = matvec(W[f"{lp}.attention.w_beta.weight"], NH * V_H, E, x)
                    gat_r = matvec(W[f"{lp}.attention.wo_gate.weight"], V_DIM, E, x)
                    q = conv_step(gdp_qh[lid], q_r, W[f"{lp}.attention.q_conv1d.weight"])
                    k = conv_step(gdp_kh[lid], k_r, W[f"{lp}.attention.k_conv1d.weight"])
                    v = conv_step(gdp_vh[lid], v_r, W[f"{lp}.attention.v_conv1d.weight"])
                    a_log = W[f"{lp}.attention.decay.A_log"]
                    dt_b = W[f"{lp}.attention.decay.dt_bias"]
                    qs = 1.0 / math.sqrt(QK_D)
                    for h in range(QK_H):
                        qb = h * QK_D
                        inv = 1.0 / math.sqrt(sum(q[qb + d] ** 2 for d in range(QK_D)) + 1e-6)
                        for d in range(QK_D): q[qb + d] *= inv * qs
                        for ui in range(NH):
                            kb = (h * NH + ui) * QK_D
                            invk = 1.0 / math.sqrt(sum(k[kb + d] ** 2 for d in range(QK_D)) + 1e-6)
                            for d in range(QK_D): k[kb + d] *= invk
                    o = [0.0] * V_DIM
                    for h in range(V_H):
                        gd = math.exp(-math.exp(a_log[h]) * softplus(dec_r[h] + dt_b[h]))
                        S = gdp_S[lid][h]
                        for i in range(QK_D * V_D): S[i] *= gd
                        for ui in range(NH):
                            bt = sigmoid(bet_r[h * NH + ui])
                            kb = (h * NH + ui) * QK_D
                            vb = (h * NH + ui) * V_D
                            for j in range(V_D):
                                vp = sum(S[i * V_D + j] * k[kb + i] for i in range(QK_D))
                                df = (v[vb + j] - vp) * bt
                                for i in range(QK_D): S[i * V_D + j] += k[kb + i] * df
                        qb = h * QK_D; ob = h * V_D
                        for j in range(V_D):
                            o[ob + j] = sum(S[i * V_D + j] * q[qb + i] for i in range(QK_D))
                    gg = [o[i] * silu(gat_r[i]) for i in range(V_DIM)]
                    onw = W[f"{lp}.attention.o_norm.weight"]
                    no = [0.0] * V_DIM
                    for h in range(QK_H):
                        gb = h * V_D
                        ms = sum(gg[gb + j] ** 2 for j in range(V_D)) / V_D
                        inv = 1.0 / math.sqrt(ms + EPS)
                        for j in range(V_D): no[gb + j] = gg[gb + j] * inv * onw[gb + j]
                    u = matvec(W[f"{lp}.attention.wo.weight"], E, V_DIM, no)
                R = wr_write(R, u, W[f"{lp}.attention_connection.writer.write_logit"],
                             W[f"{lp}.attention_connection.writer.discount.retention_logit"])
            if b["ffn"] == "-":
                fx = rmsnorm(wr_read(R, W[f"{lp}.ffn_connection.reader.read_logit"]), W[f"{lp}.ffn_norm.weight"], EPS)
                fu = matvec(W[f"{lp}.ffn.ffn.w2.weight"], E, FD, sqrelu(matvec(W[f"{lp}.ffn.ffn.w1.weight"], FD, E, fx)))
                R = wr_write(R, fu, W[f"{lp}.ffn_connection.writer.write_logit"],
                             W[f"{lp}.ffn_connection.writer.discount.retention_logit"])
            elif b["ffn"] == "E":
                rx = rmsnorm(wr_read(R_in, W[f"{lp}.shortcut_moe_reader.read_logit"]), W[f"{lp}.shortcut_moe_pre_norm.weight"], EPS)
                sx = rmsnorm(wr_read(R, W[f"{lp}.ffn_connection.reader.read_logit"]), W[f"{lp}.ffn_norm.weight"], EPS)
                fu = run_moe(lp, rx, sx)
                R = wr_write(R, fu, W[f"{lp}.ffn_connection.writer.write_logit"],
                             W[f"{lp}.ffn_connection.writer.discount.retention_logit"])
            if pos == len(tokens) - 1:
                block_dumps[f"blk{b['blk']}_lid{lid}"] = R[0] + R[1] + R[2]
        fx = rmsnorm(wr_read(R, W["wide_residual_readout.read_logit"]), W["norm.weight"], EPS)
        all_h.append(fx)
        all_logits.append(matvec(W["output.weight"], V, E, fx))

    # Also run 1 MTP catch-up + 2 draft steps for MTP parity!
    mtp_kk, mtp_kv, mtp_ikc = [], [], []
    mtp_logits = []
    # For positions 0..len-2: MTP takes (tok[p+1], h[p]) -> predicts tok[p+2]
    # For position len-1: MTP takes (argmax(logits[-1]), h[-1]) -> draft 0
    next_toks = tokens[1:] + [max(range(V), key=lambda i: all_logits[-1][i])]
    for pos in range(len(tokens)):
        e_in = emb[next_toks[pos] * E : (next_toks[pos] + 1) * E]
        h_in = all_h[pos]
        fused = rmsnorm(e_in, W["mtp_norm_e.weight"], EPS) + rmsnorm(h_in, W["mtp_norm_h.weight"], EPS)
        x = matvec(W["mtp_linear.weight"], E, 2 * E, fused)
        cur = rmsnorm(x, W[f"{mp}.attention_norm.weight"], EPS)
        ao = run_sdsa(mp, cur, pos, mtp_kk, mtp_kv, mtp_ikc)
        res = [x[d] + ao[d] for d in range(E)]
        sx = rmsnorm(res, W[f"{mp}.ffn_norm.weight"], EPS)
        rx = rmsnorm(x, W[f"{mp}.shortcut_moe_pre_norm.weight"], EPS)
        mo = run_moe(mp, rx, sx)
        out = [res[d] + mo[d] for d in range(E)]
        ho = rmsnorm(out, W["mtp_norm.weight"], EPS)
        mtp_logits.append(matvec(W["output.weight"], V, E, ho))

    # Save reference oracle outputs
    ref_meta = {
        "tokens": tokens,
        "argmax_trunk": [max(range(V), key=lambda i: l[i]) for l in all_logits],
        "argmax_mtp": [max(range(V), key=lambda i: l[i]) for l in mtp_logits],
    }
    (OUT_DIR / "ref_meta.json").write_text(json.dumps(ref_meta, indent=2))
    with open(OUT_DIR / "ref_logits.bin", "wb") as f:
        for l in all_logits: f.write(pack_f32(l))
    with open(OUT_DIR / "ref_mtp_logits.bin", "wb") as f:
        for l in mtp_logits: f.write(pack_f32(l))
    for k, vec in block_dumps.items():
        (OUT_DIR / f"ref_{k}.bin").write_bytes(pack_f32(vec))

    print(f"Generated mini oracle in {OUT_DIR}:")
    print(f"  safetensors: {len(st_raw)} tensors, {off/1024/1024:.2f} MiB")
    print(f"  trunk argmax: {ref_meta['argmax_trunk']}")
    print(f"  mtp   argmax: {ref_meta['argmax_mtp']}")


if __name__ == "__main__":
    main()
