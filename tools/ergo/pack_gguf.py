"""tools/ergo/pack_gguf.py - maya-ergo's pack for an Amazon Ergo GGUF set (llama.cpp's `ergo` layout: dense matrices in
Q8_0, routed experts in IQ2_XXS .. as quantized; also an expert-pruned set, tools in cl-scripts/ergo-strip), beside the
model's files (no weights copied).

    python tools/ergo/pack_gguf.py --model /mnt/models/ergo-162

writes <model>/maya-ergo/ in maya-mm3's pack format (src/mm3/mm3_pack.hpp), so the engine maps the GGUF in place:
  mm3.txt       the geometry (key value lines, arch ergo), format gguf, quant_name, model_dir
  tensors.txt   `file <i> <name>` lines, then `t <name> <dtype> <file> <offset> <bytes> <dims...>` (dims outermost
                first: a matrix [out][in]).  Names stay the GGUF's (blk.N.attn_norm.weight ...) except:
                  blk.N.attn_qkv.weight  -> blk.N.attn_q.weight / attn_k.weight / attn_v.weight: its row ranges (a
                                            GGUF matrix's rows are whole blocks, so each part is a byte range)
                  blk.N.ffn_up_exps.weight / ffn_down_exps.weight -> blk.N.ffn_up_exps.E / ffn_down_exps.E: expert E's
                                            slice of the stacked tensor
  tokenizer/    tokens.json, scores.json, token_type.json (the GGUF's SentencePiece vocabulary), tokenizer.json
                {model: spm, special_ids}, chat_template.jinja (the GGUF's)

Ergo, as llama.cpp's src/models/ergo.cpp runs it (and transformers' modeling_ergo):
  x = rms(h) w_attn;  q, k, v = x Wqkv;  per-head RMSNorm of q, k;  RoPE (NORM, not NeoX) on sliding-window layers
  (window 512, 3 of every 4), full-attention layers NoPE;  o = attn Wo
  h1 = rms(o) w_post_attn + h * attn_resid_scale          (the residual gate folded into those two by the converter)
  x = rms(h1) w_ffn;  layer 0: dense relu^2 MLP;  else sigmoid router (+ bias for the choice), top 8, renormalised,
  x 2.828; each routed expert relu^2(x Wup) Wdown, then RMS-normed with its own weight row (ffn_post_exp_norm[E]),
  summed by the weights; + shared expert relu^2 MLP RMS-normed (ffn_post_shexp_norm)
  h2 = rms(ffn) w_post_ffw + h1 * ffn_resid_scale
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ds4_pack_gguf", HERE.parent / "ds4" / "pack_gguf.py")
_ds4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ds4)
Gguf, TYPES = _ds4.Gguf, _ds4.TYPES

ARCH = "ergo"
LAYER = {   # GGUF names (blk.N. stripped) the engine reads, as they are
    "attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight", "post_attention_norm.weight",
    "attn_resid_scale.weight", "ffn_norm.weight", "post_ffw_norm.weight", "ffn_resid_scale.weight",
    "ffn_up.weight", "ffn_down.weight",                                        # (the leading dense layer)
    "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_post_exp_norm.weight",
    "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_post_shexp_norm.weight",
}
EXPERTS = ("ffn_up_exps.weight", "ffn_down_exps.weight")
GLOBAL = {"token_embd.weight", "output_norm.weight", "output.weight"}


def geometry(kv: dict) -> dict:
    g = lambda k, d=None: kv.get("%s.%s" % (ARCH, k), d)  # noqa: E731
    nl = int(g("block_count"))
    pat = g("attention.sliding_window_pattern")
    if not isinstance(pat, list) or len(pat) != nl:
        raise SystemExit("the GGUF's ergo.attention.sliding_window_pattern is not a list of %d" % nl)
    lead = int(g("leading_dense_block_count", 0))
    return {
        "hidden_size": g("embedding_length"),
        "num_hidden_layers": nl,
        "num_attention_heads": g("attention.head_count"),
        "num_key_value_heads": g("attention.head_count_kv"),
        "head_dim": g("attention.key_length"),
        "value_head_dim": g("attention.value_length"),
        "num_local_experts": g("expert_count"),
        "num_experts_per_tok": g("expert_used_count"),
        "intermediate_size": g("expert_feed_forward_length"),
        "dense_intermediate_size": g("feed_forward_length"),
        "shared_intermediate_size": int(g("expert_shared_feed_forward_length")) * int(g("expert_shared_count", 1)),
        "rope_theta": g("rope.freq_base"),
        "rope_type": "norm",
        "rms_norm_eps": g("attention.layer_norm_rms_epsilon"),
        "routed_scaling_factor": g("expert_weights_scale", 1.0),
        "expert_weights_norm": int(bool(g("expert_weights_norm", True))),
        "expert_gating_func": g("expert_gating_func", 2),
        "sliding_window": g("attention.sliding_window"),
        "sliding_window_pattern": [int(bool(x)) for x in pat],   # 1: sliding window + RoPE, 0: full attention, NoPE
        "max_position_embeddings": g("context_length"),
        "moe_layer_freq": [0] * lead + [1] * (nl - lead),
    }


def write_tokenizer(out: pathlib.Path, kv: dict) -> dict:
    tokens = kv["tokenizer.ggml.tokens"]
    if kv.get("tokenizer.ggml.model") != "llama":
        raise SystemExit("the GGUF's tokenizer is %r, not SentencePiece (llama)" % kv.get("tokenizer.ggml.model"))
    special = {k: int(kv["tokenizer.ggml.%s_token_id" % k]) for k in ("bos", "eos", "unknown", "padding")
               if "tokenizer.ggml.%s_token_id" % k in kv}
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    (out / "scores.json").write_text(json.dumps([float(x) for x in kv.get("tokenizer.ggml.scores", [])]))
    (out / "token_type.json").write_text(json.dumps([int(t) for t in kv.get("tokenizer.ggml.token_type", [])]))
    (out / "tokenizer.json").write_text(json.dumps({
        "model": "spm", "special_ids": special,
        "add_bos": bool(kv.get("tokenizer.ggml.add_bos_token", False)),
        "add_space_prefix": bool(kv.get("tokenizer.ggml.add_space_prefix", False))}, indent=1))
    if kv.get("tokenizer.chat_template"):
        (out / "chat_template.jinja").write_text(kv["tokenizer.chat_template"], encoding="utf-8")
    return special


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the directory of the GGUF's shards")
    ap.add_argument("--out", help="default: <model>/maya-ergo")
    ap.add_argument("--shards", nargs="+", help="the set's files in --model (default: every .gguf there)")
    a = ap.parse_args()
    model = pathlib.Path(a.model).expanduser().resolve()
    out = pathlib.Path(a.out).expanduser() if a.out else model / "maya-ergo"
    paths = [model / n for n in a.shards] if a.shards else sorted(model.glob("*.gguf"))
    if not paths:
        raise SystemExit("%s: no .gguf files" % model)
    gs = [Gguf(p) for p in paths]
    kv = next((g.kv for g in gs if "general.architecture" in g.kv), None)
    if kv is None or kv.get("general.architecture") != ARCH:
        raise SystemExit("%s: not an Ergo GGUF (architecture %r)" % (model, kv and kv.get("general.architecture")))
    if int(kv.get("split.count", 1)) != len(gs):
        raise SystemExit("%s: %d of the %d shards are here" % (model, len(gs), int(kv.get("split.count", 1))))
    why = next((w for w in map(_ds4.short, gs) if w), None)
    if why:
        raise SystemExit("%s: not whole (%s)" % (model, why))
    rel = lambda p: os.path.relpath(p, model).replace(os.sep, "/")  # noqa: E731
    files = [rel(p) for p in paths]
    geo = geometry(kv)
    n_exp, nl = int(geo["num_local_experts"]), int(geo["num_hidden_layers"])
    hd, nh, nkv = int(geo["head_dim"]), int(geo["num_attention_heads"]), int(geo["num_key_value_heads"])
    tensors, unknown, have = [], [], set()
    for fi, g in enumerate(gs):
        for name, typ, dims, off in g.tensors:
            if typ not in TYPES:
                raise SystemExit("%s: %s has ggml type %d, which the engine does not read" % (g.path.name, name, typ))
            tname, per, bpb = TYPES[typ]
            if dims[0] % per:
                raise SystemExit("%s: %s rows of %d are not whole %s blocks" % (g.path.name, name, dims[0], tname))
            nel = 1
            for d in dims:
                nel *= d
            nbytes = nel // per * bpb
            shape = list(reversed(dims))   # ggml ne0 innermost -> outermost first
            base = g.data_start + off
            m = re.match(r"blk\.(\d+)\.(.+)$", name)
            if m:
                li, rest = int(m.group(1)), m.group(2)
                have.add((li, rest))
                if rest == "attn_qkv.weight":   # [nh*hd + 2*nkv*hd][dim] -> q / k / v row ranges
                    rb = nbytes // shape[0]
                    r0 = 0
                    for part, rows in (("attn_q", nh * hd), ("attn_k", nkv * hd), ("attn_v", nkv * hd)):
                        tensors.append(("blk.%d.%s.weight" % (li, part), tname, fi, base + r0 * rb, rows * rb,
                                        [rows] + shape[1:]))
                        r0 += rows
                    if r0 != shape[0]:
                        raise SystemExit("%s: %d rows, not q %d + k %d + v %d" % (name, shape[0], nh * hd, nkv * hd,
                                                                                nkv * hd))
                    continue
                if rest in EXPERTS:
                    if shape[0] != n_exp:
                        raise SystemExit("%s: %d experts, not %d" % (name, shape[0], n_exp))
                    part = nbytes // n_exp
                    for e in range(n_exp):
                        tensors.append(("blk.%d.%s.%d" % (li, rest.split(".")[0], e), tname, fi, base + e * part,
                                        part, shape[1:]))
                    continue
                if rest in LAYER:
                    tensors.append((name, tname, fi, base, nbytes, shape))
                    continue
            elif name in GLOBAL:
                tensors.append((name, tname, fi, base, nbytes, shape))
                continue
            unknown.append(name)
    if unknown:
        raise SystemExit("tensors the pack does not map (%d): %s" % (len(unknown), ", ".join(unknown[:12])))
    for li in range(nl):
        need = ["attn_norm.weight", "attn_qkv.weight", "attn_output.weight", "post_attention_norm.weight",
                "ffn_norm.weight", "post_ffw_norm.weight"]
        need += ["ffn_up.weight", "ffn_down.weight"] if geo["moe_layer_freq"][li] == 0 else \
            ["ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_post_exp_norm.weight", *EXPERTS]
        miss = [n for n in need if (li, n) not in have]
        if miss:
            raise SystemExit("layer %d lacks %s" % (li, ", ".join(miss)))
    out.mkdir(parents=True, exist_ok=True)
    special = write_tokenizer(out / "tokenizer", kv)
    dense = sorted({t[1] for t in tensors if "_exps." not in t[0] and t[1] != "F32"})
    exp_types = sorted({t[1] for t in tensors if "_exps." in t[0]})
    with (out / "mm3.txt").open("w", newline="\n") as f:   # (maya-mm3's pack loader's name; arch ergo tells them apart)
        f.write("arch ergo\n")
        for k, v in geo.items():
            if isinstance(v, bool):
                v = int(v)
            f.write("%s %s\n" % (k, ",".join(str(x) for x in v) if isinstance(v, list) else v))
        f.write("vocab_size %d\n" % len(kv["tokenizer.ggml.tokens"]))
        f.write("bos_token_id %d\n" % special["bos"])
        f.write("eos_token_id %d\n" % special["eos"])
        f.write("format gguf\n")
        f.write("quant_name %s\n" % str(kv.get("general.name", model.name)).replace(" ", "-"))
        f.write("gguf.dense %s\n" % ",".join(dense))
        f.write("gguf.experts %s\n" % ",".join(exp_types))
        f.write("model_dir %s\n" % model)
    with (out / "tensors.txt").open("w", newline="\n") as f:
        for i, name in enumerate(files):
            f.write("file %d %s\n" % (i, name))
        for name, dt, fi, off, nb, shape in tensors:
            f.write("t %s %s %d %d %d %s\n" % (name, dt, fi, off, nb, " ".join(map(str, shape))))
    by = {}
    for t in tensors:
        by[t[1]] = by.get(t[1], 0) + t[4]
    print("%s: %d tensors in %d files (%s) -> %s" % (model.name, len(tensors), len(files),
                                                    ", ".join("%s %.1f GB" % (k, v / 1e9) for k, v in sorted(by.items())),
                                                    out))
    print("  %d layers, %d experts (top %d), sliding window %s, special ids %s" %
          (nl, n_exp, int(geo["num_experts_per_tok"]), geo["sliding_window"], special))
    return 0


if __name__ == "__main__":
    sys.exit(main())
