#!/usr/bin/env python3
"""tomd7_ids.py: recover which original experts Tomd7/Ergo-1.0-Compact-GGUF kept in each layer, without downloading
the model. Reads each shard's GGUF header with HTTP range requests, then each layer's router bias (exp_probs_b, F32,
one value an expert) and matches the values to the original model's (the local HumanjavaEnterprises GGUF, its maya
pack tensors.txt for the offsets). Checks the match on router rows (ffn_gate_inp, first 64 values) of a sample.
Writes <out>: "<layer> e,e,..." lines (MAYA_ERGO_ONLY / priority format), original ids in Tomd7's order."""
import struct, subprocess, sys, os, random

REPO = "https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF/resolve/63f7e0fdd560fd349a69dcd4af842b900b0f8abd/"
SHARDS = ["Ergo-1.0-Compact-%05d-of-00010.gguf" % i for i in range(1, 11)]
PACK = "/mnt/models/ergo-hj/maya-ergo/tensors.txt"
OUT = sys.argv[1] if len(sys.argv) > 1 else "tomd7-kept.txt"


def fetch(url, a, n):
    r = subprocess.run(["curl", "-sfL", "--retry", "5", "-r", "%d-%d" % (a, a + n - 1), url], capture_output=True)
    if r.returncode != 0 or len(r.stdout) != n:
        raise SystemExit("fetch failed %s %d+%d: rc %d, got %d" % (url, a, n, r.returncode, len(r.stdout)))
    return r.stdout


class Buf:
    def __init__(self, url):
        self.url, self.b, self.p = url, b"", 0

    def need(self, n):
        while self.p + n > len(self.b):
            more = max(4 << 20, len(self.b))
            self.b += fetch(self.url, len(self.b), more)

    def read(self, n):
        self.need(n)
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def u(self, fmt):
        n = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.read(n))


SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def val(b, t):
    if t == 8:
        n, = b.u("Q")
        return b.read(n).decode("utf-8", "replace")
    if t == 9:
        at, n = b.u("IQ")
        if at == 8:
            return [val(b, 8) for _ in range(n)]
        if at == 9:
            return [val(b, 9) for _ in range(n)]
        return list(b.u("%d%s" % (n, SZ[at])))
    return b.u(SZ[t])[0]


def header(url):
    b = Buf(url)
    magic = b.read(4)
    assert magic == b"GGUF", magic
    ver, nt, nkv = b.u("IQQ")
    kv = {}
    for _ in range(nkv):
        k = val(b, 8)
        t, = b.u("I")
        kv[k] = val(b, t)
    ts = {}
    for _ in range(nt):
        name = val(b, 8)
        nd, = b.u("I")
        dims = list(b.u("%dQ" % nd))
        typ, off = b.u("IQ")
        ts[name] = (typ, dims, off)
    align = int(kv.get("general.alignment", 32))
    ds = (b.p + align - 1) // align * align
    return kv, ts, ds


loc = {}
for line in open(PACK):
    f = line.split()
    if f[0] == "file":
        loc.setdefault("_files", {})[int(f[1])] = f[2]
    elif f[0] == "t":
        loc[f[1]] = (f[2], int(f[3]), int(f[4]), int(f[5]), [int(x) for x in f[6:]])
mdir = "/mnt/models/ergo-hj/"


def local(name, rel, n):
    dt, fi, off, nb, dims = loc[name]
    fn = loc["_files"][fi]
    fn = fn if fn.startswith("/") else mdir + fn
    with open(fn, "rb") as f:
        f.seek(off + rel)
        return f.read(n)


where = {}
for s in SHARDS:
    kv, ts, ds = header(REPO + s)
    for name, (typ, dims, off) in ts.items():
        if "exp_probs_b" in name or "ffn_gate_inp" in name:
            where[name] = (s, typ, dims, ds + off)
    print(s, len(ts), "tensors", flush=True)

kept = {}
bad = 0
for li in range(1, 64):
    bn, gn = "blk.%d.exp_probs_b.bias" % li, "blk.%d.ffn_gate_inp.weight" % li
    s, typ, dims, a = where[bn]
    assert typ == 0, (bn, typ)
    k = dims[0]
    tb = struct.unpack("<%df" % k, fetch(REPO + s, a, 4 * k))
    ob = struct.unpack("<256f", local(bn, 0, 1024))
    idx = {}
    for e, v in enumerate(ob):
        idx.setdefault(v, []).append(e)
    ids = []
    for j, v in enumerate(tb):
        c = idx.get(v, [])
        if len(c) != 1:
            ids.append(None)
        else:
            ids.append(c[0])
    amb = [j for j, e in enumerate(ids) if e is None]
    # ambiguous or unmatched ones: by router rows (first 64 values)
    gs, gt, gd, ga = where[gn]
    assert gt in (0, 30) and gd[0] == 8192, (gn, gt, gd)
    es = 4 if gt == 0 else 2   # (F32 or BF16 router rows)
    rowb = 8192 * es
    def trow(j):
        r = fetch(REPO + gs, ga + j * rowb, 64 * es)
        if es == 4:
            return struct.unpack("<64f", r)
        return [struct.unpack("<f", bytes(2) + r[2 * i:2 * i + 2])[0] for i in range(64)]
    def orow(e):
        return struct.unpack("<64f", local(gn, e * 8192 * 4, 256))
    def same(a, b):
        return all(abs(x - y) <= abs(y) / 128 + 1e-30 for x, y in zip(a, b))
    for j in amb:
        r = trow(j)
        c = [e for e in range(256) if same(r, orow(e))]
        if len(c) == 1:
            ids[j] = c[0]
    if None in ids or len(set(ids)) != k:
        print("layer %d: %d of %d unmatched" % (li, ids.count(None), k), flush=True)
        bad += 1
    # check a sample on router rows
    for j in random.sample(range(k), min(4, k)):
        if ids[j] is None:
            continue
        if not same(trow(j), orow(ids[j])):
            print("layer %d: row %d -> %d router mismatch" % (li, j, ids[j]), flush=True)
            bad += 1
    kept[li] = ids
    print("layer %d: %d kept, %d by router rows" % (li, k, len(amb)), flush=True)

with open(OUT, "w") as o:
    for li in range(1, 64):
        o.write("%d %s\n" % (li, ",".join(str(e) for e in kept[li] if e is not None)))
print("wrote", OUT, "experts", sum(len(v) for v in kept.values()), "problems", bad)
