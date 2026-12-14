#!/usr/bin/env python3
"""tools/ergo/expert_mask.py - view and edit maya-ergo's expert mask (the pack's expert-mask.txt, or any MAYA_ERGO_ONLY
file).  The format: a line "<layer> e,e,..." lists the routable experts of that layer; a layer without a line keeps all
of its experts.  Masked experts are never routed to and are neither loaded into VRAM nor pooled in RAM, so a change
takes effect when the server restarts.  Every edit writes <mask>.bak first.

  expert_mask.py show    <mask> [layer]            per-layer counts (or one layer's list)
  expert_mask.py add     <mask> <layers> <experts>  make experts routable   (layers: 5 | 3-9 | all; experts: 7,12,40-45)
  expert_mask.py remove  <mask> <layers> <experts>  mask experts out
  expert_mask.py unmask  <mask> <layers>            drop the layers' lines: all their experts routable
  expert_mask.py from-stats <out> (--per-layer N | --coverage F) <stats.tsv>...
        a new mask from MAYA_ERGO_STATS files (run the server with MAYA_ERGO_STATS=<file> on your own prompts):
        per layer the N most picked experts, or the fewest covering the share F (e.g. 0.98) of the layer's picks
  expert_mask.py add-stats <mask> --min-picks N <stats.tsv>...
        add to a mask every expert picked at least N times in the stats (keeps what is there)
"""
import csv
import os
import shutil
import sys

N_LAYERS, N_EXP = 64, 256


def parse_set(spec, hi):
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part == "all":
            out.update(range(hi))
        elif "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    bad = [x for x in out if x < 0 or x >= hi]
    if bad:
        sys.exit("out of range (0-%d): %s" % (hi - 1, bad[:5]))
    return out


def load(path):
    m = {}
    if os.path.exists(path):
        for line in open(path):
            f = line.split()
            if len(f) == 2:
                m[int(f[0])] = set(map(int, f[1].split(",")))
    return m


def save(path, m):
    if os.path.exists(path):
        shutil.copy2(path, path + ".bak")
    with open(path, "w") as o:
        for li in sorted(m):
            o.write("%d %s\n" % (li, ",".join(map(str, sorted(m[li])))))


def read_stats(files):
    picks = {}
    for f in files:
        for r in csv.DictReader(open(f), delimiter="\t"):
            k = (int(r["layer"]), int(r["expert"]))
            picks[k] = picks.get(k, 0) + int(r["picks"])
    return picks


def main(a):
    if len(a) < 2:
        sys.exit(__doc__)
    cmd, path = a[0], a[1]
    if cmd == "show":
        m = load(path)
        if len(a) > 2:
            li = int(a[2])
            print("layer %d: %s" % (li, "all %d experts (no line)" % N_EXP if li not in m else
                                    "%d experts: %s" % (len(m[li]), ",".join(map(str, sorted(m[li]))))))
            return
        tot = sum(len(v) for v in m.values()) + (N_LAYERS - 1 - len([l for l in m if l > 0])) * N_EXP
        print("%s: %d layers listed; routable experts %d of %d (%.0f%%), %.1f GB of experts at 16 MB each" %
              (path, len(m), tot, (N_LAYERS - 1) * N_EXP, 100.0 * tot / ((N_LAYERS - 1) * N_EXP), tot * 16 / 1024))
        for li in range(1, N_LAYERS):
            n = len(m[li]) if li in m else N_EXP
            print("  layer %2d: %3d%s" % (li, n, "" if li in m else " (all)"), end="\n" if li % 4 == 0 else "")
        print()
    elif cmd in ("add", "remove"):
        m = load(path)
        layers, ex = parse_set(a[2], N_LAYERS), parse_set(a[3], N_EXP)
        for li in sorted(layers):
            if li == 0:
                continue  # (layer 0 is dense)
            cur = m.get(li, set(range(N_EXP)))
            m[li] = cur | ex if cmd == "add" else cur - ex
            if len(m[li]) == N_EXP:
                del m[li]
        save(path, m)
        print("%s: %s experts %s in %d layers" % (path, cmd, a[3], len(layers)))
    elif cmd == "unmask":
        m = load(path)
        for li in parse_set(a[2], N_LAYERS):
            m.pop(li, None)
        save(path, m)
        print("%s: layers %s unmasked" % (path, a[2]))
    elif cmd == "from-stats":
        how, val, files = a[2], float(a[3]), a[4:]
        picks = read_stats(files)
        m = {}
        for li in range(1, N_LAYERS):
            order = sorted(range(N_EXP), key=lambda e: (-picks.get((li, e), 0), e))
            if how == "--per-layer":
                m[li] = set(order[:int(val)])
            else:
                tot = sum(picks.get((li, e), 0) for e in range(N_EXP)) or 1
                acc, keep = 0, set()
                for e in order:
                    if acc >= val * tot:
                        break
                    keep.add(e)
                    acc += picks.get((li, e), 0)
                m[li] = keep
        save(path, m)
        main(["show", path])
    elif cmd == "add-stats":
        n, files = int(a[3]), a[4:]
        m = load(path)
        added = 0
        for (li, e), c in read_stats(files).items():
            if c >= n and li in m and e not in m[li]:
                m[li].add(e)
                added += 1
        save(path, m)
        print("%s: %d experts added" % (path, added))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
