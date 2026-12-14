#!/usr/bin/env python3
# mkprio.py <out> <stats.tsv>...: maya-ergo priority file from routing stats - per layer, the experts by picks (most
# first; ties by summed router weight), so VRAM, then the pinned pool, take the most used experts
import csv, sys
picks, w = {}, {}
for f in sys.argv[2:]:
    for r in csv.DictReader(open(f), delimiter="\t"):
        k = (int(r["layer"]), int(r["expert"]))
        picks[k] = picks.get(k, 0) + int(r["picks"]); w[k] = w.get(k, 0.0) + float(r["w_sum"])
layers = sorted({l for l, _ in picks})
with open(sys.argv[1], "w") as o:
    for l in layers:
        es = sorted((e for (ll, e) in picks if ll == l), key=lambda e: (-picks[(l, e)], -w[(l, e)], e))
        o.write("%d %s\n" % (l, ",".join(map(str, es))))
print("%d layers, %d picks from %s" % (len(layers), sum(picks.values()), " ".join(sys.argv[2:])))
