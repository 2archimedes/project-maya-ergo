#!/usr/bin/env python3
"""docker/ergo/ergo_tool.py - the image's helpers for testers (the entrypoint runs them with the pack it chose):

  download  the model's files into /models (resumable, SHA-256 checked against the repository's SHA256SUMS)
  doctor    what the container sees (GPUs, RAM, CPU, memlock, files) and where the weights will go: what to fix
  bench     load the model, run a fixed set of prompts, write a report (Markdown) to paste into an issue

Standard library only.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import platform
import resource
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("ERGO_ROOT", "/opt/maya-ergo"))
GB = 1 << 30
KV_POS_BYTES = 64 * 8 * 128 * 2 * 2          # Ergo's KV cache (BF16): 64 layers x 8 heads x 128 x K, V
GPU_RESERVE = 1.6 * GB                       # a GPU's buffers, staging slots and free margin (measured: ~1.5-2 GB)


def say(*a):
    print("[ergo]", *a, file=sys.stderr, flush=True)


def human(b: float) -> str:
    return f"{b / GB:.1f} GB"


# ------------------------------------------------------------------ the machine
def physical_cores() -> int:
    seen, phys, core = set(), None, None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
            elif not line.strip():
                if core is not None:
                    seen.add((phys, core))
                phys = core = None
    except OSError:
        pass
    return len(seen) or os.cpu_count() or 1


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "?"


def meminfo() -> dict:
    m = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            m[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return m


def read(p, default="?"):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return default


def gpus() -> list[dict]:
    """The KFD's GPU nodes (gfx target, compute units) with the VRAM of the matching DRM card."""
    cards = {}
    for d in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        if "-" in Path(d).parent.name or read(f"{d}/vendor", "") != "0x1002":
            continue
        cards[Path(d).resolve().name] = {"device": read(f"{d}/device"), "vram": int(read(f"{d}/mem_info_vram_total", "0") or 0)}
    out = []
    for n in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*"), key=lambda p: int(Path(p).name)):
        props = dict(l.split()[:2] for l in read(f"{n}/properties", "").splitlines() if len(l.split()) >= 2)
        if int(props.get("simd_count", "0")) == 0:
            continue
        gfx = int(props.get("gfx_target_version", "0"))
        g = {"node": int(Path(n).name), "gfx": f"gfx{gfx // 10000}{(gfx // 100) % 100:x}{gfx % 100:x}" if gfx else "?",
             "cus": int(props.get("simd_count", "0")) // 4, "vram": 0, "device": "?"}
        # the DRM card of this node: by its PCI location
        loc = int(props.get("location_id", "0"))
        dom = int(props.get("domain", "0"))
        bdf = f"{dom:04x}:{loc >> 8 & 0xff:02x}:{loc >> 3 & 0x1f:02x}.{loc & 7}"
        if bdf in cards:
            g.update(vram=cards[bdf]["vram"], device=cards[bdf]["device"], pci=bdf)
        out.append(g)
    visible = os.environ.get("ROCR_VISIBLE_DEVICES")
    if visible:
        keep = [int(x) for x in visible.split(",") if x.strip().isdigit()]
        out = [g for i, g in enumerate(out) if i in keep]
    return out


def machine() -> dict:
    mem = meminfo()
    ml = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    return {
        "cpu": cpu_model(), "cores": physical_cores(), "threads": os.cpu_count(),
        "numa_nodes": len(glob.glob("/sys/devices/system/node/node[0-9]*")),
        "ram": mem.get("MemTotal", 0), "ram_avail": mem.get("MemAvailable", 0),
        "memlock": "unlimited" if ml == resource.RLIM_INFINITY else ml,
        "kernel": platform.release(),
        "amdgpu_no_system_mem_limit": read("/sys/module/amdgpu/parameters/no_system_mem_limit"),
        "kfd": os.path.exists("/dev/kfd"), "render_nodes": len(glob.glob("/dev/dri/renderD*")),
        "gpus": gpus(),
        "image": os.environ.get("ERGO_IMAGE_VERSION", "?"),
    }


# ------------------------------------------------------------------ the model's weights
def pack_weights(pack: Path):
    """(dense bytes, {(layer, expert): bytes}, files) from the pack's tensors.txt."""
    dense, exp, files = 0, {}, []
    for line in open(pack / "tensors.txt"):
        f = line.split()
        if not f:
            continue
        if f[0] == "file":
            files.append(f[2])
        elif f[0] == "t":
            name, nbytes = f[1], int(f[5])
            if ".ffn_up_exps." in name or ".ffn_down_exps." in name:
                li, e = int(name.split(".")[1]), int(name.rsplit(".", 1)[1])
                exp[(li, e)] = exp.get((li, e), 0) + nbytes
            else:
                dense += nbytes
    return dense, exp, files


def mask_of(pack: Path):
    p = os.environ.get("MAYA_ERGO_ONLY")
    if p in ("off", "0", "none"):
        return None, "off (every expert)"
    path = Path(p) if p else pack / "expert-mask.txt"
    if not path.exists():
        return None, "none"
    keep = {}
    for line in open(path):
        f = line.split()
        if len(f) == 2:
            keep[int(f[0])] = {int(x) for x in f[1].split(",")}
    return keep, str(path)


def placement(m: dict, pack: Path, ctx: int):
    dense, exp, files = pack_weights(pack)
    keep, mdesc = mask_of(pack)
    used = {k: b for k, b in exp.items() if keep is None or k[0] not in keep or k[1] in keep[k[0]]}
    experts = sum(used.values())
    vram = sum(g["vram"] for g in m["gpus"])
    ngpu = len(m["gpus"])
    in_vram = max(0.0, min(experts, vram - dense - ngpu * GPU_RESERVE - ctx * KV_POS_BYTES))
    head = min(24 * GB, max(8 * GB, m["ram"] / 5))
    pool_budget = max(0, m["ram_avail"] - head)
    if os.environ.get("MAYA_ERGO_POOL_GB"):
        pool_budget = min(pool_budget, float(os.environ["MAYA_ERGO_POOL_GB"]) * GB)
    if m["amdgpu_no_system_mem_limit"] != "Y":
        # the driver's cap on pinned memory (the KFD system-memory limit, 15/16 of the RAM), of which the engine's
        # other buffers take ~25 GB (gpubox: the pool stopped at 63 GB of 94)
        pool_budget = min(pool_budget, max(0.0, m["ram"] * 15 / 16 - 25 * GB))
    if m["memlock"] != "unlimited" or os.environ.get("ERGO_PIN_POOL", "1") == "0":
        pool_budget = 0
    in_pool = min(experts - in_vram, pool_budget)
    on_disk = experts - in_vram - in_pool
    return {"dense": dense, "experts": experts, "n_experts": len(used), "n_all": len(exp), "mask": mdesc,
            "vram_total": vram, "in_vram": in_vram, "in_pool": in_pool, "on_disk": on_disk,
            "pool_budget": pool_budget, "files": files}


# ------------------------------------------------------------------ doctor
def doctor(a) -> int:
    m = machine()
    pack = Path(a.pack)
    ctx = int(os.environ.get("ERGO_CTX", "8192"))
    bad, warn = [], []
    print("maya-ergo doctor\n")
    print(f"image      {m['image']}")
    print(f"CPU        {m['cpu']}: {m['cores']} cores / {m['threads']} threads, {m['numa_nodes']} NUMA node(s)")
    print(f"RAM        {human(m['ram'])} total, {human(m['ram_avail'])} available")
    print(f"memlock    {m['memlock']}")
    print(f"kernel     {m['kernel']}; amdgpu no_system_mem_limit={m['amdgpu_no_system_mem_limit']}")
    print(f"/dev/kfd   {'yes' if m['kfd'] else 'NO'}; render nodes: {m['render_nodes']}")
    for i, g in enumerate(m["gpus"]):
        print(f"GPU {i}      {g['gfx']} {g['cus']} CUs, {human(g['vram'])} VRAM, PCI {g.get('pci', '?')} ({g['device']})")
    if not m["kfd"]:
        bad.append("no /dev/kfd in the container: add --device /dev/kfd --device /dev/dri --group-add video")
    if m["kfd"] and not m["gpus"]:
        bad.append("no AMD GPU found (KFD topology): is the amdgpu driver loaded on the host?")
    other = [g["gfx"] for g in m["gpus"] if g["gfx"] != "gfx906"]
    if other:
        bad.append(f"this image is built for gfx906 (MI50 / MI60 / Radeon VII); found {', '.join(other)}")
    if m["memlock"] != "unlimited":
        bad.append("memlock is limited: add --ulimit memlock=-1 (the pinned expert pool needs it)")
    if m["kfd"] and m["render_nodes"] == 0:
        bad.append("no /dev/dri render nodes: add --device /dev/dri")
    # the files
    missing = [f for f in pack_weights(pack)[2] if not (Path(a.models) / f).exists()]
    print(f"\npack       {a.pack_shown or pack} (weights in {a.models})")
    if missing:
        bad.append(f"{len(missing)} model file(s) missing in {a.models}: run `download` (see README) or mount the "
                   f"GGUF directory at /models")
    # where the weights go
    if m["gpus"]:
        p = placement(m, pack, ctx)
        print(f"mask       {p['mask']}: {p['n_experts']} of {p['n_all']} experts, {human(p['experts'])}")
        print(f"dense      {human(p['dense'])} (split across the GPUs)")
        print(f"placement  ~{human(p['in_vram'])} experts in VRAM, ~{human(p['in_pool'])} in the pinned RAM pool, "
              f"~{human(p['on_disk'])} read from disk (context {ctx})")
        disk_share = p["on_disk"] / max(1, p["experts"])
        if p["vram_total"] < p["dense"] + len(m["gpus"]) * GPU_RESERVE:
            bad.append(f"the GPUs' {human(p['vram_total'])} VRAM do not hold the dense part ({human(p['dense'])}): "
                       f"more GPUs are needed")
        elif disk_share > 0.02:
            tip = "add RAM or GPUs"
            if p["mask"].startswith("off"):
                tip += ", or keep the expert mask on (drop ERGO_MASK=off)"
            if ctx > 8192:
                tip += f", or a smaller ERGO_CTX ({ctx} costs {human(ctx * KV_POS_BYTES)} of VRAM)"
            warn.append(f"{disk_share:.0%} of the experts will be read from disk: expect ~1 s or more a token; {tip}")
        expect = ("~7-9 tokens/s (as 4x MI50 measured)" if disk_share <= 0.02 else
                  "~1-2 s a token" if disk_share < 0.3 else "several s a token")
        print(f"expected   {expect}")
    if m["cores"] < 8 and os.environ.get("MAYA_ERGO_CPU", "1") != "0":
        warn.append(f"only {m['cores']} CPU cores: CPU MoE may be slower than copying experts to the GPU; "
                    f"try -e ERGO_CPU=0")
    print()
    for b in bad:
        print("PROBLEM   ", b)
    for w in warn:
        print("WARNING   ", w)
    if not bad and not warn:
        print("OK: ready to run (`serve` for the API, `bench` for a test report)")
    return 1 if bad else 0


# ------------------------------------------------------------------ download
def http(url, headers=None, method="GET"):
    h = {"User-Agent": "maya-ergo-image"}
    if os.environ.get("HF_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    h.update(headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=h, method=method), timeout=60)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(a) -> int:
    base = f"https://huggingface.co/{a.repo}/resolve/{a.revision}/"
    out = Path(a.models)
    if not os.access(out, os.W_OK):
        say(f"{out} is not writable: mount it without :ro for the download (-v /path/to/gguf:/models)")
        return 2
    sums = {}
    try:
        for line in http(base + "SHA256SUMS").read().decode().splitlines():
            f = line.split()
            if len(f) == 2:
                sums[f[1]] = f[0]
    except urllib.error.URLError as e:
        say(f"no SHA256SUMS in {a.repo} ({e}): files are not checked")
    files = a.files or pack_weights(Path(a.pack))[2] + ["LICENSE.md"]
    for name in files:
        dst, part = out / name, out / (name + ".part")
        r = http(base + name, method="HEAD")
        total = int(r.headers.get("X-Linked-Size") or r.headers.get("Content-Length") or 0)
        if dst.exists() and (total == 0 or dst.stat().st_size == total):
            say(f"{name}: present")
        else:
            have = part.stat().st_size if part.exists() else 0
            say(f"{name}: {human(total)}" + (f", resuming at {human(have)}" if have else ""))
            r = http(base + name, {"Range": f"bytes={have}-"} if have else None)
            if have and r.status != 206:
                have = 0                                  # (no ranges: from the start)
            t0, done, last = time.time(), have, 0.0
            with open(part, "ab" if have else "wb") as f:
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    if time.time() - last > 10:
                        last = time.time()
                        rate = (done - have) / max(1e-6, last - t0)
                        eta = (total - done) / rate if rate > 0 and total else 0
                        say(f"  {name}: {human(done)} of {human(total)}, {rate / 1e6:.0f} MB/s, ~{eta / 60:.0f} min left")
            if total and part.stat().st_size != total:
                say(f"{name}: incomplete ({part.stat().st_size} of {total} bytes) - run download again to resume")
                return 1
            part.rename(dst)
        if name in sums and not a.no_verify:
            say(f"{name}: checking SHA-256")
            if sha256(dst) != sums[name]:
                say(f"{name}: SHA-256 MISMATCH - delete it and download again")
                return 1
    say("all files present" + ("" if a.no_verify else " and checked"))
    return 0


# ------------------------------------------------------------------ bench
PROMPTS = [
    ("code-palindrome", 256, {}, [
        {"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, ignoring "
                                    "case, spaces and punctuation. Include two example calls."}]),
    ("explain-list-tuple", 200, {}, [
        {"role": "user", "content": "In Python, what is the difference between a list and a tuple? Answer briefly."}]),
    ("sql", 200, {}, [
        {"role": "user", "content": "Write a SQL query that returns the 5 customers with the highest total order "
                                    "amount from tables customers(id, name) and orders(id, customer_id, amount)."}]),
    ("fix-js", 200, {}, [
        {"role": "user", "content": "Find the bug and fix it:\n```javascript\nfunction sum(a) {\n  let s;\n  for (const x "
                                    "of a) s += x;\n  return s;\n}\n```"}]),
    ("edit-rename (lookup)", 400, {}, [
        {"role": "user", "content": "Rename the variable `data` to `records` everywhere in this code and keep "
                                    "everything else unchanged. Return the full code.\n```python\ndef summarize(data):\n"
                                    "    total = 0\n    for row in data:\n        total += row[\"amount\"]\n    return "
                                    "total / len(data) if data else 0\n\ndef filter_rows(data, minimum):\n    return "
                                    "[row for row in data if row[\"amount\"] >= minimum]\n\ndef group_rows(data, key):\n"
                                    "    groups = {}\n    for row in data:\n        groups.setdefault(row[key], [])."
                                    "append(row)\n    return groups\n```"}]),
    ("russian", 150, {}, [
        {"role": "user", "content": "Объясни в двух предложениях, что такое рекурсия."}]),
    ("thinking", 600, {"chat_template_kwargs": {"enable_thinking": True}}, [
        {"role": "user", "content": "A train leaves at 14:35 and the trip takes 2 h 50 min. When does it arrive?"}]),
    ("tool-call", 150, {"tools": [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}, [
        {"role": "system", "content": "You are an assistant with tools. When a tool can answer, call it."},
        {"role": "user", "content": "What is the weather in Paris right now?"}]),
]


def long_prompt() -> list[dict]:
    """~1500 tokens of code (the image's own server, the same text in every report of an image) for the PP speed."""
    src = (ROOT / "server/ergo_server.py").read_text(encoding="utf-8")
    start = src.index("class Tokenizer")
    return [{"role": "user", "content": "Summarize in three short bullet points what this code does:\n```python\n" +
             src[start:start + 6000] + "\n```"}]


def summary(r: dict) -> dict:
    """PP: the long prompt's prompt tokens / prefill time; TG: the median decode speed of the short prompts."""
    res = {x["name"]: x for x in r["results"]}
    out = {}
    lp = res.get("long-prompt (PP)")
    if lp and lp["prefill_s"]:
        out["pp"] = lp["prompt_tokens"] / lp["prefill_s"]
        out["pp_tokens"] = lp["prompt_tokens"]
    tg = [x["tok_s"] for x in r["results"] if x["tok_s"] and x["name"] not in ("long-prompt (PP)", "thinking")
          and "lookup" not in x["name"]]
    if tg:
        out["tg"] = statistics.median(tg)
    if "edit-rename (lookup)" in res and res["edit-rename (lookup)"]["tok_s"]:
        out["tg_edit"] = res["edit-rename (lookup)"]["tok_s"]
    return out


def result_line(r: dict) -> str:
    m, s, st = r["machine"], summary(r), r["settings"]
    gpu = ", ".join(f"{n}x {k}" for k, n in collections.Counter(g["gfx"] for g in m["gpus"]).items()) or "no GPU"
    only = st.get("MAYA_ERGO_ONLY", "")
    mask = "off" if only == "off" else "default" if not only or "masks/expert-mask-ergo" in only else "custom"
    sets = f"mask={mask} " + " ".join(f"{k.replace('MAYA_ERGO_', '')}={st[k]}" for k in
                    ("MAYA_ERGO_CPU", "MAYA_ERGO_CPU_PIN", "MAYA_ERGO_GV", "MAYA_ERGO_POOL_GB")
                    if k in st)
    f = lambda k: f"{s[k]:.1f}" if k in s else "-"                      # noqa: E731
    return (f"RESULT | {m['image']} | {gpu} | {m['cores']} cores, {m['ram'] / GB:.0f} GB RAM | "
            f"{sets or 'defaults'} {' '.join(r['engine_args'])} | load {r.get('load_s', 0):.0f} s | "
            f"PP {f('pp')} tok/s | TG {f('tg')} tok/s | TG edit {f('tg_edit')} tok/s"
            + (f" | {r['note']}" if r.get("note") else ""))


def bench(a) -> int:
    m = machine()
    port = 18765
    env = dict(os.environ, ERGO_PORT=str(port), ERGO_HOST="127.0.0.1")
    say("starting the server (loading takes ~10 min on a SATA SSD; progress below)")
    t0 = time.time()
    srv = subprocess.Popen([sys.executable, str(ROOT / "server/ergo_server.py"), "--pack", a.pack,
                            "--engine", str(ROOT / "bin/maya-ergo"), "--"] + a.engine_args, env=env)
    url = f"http://127.0.0.1:{port}"
    report = {"machine": m, "settings": {k: v for k, v in sorted(os.environ.items())
                                         if k.startswith(("ERGO_", "MAYA_ERGO_"))
                                         and k not in ("ERGO_API_KEY", "ERGO_PORT", "ERGO_HOST", "ERGO_IMAGE_VERSION",
                                                       "ERGO_NOTE")},
              "engine_args": a.engine_args, "results": [], "errors": [],
              "note": os.environ.get("ERGO_NOTE", "")}
    try:
        while True:
            if srv.poll() is not None:
                report["errors"].append(f"the server exited ({srv.returncode}) while loading")
                break
            try:
                socket.create_connection(("127.0.0.1", port), timeout=2).close()
                break
            except OSError:
                time.sleep(5)
        report["load_s"] = time.time() - t0
        if not report["errors"]:
            say(f"loaded in {report['load_s']:.0f} s; running {len(PROMPTS)} prompts")
            info = json.load(urllib.request.urlopen(url + "/ergo/info", timeout=30))
            report["engine_info"] = info.get("engine_info", [])
            say("warm-up request")
            try:
                urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(
                    {"model": "ergo", "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]}).encode(),
                    {"Content-Type": "application/json"}), timeout=1800).read()
            except Exception as e:                        # noqa: BLE001
                report["errors"].append(f"warm-up: {e}")
            for name, max_tokens, extra, msgs in PROMPTS + [("long-prompt (PP)", 48, {}, long_prompt())]:
                body = dict({"model": "ergo", "temperature": 0, "max_tokens": max_tokens, "messages": msgs}, **extra)
                t = time.time()
                try:
                    r = urllib.request.urlopen(urllib.request.Request(
                        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}),
                        timeout=1800)
                    res = json.load(r)
                    ch = res["choices"][0]
                    u = res.get("usage", {})
                    tm = u.get("timings", {})
                    report["results"].append({
                        "name": name, "wall_s": time.time() - t, "prompt_tokens": u.get("prompt_tokens"),
                        "tokens": u.get("completion_tokens"), "prefill_s": tm.get("prefill_ms", 0) / 1000,
                        "tok_s": tm.get("tokens_per_second"), "kept": tm.get("lookup_kept"),
                        "drafted": tm.get("lookup_drafted"), "finish": ch.get("finish_reason"),
                        "answer": ch["message"].get("content") or "",
                        "reasoning": ch["message"].get("reasoning_content") or "",
                        "tool_calls": ch["message"].get("tool_calls")})
                    say(f"{name}: {u.get('completion_tokens')} tokens, {tm.get('tokens_per_second')} tokens/s")
                except Exception as e:                    # noqa: BLE001
                    report["errors"].append(f"{name}: {e}")
                    say(f"{name}: FAILED {e}")
            try:
                report["log_tail"] = json.load(urllib.request.urlopen(url + "/ergo/info", timeout=30)).get("log_tail", [])
            except Exception:                             # noqa: BLE001
                pass
    finally:
        if srv.poll() is None:
            srv.send_signal(signal.SIGINT)
            try:
                srv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                srv.kill()
    md = render(report)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    for d in ("/data", "/tmp"):
        if os.access(d, os.W_OK):
            p = Path(d) / f"ergo-report-{stamp}.md"
            p.write_text(md, encoding="utf-8")
            (Path(d) / f"ergo-report-{stamp}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
            say(f"report written to {p} (and .json)")
            break
    print(md)
    say(result_line(report))
    return 1 if report["errors"] else 0


def render(r: dict) -> str:
    m = r["machine"]
    L = [f"# maya-ergo report ({datetime.date.today()})", "",
         f"- **Image**: {m['image']}",
         f"- **GPUs**: " + (", ".join(f"{n}x {k}" for k, n in collections.Counter(
             f"{g['gfx']} {human(g['vram'])}" for g in m["gpus"]).items()) or "none"),
         f"- **CPU**: {m['cpu']}, {m['cores']} cores / {m['threads']} threads, {m['numa_nodes']} NUMA node(s)",
         f"- **RAM**: {human(m['ram'])} (memlock {m['memlock']}, amdgpu no_system_mem_limit "
         f"{m['amdgpu_no_system_mem_limit']}); kernel {m['kernel']}",
         f"- **Settings**: " + ", ".join(f"{k}={v}" for k, v in r["settings"].items()) +
         f"; engine flags: {' '.join(r['engine_args'])}",
         f"- **Load**: {r.get('load_s', 0):.0f} s"] + ([f"- **Note**: {r['note']}"] if r.get("note") else []) + [""]
    sm = summary(r)
    if sm:
        L += [(f"**PP {sm['pp']:.1f} tokens/s** ({sm['pp_tokens']}-token prompt) · " if "pp" in sm else "") +
              (f"**TG {sm['tg']:.2f} tokens/s** (median, short prompts)" if "tg" in sm else "") +
              (f" · TG edit with prompt lookup {sm['tg_edit']:.2f} tokens/s" if "tg_edit" in sm else ""), "",
              "```", result_line(r), "```", ""]
    pl = [l for l in r.get("engine_info", []) if any(k in l for k in ("expert mask", "pinned pool", "CPU lane",
                                                                       "CUDA", "experts:", "loaded"))]
    if pl:
        L += ["<details><summary>Placement</summary>", "", "```"] + pl + ["```", "</details>", ""]
    if r["results"]:
        L += ["| Prompt | Prompt tok | Out tok | Prefill s | Decode tok/s | Lookup kept/drafted | Finish |",
              "|---|---|---|---|---|---|---|"]
        for x in r["results"]:
            L.append(f"| {x['name']} | {x['prompt_tokens']} | {x['tokens']} | {x['prefill_s']:.1f} | {x['tok_s']} | "
                     f"{x['kept']}/{x['drafted']} | {x['finish']} |")
        L += ["", "<details><summary>Answers</summary>", ""]
        for x in r["results"]:
            L += [f"#### {x['name']}", ""]
            if x["reasoning"]:
                L += ["*reasoning:*", "", "```", x["reasoning"][:1500], "```"]
            if x["tool_calls"]:
                L += ["*tool calls:* `" + json.dumps([c["function"] for c in x["tool_calls"]], ensure_ascii=False) + "`"]
            L += ["", x["answer"][:2000], ""]
        L += ["</details>", ""]
    if r["errors"]:
        L += ["## Errors", ""] + [f"- {e}" for e in r["errors"]] + [""]
    if r.get("log_tail") and (r["errors"] or not r["results"]):
        L += ["<details><summary>Engine log (last lines)</summary>", "", "```"] + r["log_tail"][-80:] + ["```",
                                                                                                         "</details>"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["doctor", "download", "bench"])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--pack-shown", default=None)
    ap.add_argument("--models", default=os.environ.get("ERGO_MODELS", "/models"))
    ap.add_argument("--repo", default=os.environ.get("ERGO_REPO", "HumanjavaEnterprises/Ergo-upstream-GGUF"))
    ap.add_argument("--revision", default=os.environ.get("ERGO_REVISION", "main"))
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--no-verify", action="store_true")
    argv = sys.argv[1:]
    engine_args = argv[argv.index("--") + 1:] if "--" in argv else []   # (bench: maya-ergo's flags after --)
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    a.engine_args = engine_args
    sys.exit({"doctor": doctor, "download": download, "bench": bench}[a.cmd](a))


if __name__ == "__main__":
    main()
