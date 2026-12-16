# maya-ergo on AMD MI50: Docker image

Amazon's **Ergo** (1.1T-parameter MoE, 64 layers, 256 experts top-8) on **AMD Instinct MI50 / MI60 (gfx906)**, with
maya's mm3 engine, an OpenAI-compatible API on port 8080. The image holds the engine (ROCm 7.2.1 runtime inside), the
server, the pack for [HumanjavaEnterprises/Ergo-upstream-GGUF](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF)'s
`Ergo-IQ2_XXS-onecard` files, and the tools to make a pack for another Ergo GGUF. **The weights are not in the image.**

**The expert mask is on by default.** It keeps 10,552 of the 16,128 routed experts (65%), the ones code and chat
prompts route to. That makes the weights ~200 GB instead of ~290 GB, so on 4× MI50 + 96 GB RAM everything sits in
VRAM or pinned RAM. Turn it off with `-e ERGO_MASK=off` for the full model when you have the memory.

## Help us test: 3 commands

You need Linux with the `amdgpu` driver, Docker, MI50 / MI60 GPUs, ~270 GB of disk for the model, and as much RAM as
you have (see the sizing below). Nothing else: the ROCm runtime, the engine and the tools are in the image.

```bash
IMG=2archimedes/maya-ergo:mi50
M=/data/ergo                    # where the model's files go (265 GB)
GPU="--device /dev/kfd --device /dev/dri --group-add video --ulimit memlock=-1 --security-opt seccomp=unconfined"

# 1. the model's files (resumable: run it again if it stops; SHA-256 checked at the end)
mkdir -p $M && docker run --rm -v $M:/models $IMG download

# 2. check the setup: GPUs, RAM, memlock, files, where the weights will go, the speed to expect, what to fix
docker run --rm $GPU -v $M:/models:ro $IMG doctor

# 3. the test: loads the model (~10 min), runs 9 prompts (one a long prompt for PP), writes a report
docker run --rm $GPU -v $M:/models:ro -v $PWD:/data $IMG bench
```

**Send us** the `ergo-report-<date>.md` file that step 3 writes in the current directory: open an issue at
https://github.com/2archimedes/project-maya-ergo/issues and paste the file (or attach it). It holds
the hardware, the settings, where the weights were placed, the speed of each prompt, the answers, and the engine's
last log lines if anything failed. If a step fails, send its output instead (`... 2>&1 | tee ergo-log.txt`).

Some distributions also need the render group: add `--group-add $(getent group render | cut -d: -f3)` to `GPU`.
To try other settings, add them to the `bench` command, e.g. `-e ERGO_CPU=0` or `-e ERGO_MASK=off` (table below).

## Running the API

```bash
docker run -d --name ergo $GPU -v $M:/models:ro -p 8080:8080 $IMG
docker logs -f ergo        # "engine ready" after the load (~10 min), then the API is up
```

If you already have the GGUF files (e.g. from `hf download HumanjavaEnterprises/Ergo-upstream-GGUF --include
"Ergo-IQ2_XXS-onecard-*"`), mount their directory as `/models`; `download` only checks them.

Ask it:

```bash
curl -s http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "ergo", "max_tokens": 512, "temperature": 0,
  "messages": [{"role": "user", "content": "Write a Python function that checks for palindromes."}]}'
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://localhost:8080/v1", api_key="none")
for ch in c.chat.completions.create(model="ergo", stream=True, temperature=0,
                                    messages=[{"role": "user", "content": "Explain Python's GIL in 3 sentences."}]):
    print(ch.choices[0].delta.content or "", end="", flush=True)
```

## Settings (`-e NAME=value`)

| Setting | Default | What it does |
|---|---|---|
| `ERGO_MASK` | `default` | `default`: the image's expert list. `off`: every expert, the full model. A path: your own mask file. |
| `ERGO_CPU` | `1` | **CPU MoE**: the experts held in the pinned RAM pool are computed on the CPU instead of copied to a GPU. `0`: copy them (DMA) to the GPU. |
| `ERGO_CPU_THREADS` | one per physical core | CPU MoE threads. Lower it to leave cores free. |
| `ERGO_CPU_PIN` | `1` | Pin the CPU MoE threads, one per physical core (0: unpinned). |
| `ERGO_POOL_GB` | auto | Cap on the pinned RAM pool. Auto: free RAM minus a headroom (a fifth of the RAM, 8-24 GB). |
| `ERGO_HEADROOM_GB` | auto | RAM left free beside the pool. |
| `ERGO_PIN_POOL` | `1` | `0`: no pinned pool; experts outside VRAM are read from the files (slow). |
| `ERGO_GPUS` | all | GPUs to use, e.g. `0,1,2,3`. Layers are split evenly across them. |
| `ERGO_CTX` | `8192` | Context length. The KV cache (BF16) costs ~0.25 MB a position, taken from VRAM that would hold experts. |
| `ERGO_LOOKUP` | `3` | Prompt lookup (speculative decoding from the prompt): `0` off. Helps edits / refactors 20-30%; free otherwise. |
| `ERGO_GV` | `1` | The tuned dense GEMV kernels (attention, shared expert, head). `0`: maya's generic ones. |
| `ERGO_FAST` | `1` | The fast one-token decode path. `0`: the prompt path for every forward. |
| `ERGO_THINKING` | `0` | Default reasoning mode. A request can set `chat_template_kwargs: {"enable_thinking": true}`. |
| `ERGO_MAX_TOKENS` | `4096` | Default `max_tokens` of a request. |
| `ERGO_API_KEY` | none | Require `Authorization: Bearer <key>`. |
| `ERGO_MODEL_NAME` | `ergo` | The model id the API reports. |
| `ERGO_PACK` | auto | A pack directory: `/models/maya-ergo` if there is one, else the image's (HJ IQ2_XXS, weights in `/models`). |
| `ERGO_PRIORITY` | image's | Expert placement order (the most used first into VRAM). |
| `ERGO_STATS` | none | Write routing statistics (TSV) to this path: input for your own mask. |
| `ERGO_PROF` | none | `1`: per-token GPU timing in the log every 32 tokens. |
| `ERGO_EXTRA_ARGS` | none | Extra `maya-ergo` flags. |

## Sizing for your hardware

Where the weights go: the dense part (~30 GB: attention, shared expert, embeddings, head) is split across the GPUs;
the routed experts fill the rest of VRAM, then the **pinned RAM pool**, then are read from disk (slow). Keep the
experts out of the "disk" column for good speed.

Experts in the IQ2_XXS / IQ1_M quant: 16 MB each. Masked: ~169 GB of experts. Full: ~258 GB.

| GPUs (32 GB) | Experts in VRAM (approx.) | Masked: pool needed | Full model: pool needed |
|---|---|---|---|
| 2 | ~30 GB | ~140 GB, so ~176 GB+ RAM | ~228 GB, so ~264 GB+ RAM |
| 3 | ~63 GB | ~106 GB, so ~140 GB+ RAM | ~195 GB, so ~228 GB+ RAM |
| 4 | ~97 GB | ~72 GB, so **~96-128 GB RAM** | ~161 GB, so ~196 GB+ RAM |
| 6 | ~160 GB | ~10 GB | ~98 GB, so ~128 GB+ RAM |
| 8 | ~225 GB | none | ~33 GB |

- **The pool needs pinned memory**: `--ulimit memlock=-1`. The amdgpu driver also caps pinned memory (the KFD
  system-memory limit, roughly RAM minus ~30 GB on a 96 GB box). The pool stops where the driver refuses it, and the
  rest of the experts are read from disk. Do not raise the limit with `amdgpu.no_system_mem_limit=1` past what the RAM
  can hold: GPUs hung in our tests when the pool went past it.
- **CPU MoE** (`ERGO_CPU=1`) pays off when many experts live in the pool. It scales with physical cores
  (hyper-threads do not help). On 2× Xeon E5-2680 v4 (28 cores): ~0.6 ms an expert, ~60-80 pool experts a token.
  With a weak CPU and few cores, try `ERGO_CPU=0`.
- **More context** (`ERGO_CTX=32768`) costs ~8 GB of VRAM, i.e. ~500 experts moved to RAM.
- **Fewer GPUs than layers' worth of VRAM**: with 2 GPUs and 128 GB RAM, the masked model runs, part from disk, at
  roughly 1 s+ a token. An NVMe drive helps.

## Speed: our reference, and comparing settings on your hardware

### Reference run (the defaults = our fastest setup)

4× MI50 32 GB (PCIe 3.0 x8-x16 to the CPU) · 2× Xeon E5-2680 v4 (28 cores) · 94 GB DDR4-2133 · model on a SATA SSD (Samsung 860 EVO).
Image defaults: the **stripped model** (the expert mask: 10552 of 16128 experts), CPU MoE with pinned threads, the
tuned GEMV kernels, fast decode, prompt lookup 3, context 8192.

```bash
docker run --rm $GPU -v $M:/models:ro -v $PWD:/data -e ERGO_NOTE="<your CPU, RAM type, disk>" $IMG bench
```

| | Speed |
|---|---|
| **PP** (prompt processing, a 1925-token prompt) | **14.8 tokens/s** |
| **TG** (generation, median of the short prompts) | **8.3 tokens/s** (0.12 s/token) |
| TG on a code edit, with prompt lookup | 9.4 tokens/s (up to 11.5 on longer edits) |
| Load (SATA SSD, 65 GB pinned pool) | 535 s |
| Placement | 6217 experts in VRAM (93 GB), 4335 in the pinned RAM pool (65 GB), none from disk |

```
RESULT | maya-ergo-e29cd6ed | 4x gfx906 | 28 cores, 94 GB RAM | mask=default CPU=1 CPU_PIN=1 GV=1 --max-context 8192 --suffix-draft 3 | load 535 s | PP 14.8 tok/s | TG 8.3 tok/s | TG edit 9.4 tok/s | reference: 2x Xeon E5-2680 v4, 6x DDR4-2133, SATA SSD
```

Older measurements on the same box (an earlier build, before fast decode and GEMV): CPU MoE took the stripped model
from 0.30 to 0.21 s/token against copying experts to the GPU (`ERGO_CPU=0`); the full model (`ERGO_MASK=off`, part
read from disk): 1.3-1.5 s/token.

What limits what: **TG** = the CPU (MoE on the pool's experts: cores, memory bandwidth) plus the GPUs' VRAM bandwidth;
**PP** = PCIe (a prompt's pool experts are copied to the GPUs) - so the PCIe generation and lanes per GPU matter most.

### Compare settings: one bench a setting

Every `bench` prints a `RESULT` line. Run it with the defaults first, then once for each setting you want to try (add
the `-e` to the command above; each run reloads the model, ~10 min on SATA):

| Try | `-e` | What it tests / where it may win |
|---|---|---|
| Defaults | (none) | your baseline |
| GPU instead of CPU MoE | `ERGO_CPU=0` | weak or few-core CPUs, slow RAM, fast PCIe 4.0 |
| Fewer CPU MoE threads | `ERGO_CPU_THREADS=16` | many cores on one memory controller (bandwidth-bound) or SMT-heavy CPUs |
| Unpinned threads | `ERGO_CPU_PIN=0` | other load on the box, unusual NUMA layouts |
| Generic GEMV | `ERGO_GV=0` | a check of the tuned kernel on your GPUs (should be slower) |
| No prompt lookup | `ERGO_LOOKUP=0` | TG without speculation (it should help edits, cost nothing elsewhere) |
| The full model | `ERGO_MASK=off` | quality and speed with every expert (needs ~90 GB more RAM, see sizing) |
| Smaller pool | `ERGO_POOL_GB=40` | how speed falls when experts are read from disk (low-RAM boxes) |
| Longer context | `ERGO_CTX=32768` | the cost of ~8 GB of VRAM moved from experts to the KV cache |

**Report** each run's `RESULT` line (and the report file of the defaults run) in one issue titled e.g.
`bench: 8x MI50, EPYC 7K62, 256 GB` at https://github.com/2archimedes/project-maya-ergo/issues - with `ERGO_NOTE`
saying your CPU, RAM type/speed, disk and PCIe (e.g. "EPYC 7K62, 8x DDR4-3200, NVMe, PCIe 4.0 x16"). We collect them to
see which hardware gains from which setting.

The first request after the load is slow (warm-up; `bench` sends one first). Later turns of a chat reuse the cached
prompt prefix.

## The expert mask

A mask file has a line per layer: `<layer> e,e,e,...`, the routable experts of that layer. A layer without a line
keeps all 256. Masked experts are never routed to, and they are not loaded at all. Changes apply on restart.

```bash
IMG=2archimedes/maya-ergo:mi50; V="-v /data/ergo:/models:ro -v ergo-data:/data"
docker run --rm $V $IMG mask show /opt/maya-ergo/masks/expert-mask-ergo.txt     # per-layer counts
docker run --rm $V $IMG cp /opt/maya-ergo/masks/expert-mask-ergo.txt /data/my-mask.txt
docker run --rm $V $IMG mask add    /data/my-mask.txt 5-9 12,40-45   # make experts usable in layers 5-9
docker run --rm $V $IMG mask remove /data/my-mask.txt all 7          # drop expert 7 everywhere
docker run --rm $V $IMG mask unmask /data/my-mask.txt 1-4            # layers 1-4: all experts
# run with it:  -e ERGO_MASK=/data/my-mask.txt
```

**A mask for your own workload:** run once with the mask off and `-e ERGO_STATS=/data/stats.tsv`, send your typical
prompts, then build a mask from what they used:

```bash
docker run --rm $V $IMG mask from-stats /data/my-mask.txt --coverage 0.98 /data/stats.tsv   # 98% of the picks
docker run --rm $V $IMG mask from-stats /data/my-mask.txt --per-layer 160 /data/stats.tsv   # or N a layer
docker run --rm $V $IMG mask add-stats /opt/maya-ergo/masks/expert-mask-ergo.txt --min-picks 3 /data/stats.tsv
```

(`add-stats` writes the file it is given: copy the image's mask to `/data` first, as above.)

## Another Ergo quant (higher quality, another IQ2)

The image's pack fits the `Ergo-IQ2_XXS-onecard` files only (it holds their tensor offsets). For another Ergo GGUF set,
build a pack once (a few seconds, no weights copied), then point the server at it:

```bash
docker run --rm -v /data/ergo-q3:/models:ro -v ergo-data:/data $IMG pack --model /models --out /data/packs/q3
docker run -d ... -v /data/ergo-q3:/models:ro -v ergo-data:/data -e ERGO_PACK=/data/packs/q3 $IMG
```

The image's mask and placement order apply to any Ergo quant (expert numbers are the same). Supported types:

- **Routed experts**: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_K-Q6_K, Q8_0.
- **Dense matrices**: Q8_0 gets the tuned GEMV kernels. Other types run on maya's generic kernels (slower).

The memory per expert grows with the quant. Scale the sizing table:

| Expert quant | MB / expert | Masked experts | Full experts |
|---|---|---|---|
| IQ1_M + IQ2_XXS (this image's) | 16 | 169 GB | 258 GB |
| IQ2_XS | ~19 | ~205 GB | ~313 GB |
| IQ2_S | ~21 | ~222 GB | ~339 GB |
| IQ3_XXS | ~26 | ~271 GB | ~415 GB |
| IQ4_XS / Q4_K | ~36-38 | ~380-400 GB | ~580-610 GB |

Only the `Ergo-IQ2_XXS-onecard` set has been tested.

## The API

- `POST /v1/chat/completions`
  - Supported: `messages`, `tools` (Ergo's native tool calls come back as `tool_calls`), `stream`, `max_tokens`, `stop`.
    With tools, give a system message that tells the model to call them ("When a tool can answer, call it."); the
    default system prompt makes it answer by itself more often.
  - Sampling: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`,
    `repetition_penalty`.
  - Reasoning: `chat_template_kwargs.enable_thinking` puts the reasoning into `reasoning_content`.
  - `suffix_draft: 0|1` sets prompt lookup for that one request.
- `POST /v1/completions`: raw prompt text; control tokens such as `<ctrl0>` are parsed.
- `GET /v1/models`, `GET /health`.
- `usage.timings` reports prefill / decode ms, tokens/s, and the prompt lookup's kept / drafted tokens.
- One request runs at a time; others wait.
- For code, `temperature: 0` (greedy) works best at this low quant.

## Licenses

The engine is maya's (`/opt/maya-ergo/LICENSE.maya`). The weights, and the tokenizer and chat template taken from
them, are Amazon's under the Amazon Ergo Open-Weights License (`/opt/maya-ergo/LICENSE.ergo-model.md`), which applies
to your use of the model.
