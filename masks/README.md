# Expert masks for DeepSeek-V4.1-Flash (experimental)

A mask lists the routed experts kept in each layer. `tools/ds4/pack_gguf.py --experts` makes a smaller "Coder" pack
from it that reads the kept experts straight from the full model's GGUF files: no pruned copy of the model is written.
Every layer keeps the same number of experts, out of 384.

    python3 tools/ds4/pack_gguf.py --model <full GGUF folder> --experts masks/deepseek-v4.1-flash/<mask>.json --out <pack>

Other options (`--shards`, `--engram`, `--without`, `--drafter`) are as for a pack without a mask.

## Masks

| Mask | Kept | Coverage | Lowest layer | Source |
|---|---|---|---|---|
| `1017-ista192` | 192 | 65.6% | 57.6% | ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF |
| `1017-patrick192` | 192 | 59.3% | 52.9% | patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-domain-masks (A192) |
| `1017-patrick-gamedev` | 192 | 63.7% | 56.7% | the same repo (masks/gamedev) |
| `1017-onprem210` | 210 | 81.2% | 73.4% | onprem-ai/deployment-catalog on GitHub (keep210-coder.json), ranked on coding |
| `mix-ista-prof210` | 210 | 79.0% | 73.4% | ours: ISTA's 192 + the 18 most routed others |
| `mix-ista-prof224` | 224 | 84.1% | 79.3% | ours: ISTA's 192 + the 32 most routed others |
| `1214-blaze224` | 224 | 60.3% | 51.8% | Blaze-Workshop/DeepSeek-V4.1-Flash-1214-Coder-GGUF (E224; its author marks the build as not ready) |
| `1017-coderplus240` | 240 | 82.2% | 77.5% | darrellbest/DeepSeek-V4.1-Flash-1017-CoderPlus240-GGUF |
| `mix-ista-prof256` | 256 | 91.4% | 86.8% | ours: ISTA's 192 + the 64 most routed others |
| `1017-buckhu256` | 256 | 72.6% | 58.9% | BUCKHU/DeepSeek-V4.1-Flash-1017-Uncensored-REAP256-4bit |
| `1214-kryat256` | 256 | 70.1% | 58.4% | kryat/DeepSeek-V4.1-Flash-1214-REAP-256E-EXL3-2.9bpw |

**Coverage** is the share of the full model's expert picks that the mask keeps (mean of the 40 layers), counted with
`data/expert-profile-ds4.bin`. It is a rough guide and not a quality score. The mixes were chosen with that same
profile, so their coverage is flattered. A random mask covers about 50% at 192, 58% at 224
and 67% at 256.

## What was tested

- `1017-ista192` on the 1017 checkpoint (UD-Q4_K_XL, 4x MI50): runs, same speed as the pruned Coder GGUF.
- `1017-ista192`, `1017-coderplus240` and `mix-ista-prof224` on 1214: packs made from the real file headers and router
  rows are accepted by `--pack-info`. The model itself has not been run with them.
- The other masks have not been run. No answer quality was measured here for any of them.

The 1017 masks are meant to be usable on 1214: in 10 sampled layers every expert's router row still matches its own
number. Whether they are as good there as on 1017 is open.

`1214-kryat256` and `1214-blaze224` were recovered by matching those models' router rows to the full model's.

## Licences

The masks are lists of expert numbers, credited to the sources above. Those sources are marked MIT by their authors,
except `1017-onprem210` and `1214-blaze224`, whose repos state no licence. Only the layout of the files was changed.
