#!/bin/bash
# docker/ergo/entrypoint.sh - maya-ergo's image.  Commands (the first argument):
#   serve      (default) the OpenAI-compatible API on :8080
#   doctor     check the setup: GPUs, RAM, memlock, model files, where the weights will go, what to fix
#   download   the model's files into /models (resumable, SHA-256 checked)
#   bench      load, run a fixed prompt set, write a report (Markdown + JSON in /data, also printed) for an issue
#   pack       <pack_gguf.py args>: a pack for another Ergo GGUF set (e.g. pack --model /models --out /data/packs/q3)
#   mask       <expert_mask.py args>: view / edit an expert mask
#   anything else runs as is (bash, ...)
# The ERGO_* settings (README.md) become maya-ergo's flags and MAYA_ERGO_* variables.
set -e
ROOT=/opt/maya-ergo
say() { echo "[ergo] $*" >&2; }

case "${1:-serve}" in
  pack) shift; exec python3 $ROOT/tools/ergo/pack_gguf.py "$@" ;;
  mask) shift; exec python3 $ROOT/tools/ergo/expert_mask.py "$@" ;;
  serve|doctor|info|download|bench) CMD=${1:-serve}; [ $# -gt 0 ] && shift ;;
  *) exec "$@" ;;
esac
[ "$CMD" = info ] && CMD=doctor

MODELS=${ERGO_MODELS:-/models}
# the pack: ERGO_PACK, else one built beside the model (/models/maya-ergo), else the image's own for
# HumanjavaEnterprises' Ergo-IQ2_XXS-onecard GGUF (its files expected in /models)
if [ -n "$ERGO_PACK" ]; then PACK=$ERGO_PACK
elif [ -f "$MODELS/maya-ergo/mm3.txt" ]; then PACK=$MODELS/maya-ergo
else PACK=$ROOT/packs/ergo-hj-iq2xxs; fi
[ -f "$PACK/mm3.txt" ] || { say "no pack at $PACK (mm3.txt)"; exit 2; }
# the weights: where the pack says, else in $MODELS (a pack made on the host names the host's path) - the engine runs
# from a copy of the pack (~10 MB, the container's /tmp) whose model_dir is where the files are
missing_in() { awk '$1=="file"{print $3}' "$PACK/tensors.txt" | while read -r f; do [ -f "$1/$f" ] || echo "$f"; done; }
MDIR=$(awk '$1=="model_dir"{print $2}' "$PACK/mm3.txt")
missing=$(missing_in "$MDIR")
if [ -n "$missing" ] && [ "$MDIR" != "$MODELS" ] && [ -z "$(missing_in "$MODELS")" ]; then MDIR=$MODELS; missing=""; fi
[ -n "$missing" ] && MDIR=$MODELS
RUNPACK=/tmp/ergo-pack
mkdir -p $RUNPACK && cp -r "$PACK"/. $RUNPACK/ && sed -i "s|^model_dir .*|model_dir $MDIR|" $RUNPACK/mm3.txt

if [ "$CMD" = download ]; then
  exec python3 $ROOT/server/ergo_tool.py download --pack $RUNPACK --models "$MODELS" "$@"
fi
if [ -n "$missing" ] && [ "$CMD" != doctor ]; then
  say "$(echo "$missing" | wc -l) model file(s) missing in $MDIR (the pack $PACK):"
  echo "$missing" | sed 's/^/[ergo]   /' >&2
  say "get them:  docker run --rm -v /path/to/gguf:/models <image> download   (265 GB, resumable)"
  say "then run with -v /path/to/gguf:/models:ro  - or build a pack for your own GGUF set: <image> pack --help"
  exit 2
fi

# the expert mask: default - the pack's expert-mask.txt, else the image's list (the same experts in every Ergo quant);
# off - every expert; a path - that file
case "${ERGO_MASK:-default}" in
  default) if [ ! -f "$RUNPACK/expert-mask.txt" ]; then export MAYA_ERGO_ONLY=$ROOT/masks/expert-mask-ergo.txt; fi
           MASK_DESC="default (${MAYA_ERGO_ONLY:-$PACK/expert-mask.txt})" ;;
  off|0|none|full) export MAYA_ERGO_ONLY=off; MASK_DESC="off: the full model" ;;
  *) export MAYA_ERGO_ONLY=$ERGO_MASK; MASK_DESC=$ERGO_MASK ;;
esac
# the experts' placement order (the most used first into VRAM, then the pinned pool)
if [ -n "$ERGO_PRIORITY" ]; then export MAYA_ERGO_PRIORITY=$ERGO_PRIORITY
elif [ ! -f "$RUNPACK/priority.txt" ]; then export MAYA_ERGO_PRIORITY=$ROOT/masks/priority-ergo.txt; fi

# the GPUs: ERGO_GPUS, else every one the container was given (the base image's ROCR_VISIBLE_DEVICES=0 dropped)
if [ -n "$ERGO_GPUS" ]; then export ROCR_VISIBLE_DEVICES=$ERGO_GPUS; else unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; fi
export HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-9.0.6} HSA_FORCE_P2P=${HSA_FORCE_P2P:-0}
export MAYA_ERGO_CPU=${ERGO_CPU:-1}                      # CPU MoE: the pinned pool's experts computed on the CPU
export MAYA_ERGO_CPU_PIN=${ERGO_CPU_PIN:-1}              # its threads pinned, one a physical core
[ -n "$ERGO_CPU_MAX_T" ] && export MAYA_ERGO_CPU_MAX_T=$ERGO_CPU_MAX_T
export MAYA_ERGO_GV=${ERGO_GV:-1}                        # the dense Q8_0 GEMVs on ergo_gv
export MAYA_ERGO_WIN=${ERGO_WIN:-1}                      # prompt lookup's checks in one pass
[ -n "$ERGO_POOL_GB" ] && export MAYA_ERGO_POOL_GB=$ERGO_POOL_GB
[ -n "$ERGO_HEADROOM_GB" ] && export MAYA_ERGO_HEAD_GB=$ERGO_HEADROOM_GB
[ -n "$ERGO_STATS" ] && export MAYA_ERGO_STATS=$ERGO_STATS
[ -n "$ERGO_PROF" ] && export MAYA_ERGO_PROF=$ERGO_PROF

ARGS=(--max-context "${ERGO_CTX:-8192}")
[ "${ERGO_FAST:-1}" = 0 ] && ARGS+=(--no-fast-decode)
[ "${ERGO_LOOKUP:-3}" != 0 ] && ARGS+=(--suffix-draft "${ERGO_LOOKUP:-3}")
[ -n "$ERGO_CPU_THREADS" ] && ARGS+=(--cpu-threads "$ERGO_CPU_THREADS")
[ "${ERGO_PIN_POOL:-1}" = 0 ] && ARGS+=(--no-pin-pool)
# shellcheck disable=SC2206
[ -n "$ERGO_EXTRA_ARGS" ] && ARGS+=($ERGO_EXTRA_ARGS)

if [ "$CMD" = doctor ]; then
  exec python3 $ROOT/server/ergo_tool.py doctor --pack $RUNPACK --pack-shown "$PACK" --models "$MDIR"
fi
memlock=$(ulimit -l)
say "image ${ERGO_IMAGE_VERSION:-?}; pack $PACK (weights in $MDIR); mask $MASK_DESC"
say "GPUs ${ROCR_VISIBLE_DEVICES:-all}; RAM $(awk '/MemTotal/{printf "%.0f GB", $2/1048576}' /proc/meminfo); CPUs $(nproc); memlock $memlock"
say "CPU MoE $MAYA_ERGO_CPU (pinned threads $MAYA_ERGO_CPU_PIN), GEMV $MAYA_ERGO_GV, prompt lookup ${ERGO_LOOKUP:-3}, pool ${ERGO_POOL_GB:-auto} GB"
say "engine flags: ${ARGS[*]}"
if [ "$memlock" != unlimited ] && [ "${ERGO_PIN_POOL:-1}" != 0 ]; then
  say "WARNING: memlock is $memlock - the pinned expert pool needs: docker run --ulimit memlock=-1 ..."
fi
if [ "$CMD" = bench ]; then
  exec python3 $ROOT/server/ergo_tool.py bench --pack $RUNPACK --models "$MDIR" -- "${ARGS[@]}"
fi
exec python3 $ROOT/server/ergo_server.py --pack "$RUNPACK" --engine $ROOT/bin/maya-ergo -- "${ARGS[@]}"
