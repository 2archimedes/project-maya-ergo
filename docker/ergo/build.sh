#!/bin/bash
# docker/ergo/build.sh [tag] - stage the image's context (~50 MB, default /tmp/ergo-image-stage, STAGE=...) and build
#   tag default maya-ergo:mi50-<git short sha>; BASE=<runtime image> (default maya-mi50:1.1.67)
# Needs: build-gfx906/maya-ergo built (build-ergo.sh maya-ergo), the HJ pack at HJPACK (default
# /mnt/models/ergo-hj/maya-ergo) and the placement order PRIORITY (default /root/ghdr/ergo-test/prio-all.txt).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TAG=${1:-maya-ergo:mi50-$(git -C "$REPO" rev-parse --short HEAD)}
STAGE=${STAGE:-/tmp/ergo-image-stage}
HJPACK=${HJPACK:-/mnt/models/ergo-hj/maya-ergo}
PRIORITY=${PRIORITY:-/root/ghdr/ergo-test/prio-all.txt}
O=$STAGE/opt
# (a stage of this script's is marked; anything else at STAGE is left alone)
if [ -e "$STAGE" ]; then
  [ -f "$STAGE/.ergo-image-stage" ] || { echo "$STAGE exists and is not a stage of build.sh: STAGE=<another dir>"; exit 2; }
  rm -rf "$STAGE"
fi
mkdir -p "$STAGE" && touch "$STAGE/.ergo-image-stage" && mkdir -p $O/bin $O/server $O/tools/ergo $O/tools/ds4 $O/masks $O/packs/ergo-hj-iq2xxs
cp "$REPO/build-gfx906/maya-ergo" $O/bin/
cp "$REPO/docker/ergo/ergo_server.py" "$REPO/docker/ergo/ergo_tool.py" $O/server/
cp "$REPO/docker/ergo/entrypoint.sh" "$REPO/docker/ergo/README.md" $O/
cp "$REPO/tools/ergo/pack_gguf.py" "$REPO/tools/ergo/expert_mask.py" $O/tools/ergo/
cp "$REPO/tools/ds4/pack_gguf.py" $O/tools/ds4/
P=$O/packs/ergo-hj-iq2xxs
cp -r "$HJPACK/tokenizer" "$HJPACK/tensors.txt" $P/
sed 's|^model_dir .*|model_dir /models|' "$HJPACK/mm3.txt" > $P/mm3.txt
cp "$HJPACK/expert-mask.txt" $P/expert-mask.txt
cp "$HJPACK/expert-mask.txt" $O/masks/expert-mask-ergo.txt
cp "$PRIORITY" $P/priority.txt
cp "$PRIORITY" $O/masks/priority-ergo.txt
cp "$REPO/LICENSE" $O/LICENSE.maya
# (the pack's tokenizer and chat template come from Amazon's model files: their license goes with them)
cp "$(dirname "$HJPACK")/LICENSE.md" $O/LICENSE.ergo-model.md
cp "$(dirname "$HJPACK")/LICENSE.md" $P/tokenizer/LICENSE.md
cp "$REPO/docker/ergo/Dockerfile" "$STAGE/"
printf '.ergo-image-stage\n' > "$STAGE/.dockerignore"
du -sh "$STAGE"
VERSION=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- docker src tools || echo -dirty)
docker build --build-arg BASE="${BASE:-maya-mi50:1.1.67}" --build-arg VERSION="$VERSION" -t "$TAG" "$STAGE"
echo "built $TAG"
