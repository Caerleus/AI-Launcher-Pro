#!/bin/bash
# example_launch.sh: a generic example of a model launch script. Test fixture only: the names, files and
# paths are invented and this is not a real setup.
# Starts one model in a container on its standard port.
# Usage:   ./example_launch.sh <alpha|beta|gamma|delta|epsilon|zeta> <0|1|both>      start
#          ./example_launch.sh stop <model>                                         stop
#          ./example_launch.sh status                                               list what runs
# GPU0 = card1/renderD128, GPU1 = card2/renderD129 (check with `ls /dev/dri`). One container per model: node-<model>.
# Change the context on the fly:  CTX=65536 ./example_launch.sh alpha 0
set -e
IMG=llama-cpp-example:latest
CARTELLE=(/srv/models /srv/models-extra)   # the model file is searched in both

if [ "$1" = "stato" ]; then docker ps --filter name=node- --format '{{.Names}}  {{.Ports}}  {{.Status}}'; exit 0; fi
if [ "$1" = "stop" ]; then docker rm -f "node-$2" && exit 0; fi

M="$1"; G="$2"
case "$M" in
  alpha)   PORTA=8084; FILE=model-alpha.gguf; C=81920;  K=q8_0; V=q8_0
          EXTRA="--spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0" ;;
  beta)  PORTA=8088; FILE=Swift-1.5-model-alpha.gguf; C=81920;  K=q8_0; V=q8_0
          EXTRA="--spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0" ;;
  gamma)  PORTA=8085; FILE=model-gamma.gguf; C=65536; K=q8_0; V=q8_0
          EXTRA="--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 64"
          if [ "$G" = "both" ]; then C=131072; K=f16; V=f16; fi ;;
  delta) PORTA=8086; FILE=model-delta.gguf; C=131072; K=f16; V=f16; EXTRA="" ;;
  epsilon)    PORTA=8087; FILE=model-epsilon.gguf; C=81920; K=q8_0; V=q8_0
          EXTRA="--temp 0.1 --top-k 50 --top-p 0.95 --repeat-penalty 1.05" ;;
  zeta) PORTA=8091; FILE=model-zeta.gguf; C=32768; K=q4_0; V=q4_0; EXTRA="--temp 0.15 --chat-template-file /models/model-zeta.jinja" ;;
  *) echo "unknown model: $M (alpha|beta|gamma|delta|epsilon|zeta)"; exit 1 ;;
esac
C="${CTX:-$C}"

DIR=""
for d in "${CARTELLE[@]}"; do [ -f "$d/$FILE" ] && DIR="$d" && break; done
[ -n "$DIR" ] || { echo "File $FILE not found in: ${CARTELLE[*]}"; exit 1; }

case "$G" in
  0)    DEV=(--device /dev/dri/card1:/dev/dri/card1 --device /dev/dri/renderD128:/dev/dri/renderD128) ;;
  1)    DEV=(--device /dev/dri/card2:/dev/dri/card2 --device /dev/dri/renderD129:/dev/dri/renderD129) ;;
  both) DEV=(--device /dev/dri/card1:/dev/dri/card1 --device /dev/dri/renderD128:/dev/dri/renderD128
             --device /dev/dri/card2:/dev/dri/card2 --device /dev/dri/renderD129:/dev/dri/renderD129) ;;
  *) echo "GPU: 0, 1 or both"; exit 1 ;;
esac

# the host port is the standard one; each model has one container
docker rm -f "node-$M" 2>/dev/null || true
docker run --name="node-$M" \
  --volume "$DIR":/models:ro \
  --network=bridge --workdir=/workspace/llama.cpp \
  -p "$PORTA":8080 \
  --device /dev/kfd:/dev/kfd "${DEV[@]}" \
  --group-add video \
  --detach=true "$IMG" \
  /workspace/llama.cpp/build/bin/llama-server \
  -m "/models/$FILE" \
  --host 0.0.0.0 --port 8080 --ctx-size "$C" \
  --cache-type-k "$K" --cache-type-v "$V" \
  --flash-attn on -ngl 99 --jinja --parallel 1 $EXTRA
echo "node-$M started on GPU $G, port $PORTA, ctx $C  (log: docker logs -f node-$M)"
