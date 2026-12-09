#!/usr/bin/env bash
# Live DuetAvatar demo: PersonaPlex server (one GPU) + listening FlashTalk renderer (sequence parallel over N GPUs).
#   GPUS_R=1,2,3,4,5 GPU_S=6 bash scripts/run_live.sh        then ssh -L 8765:localhost:8765 <host>, open http://localhost:8765
cd "$(dirname "$0")/.."
mkdir -p logs/live
GPUS_R=${GPUS_R:-0,1,2,3,4,5,6,7}; GPU_S=${GPU_S:-0}
N=$(echo $GPUS_R | tr ',' '\n' | wc -l)
( cd third_party/SoulX-FlashTalk && CUDA_VISIBLE_DEVICES=$GPUS_R setsid ../../.venv-flash/bin/torchrun --nproc_per_node=$N \
    --master_port ${PORT_R:-29790} ../../demo/renderer_av.py "$@" > ../../logs/live/renderer.log 2>&1 & )
CUDA_VISIBLE_DEVICES=$GPU_S setsid .venv-pplex/bin/python demo/server.py --head none > logs/live/server.log 2>&1 &
until grep -q -E "serving on|Traceback" logs/live/server.log && grep -q -E "renderer ready|Traceback" logs/live/renderer.log; do sleep 5; done
grep -h -E "serving on|ready|Traceback" logs/live/*.log
