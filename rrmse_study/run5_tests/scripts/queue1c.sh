#!/bin/bash
# Remaining shape tests with small decoding batches (same results, less GPU memory) so the texture tests
# can run at the same time.
cd /home/davin123/PreviewAR_project/hunyuan
PY=/home/davin123/anaconda3/envs/Hunyuan/bin/python
W=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5
export HY_CHUNKS=20000 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 525255 2>/dev/null; do sleep 2; done   # the diagram-photo jobs still running
$PY $W/shape_worker2.py $W/runs/geo.jsonl > $W/logs/geo.log 2>&1
HY_OCTREE=384 $PY $W/shape_worker2.py $W/runs/geo384.jsonl > $W/logs/geo384.log 2>&1
HY_OCTREE=512 $PY $W/shape_worker2.py $W/runs/geo512.jsonl > $W/logs/geo512.log 2>&1
$PY $W/mv/mv_worker.py $W/mv/renders $W/mv/mv.out.jsonl > $W/logs/mv.log 2>&1
$PY $W/shape_worker2.py $W/runs/mvfront_single.jsonl > $W/logs/mvfront_single.log 2>&1
$PY $W/shape_worker2.py $W/runs/mirror_s11.jsonl > $W/logs/mirror_s11.log 2>&1
HY_SUBFOLDER=hunyuan3d-dit-v2-0-turbo HY_FLASHVDM=1 HY_STEPS=5 $PY $W/shape_worker2.py $W/runs/turbo_s11.jsonl > $W/logs/turbo_s11.log 2>&1
HY_SUBFOLDER=hunyuan3d-dit-v2-0-fast HY_SAFETENSORS=0 $PY $W/shape_worker2.py $W/runs/fast_s11.jsonl > $W/logs/fast_s11.log 2>&1
