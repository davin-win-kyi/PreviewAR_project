#!/bin/bash
# Texture tests (10 products) with the turbo paint model: app default and upgrades.
cd /home/davin123/PreviewAR_project/hunyuan
PY=/home/davin123/anaconda3/envs/Hunyuan/bin/python
W=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5
export PYTORCH_ALLOC_CONF=expandable_segments:True
HY_OFFLOAD=1 $PY $W/tex_worker.py $W/runs/tex_turbo.jsonl > $W/logs/tex_turbo.log 2>&1
