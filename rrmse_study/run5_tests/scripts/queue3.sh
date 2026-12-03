#!/bin/bash
# Texture tests, second part: the photo-projection variants (fixed camera choice, photo weight 8), the full paint
# model, then scores for every variant.
cd /home/davin123/PreviewAR_project/hunyuan
PY=/home/davin123/anaconda3/envs/Hunyuan/bin/python
W=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5
export PYTORCH_ALLOC_CONF=expandable_segments:True
HY_OFFLOAD=1 $PY $W/tex_worker.py $W/runs/tex_proj.jsonl > $W/logs/tex_proj.log 2>&1
HY_OFFLOAD=1 HY_PAINT=hunyuan3d-paint-v2-0 $PY $W/tex_worker.py $W/runs/tex_full.jsonl > $W/logs/tex_full.log 2>&1
$PY $W/score_tex.py $W/tex T0,T1,T2,T3,T4,T5 $W/runs/tex_scores.jsonl > $W/logs/tex_scores.log 2>&1
