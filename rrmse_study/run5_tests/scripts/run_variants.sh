#!/bin/bash
# Run the shape-model variant sweep, one model at a time.
cd /home/davin123/PreviewAR_project/hunyuan
PY=/home/davin123/anaconda3/envs/Hunyuan/bin/python
W=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5
HY_SUBFOLDER=hunyuan3d-dit-v2-0-turbo HY_FLASHVDM=1 HY_STEPS=5 $PY $W/shape_worker2.py $W/runs/turbo.jsonl > $W/logs/turbo.log 2>&1
HY_MODEL=tencent/Hunyuan3D-2mini HY_SUBFOLDER=hunyuan3d-dit-v2-mini-turbo HY_FLASHVDM=1 HY_STEPS=5 $PY $W/shape_worker2.py $W/runs/mini.jsonl > $W/logs/mini.log 2>&1
HY_SUBFOLDER=hunyuan3d-dit-v2-0-fast $PY $W/shape_worker2.py $W/runs/fast.jsonl > $W/logs/fast.log 2>&1
$PY $W/shape_worker2.py $W/runs/base.jsonl > $W/logs/base.log 2>&1
echo ALLDONE > $W/logs/variants.done
