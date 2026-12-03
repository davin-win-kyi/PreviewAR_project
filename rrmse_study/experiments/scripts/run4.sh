#!/bin/bash
# Run 4: the repository's pipeline end to end on the 50 run 3 products (stage 2 via the app, then stage 3).
set -u
ROOT=/home/davin123/PreviewAR_project
RR=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/rr
HY=/home/davin123/anaconda3/envs/Hunyuan/bin/python
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
OUT=$ROOT/rrmse_study/run4_prepared
# wait for both shape workers (and the queued settings test) to finish
while pgrep -f "[s]hape_worker.py" > /dev/null || pgrep -f "[k]ill -0 340274" > /dev/null || pgrep -f "[e]4a.jsonl" > /dev/null; do sleep 30; done
sleep 5
echo "[run4] starting app $(date)"
cd $ROOT/hunyuan
U2NET_HOME=/home/davin123/snap/code/current/.local/share/.u2net $HY gradio_app.py --model_path tencent/Hunyuan3D-2 \
  --subfolder hunyuan3d-dit-v2-0 --low_vram_mode --port 8080 --host 127.0.0.1 > $RR/runs/run4_app.log 2>&1 &
APP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8080/ && break; sleep 5; done
echo "[run4] app up $(date)"
cd $ROOT
$PA mesh_generation_main.py --impainted_index rrmse_study/run4_prepared/impainted_images.json \
  --out_dir rrmse_study/run4_prepared --headless 1 --gradio_url http://127.0.0.1:8080/ > $RR/runs/run4_stage2.log 2>&1
echo "[run4] stage 2 exit $? $(date)"
kill $APP; sleep 5; pkill -f "[g]radio_app.py --model_path tencent/Hunyuan3D-2 --subfolder hunyuan3d-dit-v2-0 --low_vram_mode --port 8080"
$PA -c "
from pathlib import Path
from benchmarking_rrmse import evaluate
evaluate(metadata_path=Path('rrmse_study/run4_prepared/meshes.json'), index_out_path=Path('rrmse_study/run4_prepared/scale_eval.json'),
         bbox_script=Path('utils/blender_bbox.py').resolve(), debug_print_parsed_dims=False)
" > $RR/runs/run4_stage3.log 2>&1
echo "[run4] stage 3 exit $? $(date)"
