#!/bin/bash
# Run 7: the repository pipeline end to end on run 3's 50 products.
#   stage 1 index: run 5's, with stage 1's depth-first ranking applied to beds (bed#1, bed#3, bed#4 now use the
#                  listing's dimension drawing, annotation strokes erased; textured from their previous image)
#   stage 2: mesh_generation_main.py --backend direct --shape_model 2.1 --remove_floor 1, run 5's other settings
#   stage 3: benchmarking_rrmse.evaluate (Blender bounding boxes)
# timm comes from the private test folder (the pipeline's env needs: pip install timm), and Hunyuan3D-2.1 from
# the scratch checkout (the default --hy21_path is <repo>/Hunyuan3D-2.1).
set -u
ROOT=/home/davin123/PreviewAR_project
W=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
OUT=rrmse_study/run7
cd $ROOT
export PYTHONPATH=$W/r6/pylib PYTORCH_ALLOC_CONF=expandable_segments:True U2NET_HOME=/home/davin123/snap/code/current/.local/share/.u2net
echo "[run7] stage 2 start $(date)"
$PA mesh_generation_main.py --backend direct --impainted_index $OUT/impainted_images.json --out_dir $OUT \
  --seed 6007071 --remove_floaters 1 --octree 384 --max_faces 100000 --view_upscale 1 --photo_projection 1 --texture_size 4096 \
  --shape_model 2.1 --hy21_path $W/hy21 --remove_floor 1 > $W/r7/logs/run7_stage2.log 2>&1
echo "[run7] stage 2 exit $? $(date)"
$PA -c "
from pathlib import Path
from benchmarking_rrmse import evaluate
evaluate(metadata_path=Path('$OUT/meshes.json'), index_out_path=Path('$OUT/scale_eval.json'),
         bbox_script=Path('utils/blender_bbox.py').resolve(), debug_print_parsed_dims=False)
" > $W/r7/logs/run7_stage3.log 2>&1
echo "[run7] stage 3 exit $? $(date)"
