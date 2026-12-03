#!/bin/bash
# Run 5: the repository pipeline end to end on run 3's 50 products.
#   stage 1 index: run 4's, with the clean-shot rule applied where the listing photo is available
#   stage 2: mesh_generation_main.py --backend direct (Hunyuan3D-2 in-process) with the chosen settings
#   stage 3: benchmarking_rrmse.evaluate (Blender bounding boxes), as for runs 1-4
set -u
ROOT=/home/davin123/PreviewAR_project
W=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
OUT=rrmse_study/run5
cd $ROOT
export U2NET_HOME=/home/davin123/snap/code/current/.local/share/.u2net PYTORCH_ALLOC_CONF=expandable_segments:True
echo "[run5] stage 2 start $(date)"
$PA mesh_generation_main.py --backend direct --impainted_index $OUT/impainted_images.json --out_dir $OUT \
  --seed 6007071 --remove_floaters 1 --octree ${OCTREE:-384} --max_faces ${FACES:-100000} \
  --view_upscale ${UPSCALE:-1} --photo_projection ${PROJECT:-1} --texture_size ${TEXSIZE:-4096} > $W/logs/run5_stage2.log 2>&1
echo "[run5] stage 2 exit $? $(date)"
$PA -c "
from pathlib import Path
from benchmarking_rrmse import evaluate
evaluate(metadata_path=Path('$OUT/meshes.json'), index_out_path=Path('$OUT/scale_eval.json'),
         bbox_script=Path('utils/blender_bbox.py').resolve(), debug_print_parsed_dims=False)
" > $W/logs/run5_stage3.log 2>&1
echo "[run5] stage 3 exit $? $(date)"
