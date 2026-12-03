#!/bin/bash
# End-to-end check of stage 2's new options on two products, with run 5's settings.
# timm comes from the private test folder here (the pipeline's env would need: pip install timm).
cd /home/davin123/PreviewAR_project
R6=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r6
export PYTHONPATH=$R6/pylib PYTORCH_ALLOC_CONF=expandable_segments:True U2NET_HOME=/home/davin123/snap/code/current/.local/share/.u2net
/home/davin123/anaconda3/envs/PreviewAR/bin/python mesh_generation_main.py --backend direct --impainted_index $R6/smoke_index.json \
  --out_dir $R6/smoke_out --seed 6007071 --remove_floaters 1 --octree 384 --max_faces 100000 --view_upscale 1 --photo_projection 1 \
  --texture_size 4096 --shape_model 2.1 --hy21_path /tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/hy21 \
  --remove_floor 1
