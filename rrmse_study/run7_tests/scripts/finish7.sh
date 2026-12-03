#!/bin/bash
# After run 7's pipeline: web meshes for its 50 textured GLBs, the page rebuilt with its numbers, publish batches.
set -eu
R7=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r7
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
G=/home/davin123/PreviewAR_project/rrmse_study/run7/glbs
mkdir -p $R7/web_r7 && rm -f $R7/web_r7/*
for f in $G/*.glb; do n=$(basename "$f" .glb); n=${n#*__}; ln -sf "$f" "$R7/web_r7/${n/\#/-}.glb"; done
TEX=1024 $PA $R7/scripts/glb2web7.py $R7/page/assets/mesh r7 $R7/web_r7/*.glb
cd $R7/scripts && python3 build7.py && python3 publish7.py
du -ch $R7/page/assets/mesh/*-r7.* | tail -1
