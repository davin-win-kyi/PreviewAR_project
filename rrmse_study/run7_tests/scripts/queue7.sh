#!/bin/bash
# Run 7 shape arm: Hunyuan3D-2.1 shapes for every product whose chosen image changed, both seeds,
# then the floor clean-up, the quick score and stage 3 (Blender).   usage: queue7.sh <variant> <select json>
set -u
R7=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r7
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
V=$1; SEL=$2
cd $R7/scripts
for S in 6007071 22; do
  $PA make_jobs7.py $V $SEL $S
  echo "[queue] $V s$S shapes start $(date +%T)"
  HY_VER=21 $PA shape7.py $R7/jobs/${V}_s$S.jsonl > $R7/logs/${V}_s$S.log 2>&1
  echo "[queue] $V s$S shapes exit $? $(date +%T)"
  $PA floor7.py $V $S >> $R7/logs/floor7.log 2>&1
  echo "[queue] $V s$S floor exit $? $(date +%T)"
done
$PA score7.py ${V}f 2>&1 | grep -v -i warn
cd /home/davin123/PreviewAR_project
for S in 6007071 22; do
  $PA $R7/scripts/stage3_7.py ${V}f $S > $R7/logs/stage3_${V}f_s$S.log 2>&1
  echo "[queue] stage3 ${V}f s$S exit $? $(date +%T): $(tail -1 $R7/logs/stage3_${V}f_s$S.log | cut -c1-200)"
done
echo "[queue] $V all done $(date +%T)"
