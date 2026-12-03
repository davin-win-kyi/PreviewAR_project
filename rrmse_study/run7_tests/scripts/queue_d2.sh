#!/bin/bash
# D2: the 12 drawing picks re-prepared with stroke erasure (select7_d2.json); the 10 photo picks reuse D's meshes.
set -u
R7=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r7
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
M=/home/davin123/PreviewAR_project/rrmse_study/run7_tests/meshes
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd $R7/scripts
for S in 6007071 22; do
  $PA make_jobs7.py d2 $R7/results/select7_d2.json $S drawing
  echo "[queue] d2 s$S shapes start $(date +%T)"
  HY_VER=21 $PA shape7.py $R7/jobs/d2_s$S.jsonl > $R7/logs/d2_s$S.log 2>&1
  echo "[queue] d2 s$S shapes exit $? $(date +%T)"
  $PA - <<PY
import json, shutil
sel = json.load(open("$R7/results/select7_d2.json"))
for n, o in sel.items():
    if o["pick"] != "C" and o.get("kind") == "photo":
        s = n.replace("#", "-"); shutil.copy("$M/d/" + s + "_$S.glb", "$M/d2/" + s + "_$S.glb")
PY
  $PA floor7.py d2 $S >> $R7/logs/floor7.log 2>&1
  echo "[queue] d2 s$S floor exit $? $(date +%T)"
done
$PA score7.py df d2f 2>&1 | grep -v -i warn
cd /home/davin123/PreviewAR_project
for S in 6007071 22; do
  $PA $R7/scripts/stage3_7.py d2f $S > $R7/logs/stage3_d2f_s$S.log 2>&1
  echo "[queue] stage3 d2f s$S exit $? $(date +%T): $(tail -1 $R7/logs/stage3_d2f_s$S.log | cut -c1-200)"
done
echo "[queue] d2 all done $(date +%T)"
