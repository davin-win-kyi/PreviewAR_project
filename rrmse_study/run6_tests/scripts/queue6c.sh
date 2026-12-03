#!/bin/bash
# Run 6 shape tests: each arm is followed by the floor clean-up pass (writes meshes/<variant>f).
set -u
cd /tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r6
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
run() {  # model-version variant image-source seed
  $PA make_jobs.py $2 $3 $4 > /dev/null
  echo "[queue] $2 s$4 start $(date +%T)"
  HY_VER=$1 $PA shape6.py jobs/$2_s$4.jsonl > logs/$2_s$4.log 2>&1
  echo "[queue] $2 s$4 exit $? $(date +%T)"
  $PA floor_all.py $2 $4 >> logs/floor.log 2>&1
  echo "[queue] floor $2 s$4 exit $? $(date +%T)"
}
run 21 v21 orig 6007071
echo "[queue] paint full21 start $(date +%T)"
$PA paint21.py jobs/paint_full21.jsonl > logs/paint_full21.log 2>&1
echo "[queue] paint full21 exit $? $(date +%T)"
run 21 v21 orig 22
run 20 orig orig 22
run 20 scunet scunet 22
run 20 nlm nlm 6007071
echo "[queue] all done $(date +%T)"
