#!/bin/bash
# Second-view tests: cut out Gemini's views, then the arms, each followed by stage 3.
set -u
cd /home/davin123/PreviewAR_project
export PYTORCH_ALLOC_CONF=expandable_segments:True
PA=/home/davin123/anaconda3/envs/PreviewAR/bin/python
S=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r8/scripts; J=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r8/jobs; L=/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r8/logs
echo "[q8] prep start $(date +%T)"
$PA $S/prep8.py $J/prep_gem.json > $L/prep_gem.log 2>&1; echo "[q8] prep exit $? $(date +%T)"
HY_VER=mv $PA $S/shape8.py $J/gmv_A.jsonl > $L/gmv_A.log 2>&1; echo "[q8] gmv A exit $? $(date +%T)"
$PA $S/stage3_8.py gmv 6007071 > $L/stage3_gmv_A.log 2>&1; echo "[q8] stage3 gmv A: $(tail -1 $L/stage3_gmv_A.log | cut -c1-160)"
HY_VER=mv $PA $S/shape8.py $J/gmv1A_gmvB.jsonl > $L/gmv1A_gmvB.log 2>&1; echo "[q8] gmv1 A + gmv B exit $? $(date +%T)"
$PA $S/stage3_8.py gmv1 6007071 > $L/stage3_gmv1_A.log 2>&1; echo "[q8] stage3 gmv1 A: $(tail -1 $L/stage3_gmv1_A.log | cut -c1-160)"
$PA $S/stage3_8.py gmv 22 > $L/stage3_gmv_B.log 2>&1; echo "[q8] stage3 gmv B: $(tail -1 $L/stage3_gmv_B.log | cut -c1-160)"
HY_VER=21 $PA $S/shape8.py $J/g21_A.jsonl > $L/g21_A.log 2>&1; echo "[q8] g21 A exit $? $(date +%T)"
$PA $S/stage3_8.py g21 6007071 > $L/stage3_g21_A.log 2>&1; echo "[q8] stage3 g21 A: $(tail -1 $L/stage3_g21_A.log | cut -c1-160)"
for a in lmv lmv1 l21; do for s in 6007071 22; do $PA $S/stage3_8.py $a $s > $L/stage3_${a}_$s.log 2>&1; done; done
echo "[q8] stage3 listing arms done $(date +%T)"
python3 $S/compare8.py gmv:6007071 gmv:22 gmv1:6007071 g21:6007071 lmv:6007071 lmv:22 lmv1:6007071 lmv1:22 l21:6007071 l21:22 > $L/compare8.log 2>&1
cat $L/compare8.log
echo "[q8] all done $(date +%T)"
