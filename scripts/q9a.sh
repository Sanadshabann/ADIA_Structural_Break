#!/bin/bash
# Stage 9A: scale the Stage-8 learned detector (no hard negatives; one knob per run).
cd /home/sanadshaban/local_dev/ADIA_Structural_Break
M=".venv/bin/python -m stage8.model"
run() {  # run <tag> <env...>
  tag=$1; shift
  echo "== $tag ($*)"
  env "$@" $M pretrain_variant "$tag" '{"hard":false}' || { echo "PRE $tag FAILED"; return; }
  for s in 0 1; do
    env "$@" $M finetune "pre_$tag" 6 standard $s || echo "FT $tag s$s FAILED"
    t="ft_pre_$tag"; [ $s != 0 ] && t="${t}_seed$s"
    env "$@" $M predict "$t" || echo "PRED $t FAILED"
  done
}
run s9_steps12k S8_STEPS=12000
run s9_wide S8_D=128 S8_BLOCKS=3 S8_STEPS=8000
run s9_long S8_LQ=256 S8_NH=96 S8_STEPS=8000
echo "STAGE9A DONE"
