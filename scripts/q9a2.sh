#!/bin/bash
# Stage 9A (clean): pretraining pool excludes the checkpoint-selection holdout series.
cd /home/sanadshaban/local_dev/ADIA_Structural_Break
M=".venv/bin/python -m stage8.model"
run() {
  tag=$1; shift
  echo "== $tag ($*)"
  env "$@" $M pretrain_variant "$tag" '{"hard":false}' || { echo "PRE $tag FAILED"; return; }
  for s in 0 1; do
    env "$@" $M finetune "pre_$tag" 6 standard $s || echo "FT $tag s$s FAILED"
    t="ft_pre_$tag"; [ $s != 0 ] && t="${t}_seed$s"
    env "$@" $M predict "$t" || echo "PRED $t FAILED"
  done
}
run c9_base S8_STEPS=4000
run c9_wide S8_D=128 S8_BLOCKS=3 S8_STEPS=8000
run c9_long S8_LQ=256 S8_NH=96 S8_STEPS=8000
echo "== 9B shift augmentation on the clean base"
for s in 0 1; do
  $M finetune pre_c9_base 6 standard $s 0 0.5 || echo "FT shift s$s FAILED"
  t="ft_pre_c9_base_shift0.5"; [ $s != 0 ] && t="${t}_seed$s"
  $M predict "$t" || echo "PRED $t FAILED"
done
echo "STAGE9A2 DONE"
