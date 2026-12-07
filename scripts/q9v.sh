#!/bin/bash
# Stage 9V: pretraining-run variance. Is the no-replay +0.0078/+0.0121 a robust effect or one lucky pretrain?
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
run v_all_p0 S8_POOL=all S8_PSEED=0
run v_all_p1 S8_POOL=all S8_PSEED=1
run v_fit_p1 S8_PSEED=1
echo "STAGE9V DONE"
