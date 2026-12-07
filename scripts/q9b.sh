#!/bin/bash
# Stage 9B: boundary-shift augmentation during fine-tuning (default Stage-8 size, no-replay pretrain).
cd /home/sanadshaban/local_dev/ADIA_Structural_Break
while pgrep -f "scripts/q9[a].sh" >/dev/null; do sleep 30; done
M=".venv/bin/python -m stage8.model"
echo "== 9B shift augmentation p=0.5"
for s in 0 1; do
  $M finetune pre_no_hardneg 6 standard $s 0 0.5 || echo "FT shift s$s FAILED"
  t="ft_pre_no_hardneg_shift0.5"; [ $s != 0 ] && t="${t}_seed$s"
  $M predict "$t" || echo "PRED $t FAILED"
done
echo "STAGE9B DONE"
