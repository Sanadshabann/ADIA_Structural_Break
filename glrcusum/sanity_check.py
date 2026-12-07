import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glrcusum.model import GLRCUSUM  # noqa: E402

rng = np.random.default_rng(0)
hist = rng.normal(0, 1, 2000)

# Pure distribution-SHAPE change: same mean/var, Gaussian -> heavy-tailed t(3)
# scaled to unit variance. A mean/variance-only model (bocpd) should be blind
# to this; GLR-CUSUM's KDE should not be.
t3 = rng.standard_t(df=3, size=200)
t3 = t3 / t3.std()
online = np.concatenate([rng.normal(0, 1, 200), t3])

model = GLRCUSUM(hist, window=50)
scores = [model.update(x) for x in online]

print("scores around break (t=190..210):")
for t in range(190, 211):
    print(f"  t={t:3d} score={scores[t]:.4f}")
print(f"\nmean score before break (t<200): {np.mean(scores[:200]):.4f}")
print(f"mean score after break (t>=200):  {np.mean(scores[200:]):.4f}")
