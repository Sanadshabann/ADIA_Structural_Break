import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bocpd.model import BOCPD, historical_prior  # noqa: E402

rng = np.random.default_rng(0)
hist = rng.normal(0, 1, 2000)
online = np.concatenate([rng.normal(0, 1, 200), rng.normal(3, 1, 200)])  # break at t=200

mu0, kappa0, alpha0, beta0 = historical_prior(hist)
print(f"prior: mu0={mu0:.3f} kappa0={kappa0:.1f} alpha0={alpha0:.1f} beta0={beta0:.3f}")

bocpd = BOCPD(mu0, kappa0, alpha0, beta0, hazard_lambda=200)
scores = [bocpd.update(x) for x in online]

print("scores around break (t=190..210):")
for t in range(190, 211):
    print(f"  t={t:3d} score={scores[t]:.4f}")

print(f"\nmean score before break (t<200): {np.mean(scores[:200]):.4f}")
print(f"mean score after break (t>=200):  {np.mean(scores[200:]):.4f}")
