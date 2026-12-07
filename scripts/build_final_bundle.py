"""Collect every trained artifact of the v4 submission into artifacts/final_model/.
Run after scripts/train_final_trees.py, scripts/train_final_et.py and the Stage-8
fine-tunes."""
import json
import shutil
from pathlib import Path

OUT = Path("artifacts/final_model")
S8 = ["ft_pre_no_hardneg.pt", "ft_pre_no_hardneg_seed1.pt", "ft_pre_no_hardneg_seed2.pt"]


def main():
    (OUT / "gru").mkdir(parents=True, exist_ok=True)
    (OUT / "stage8").mkdir(parents=True, exist_ok=True)
    for f in ("xgb.json", "cat.cbm", "et_trees.npz", "feature_cols.json"):
        shutil.copy2(Path("artifacts/final") / f, OUT / f)
    for f in ("model.pt", "scaler.joblib", "config.joblib"):
        shutil.copy2(Path("artifacts/model_gru_v2") / f, OUT / "gru" / f)
    for f in S8:
        shutil.copy2(Path("stage8/cache") / f, OUT / "stage8" / f)
    weights = {"xgb": 0.2, "cat": 0.4, "et": 0.4, "s1": 0.95, "s2": 0.05, "ens": 0.75, "s8": 0.25,
               "stage8_models": S8,
               "validation": "canonical 2000-series val split: 0.6435 TS-AUC (docs/reference_likelihood_encoder.md)"}
    (OUT / "weights.json").write_text(json.dumps(weights, indent=2))
    print("bundle:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
