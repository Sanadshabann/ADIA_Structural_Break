"""Stage 3.1 -- Near-Duplicate / Parent-Series Smoke Test. NOT a
supervised model: pure similarity search + inspection, one short
experiment, per instructions. Builds 5 cheap fingerprints per series,
finds nearest/second-nearest neighbor (excluding self) under each,
checks for a separated near-duplicate tail in the NN1-distance
distribution, inspects the most extreme pairs for affine/shift/sign-flip
relationships, and checks label/tau agreement as a diagnostic only.

Run: python -m historical_prior.near_duplicate_test
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = "Data"
FIXED_LEN = 128


def downsample_standardize(x: np.ndarray, n: int = FIXED_LEN) -> np.ndarray:
    x = (x - x.mean()) / (x.std() + 1e-8)
    grid_src = np.linspace(0, 1, len(x))
    grid_dst = np.linspace(0, 1, n)
    return np.interp(grid_dst, grid_src, x)


def acf_vector(x: np.ndarray, lags=range(1, 21)) -> np.ndarray:
    x = x - x.mean()
    denom = np.sum(x**2)
    out = np.zeros(len(list(lags)))
    if denom <= 0:
        return out
    for i, lag in enumerate(lags):
        if len(x) > lag:
            out[i] = np.sum(x[:-lag] * x[lag:]) / denom
    return out


def log_spectrum_binned(x: np.ndarray, n_bins: int = 32) -> np.ndarray:
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[1:]
    if p.sum() <= 0:
        return np.zeros(n_bins)
    logp = np.log(p + 1e-12)
    edges = np.linspace(0, len(logp), n_bins + 1).astype(int)
    return np.array([logp[edges[i]:edges[i + 1]].mean() if edges[i + 1] > edges[i] else 0.0
                      for i in range(n_bins)])


def build_fingerprints(X: pd.DataFrame, ids: np.ndarray) -> dict:
    fp_raw, fp_diff, fp_acf, fp_spec = [], [], [], []
    for sid in ids:
        hist = X.loc[sid].loc[X.loc[sid].period == 1, "value"].values
        fp_raw.append(downsample_standardize(hist))
        fp_diff.append(downsample_standardize(np.diff(hist)))
        fp_acf.append(acf_vector(hist))
        fp_spec.append(log_spectrum_binned(hist))
    return {
        "raw_downsampled": np.array(fp_raw),
        "diff_downsampled": np.array(fp_diff),
        "acf_vector": np.array(fp_acf),
        "log_spectrum": np.array(fp_spec),
    }


def nn_search(fp: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    nn = NearestNeighbors(n_neighbors=3, algorithm="auto", n_jobs=-1).fit(fp)
    dist, idx = nn.kneighbors(fp)
    # column 0 is self (distance 0); columns 1,2 are NN1, NN2
    nn1_dist, nn2_dist = dist[:, 1], dist[:, 2]
    nn1_id = ids[idx[:, 1]]
    ratio = nn1_dist / (nn2_dist + 1e-12)
    return pd.DataFrame({"id": ids, "nn1_dist": nn1_dist, "nn2_dist": nn2_dist,
                          "nn1_ratio": ratio, "nn1_id": nn1_id}).set_index("id")


def check_pair_relationship(a: np.ndarray, b: np.ndarray) -> dict:
    """Cheap checks for affine/sign/shift relationship between two RAW
    (non-standardized) history arrays of possibly different length."""
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]  # align tails (most recent points) if lengths differ
    corr = np.corrcoef(a, b)[0, 1] if n > 1 else np.nan
    # affine fit: b ~ slope*a + intercept
    if n > 1 and np.std(a) > 0:
        slope, intercept = np.polyfit(a, b, 1)
        pred = slope * a + intercept
        ss_res = np.sum((b - pred) ** 2)
        ss_tot = np.sum((b - b.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    else:
        slope, intercept, r2 = np.nan, np.nan, np.nan
    return {"corr": corr, "affine_slope": slope, "affine_intercept": intercept, "affine_r2": r2}


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    ids = y_index.index.values
    print(f"{len(ids)} series")

    print("building fingerprints (raw-downsampled, diff-downsampled, ACF, log-spectrum)...")
    fps = build_fingerprints(X, ids)

    # AR-coef fingerprint reuses already-computed representation
    ar_df = pd.read_parquet("artifacts/historical_prior_representations.parquet")
    ar_cols = [f"ar_coef_{i}" for i in range(8)] + ["innovation_scale"]
    fps["ar_coef_residual"] = ar_df.loc[ids, ar_cols].fillna(0.0).values

    print("\n" + "=" * 100)
    print("NEAREST-NEIGHBOR SEARCH PER FINGERPRINT")
    print("=" * 100)
    nn_results = {}
    for name, fp in fps.items():
        fp_norm = (fp - fp.mean(axis=0)) / (fp.std(axis=0) + 1e-8)
        res = nn_search(fp_norm, ids)
        nn_results[name] = res
        d = res["nn1_dist"]
        print(f"\n--- {name} ---")
        print(f"  NN1 distance percentiles: min={d.min():.4f}  p1={d.quantile(0.01):.4f}  "
              f"p5={d.quantile(0.05):.4f}  p10={d.quantile(0.10):.4f}  p25={d.quantile(0.25):.4f}  "
              f"p50={d.quantile(0.50):.4f}")
        # gap check: ratio of p1 to p10 -- if there's a separated tail, the
        # smallest distances should be MUCH smaller than the bulk
        gap_ratio = d.quantile(0.10) / (d.min() + 1e-8)
        print(f"  gap indicator (p10 / min): {gap_ratio:.1f}x  "
              f"(large = possible separated tail; near 1 = smooth continuum)")

    print("\n" + "=" * 100)
    print("INSPECTING EXTREME PAIRS (raw_downsampled fingerprint, top 50 closest)")
    print("=" * 100)
    res = nn_results["raw_downsampled"].sort_values("nn1_dist").head(50)
    y_index_ever = (y_index["tau_index"] != -1).astype(int)

    n_affine = n_sign_flip = n_high_corr = 0
    both_ever_break = both_no_break = mismatched = 0
    for sid, row in res.iterrows():
        nid = row["nn1_id"]
        a = X.loc[sid].loc[X.loc[sid].period == 1, "value"].values
        b = X.loc[nid].loc[X.loc[nid].period == 1, "value"].values
        rel = check_pair_relationship(a, b)
        if abs(rel["corr"]) > 0.9:
            n_high_corr += 1
        if rel["corr"] < -0.9:
            n_sign_flip += 1
        if rel["affine_r2"] is not None and not np.isnan(rel["affine_r2"]) and rel["affine_r2"] > 0.9:
            n_affine += 1

        e1, e2 = y_index_ever.get(sid, -1), y_index_ever.get(nid, -1)
        if e1 == 1 and e2 == 1:
            both_ever_break += 1
        elif e1 == 0 and e2 == 0:
            both_no_break += 1
        else:
            mismatched += 1

    print(f"  of top 50 closest pairs (by raw_downsampled distance):")
    print(f"    |correlation|>0.9: {n_high_corr}/50")
    print(f"    correlation<-0.9 (sign-flip candidates): {n_sign_flip}/50")
    print(f"    affine R^2>0.9: {n_affine}/50")
    print(f"    both ever_break: {both_ever_break}/50  both no_break: {both_no_break}/50  "
          f"mismatched: {mismatched}/50")

    # random baseline for comparison: label agreement among RANDOM pairs
    rng = np.random.default_rng(0)
    rand_ids_a = rng.choice(ids, size=1000, replace=True)
    rand_ids_b = rng.choice(ids, size=1000, replace=True)
    rand_agree = np.mean(y_index_ever.loc[rand_ids_a].values == y_index_ever.loc[rand_ids_b].values)
    top50_agree = (both_ever_break + both_no_break) / 50
    print(f"\n  label agreement: top-50-closest-pairs={top50_agree:.3f}  vs. random-pairs baseline={rand_agree:.3f}")

    print("\n" + "=" * 100)
    print("EXAMPLE: 5 closest pairs in detail")
    print("=" * 100)
    for sid, row in res.head(5).iterrows():
        nid = row["nn1_id"]
        a = X.loc[sid].loc[X.loc[sid].period == 1, "value"].values
        b = X.loc[nid].loc[X.loc[nid].period == 1, "value"].values
        rel = check_pair_relationship(a, b)
        e1, e2 = y_index_ever.get(sid), y_index_ever.get(nid)
        print(f"  id={sid} <-> nn_id={nid}  dist={row['nn1_dist']:.4f}  ratio={row['nn1_ratio']:.2f}  "
              f"corr={rel['corr']:.3f}  affine_r2={rel['affine_r2']:.3f}  "
              f"ever_break: {e1} vs {e2}")

    out = pd.concat({name: r for name, r in nn_results.items()}, axis=1)
    out.to_parquet("artifacts/near_duplicate_nn_results.parquet")
    print(f"\nsaved -> artifacts/near_duplicate_nn_results.parquet")

    print("\n" + "=" * 100)
    print("REQUIRED ANSWERS")
    print("=" * 100)
    print("A. separated near-duplicate tail? see gap indicators above per fingerprint.")
    print("B. label enrichment in extreme pairs? see agreement comparison above.")
    print("C. material fraction of dataset? (see below)")


if __name__ == "__main__":
    main()
