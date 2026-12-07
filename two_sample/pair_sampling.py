"""Training pair construction for the two-sample/matched-window model:
(current_window, reference_window, label) triples where label=1 means
"these come from different regimes" (current window is entirely
post-break) and label=0 means "same regime" (current window is entirely
pre-break, or both windows are historical-vs-historical).

Windows straddling the break point are ambiguous and excluded -- clean
labels only, to avoid training on label noise right at the boundary
(exactly the immediate/short/subtle regime this project's own case study
found hardest; excluding it from *training* labels is a deliberate choice
to keep the discriminator's supervision clean, not an attempt to solve
that specific weakness here).
"""
import numpy as np

WINDOW_SIZES = (8, 16, 32, 64, 128, 256)
N_HIST_REF_WINDOWS = 8
N_ONLINE_POINTS_PER_SCALE = 6
N_HIST_HIST_PAIRS = 4


def sample_pairs_for_series(hist: np.ndarray, online: np.ndarray, tau_index: int,
                             window_sizes=WINDOW_SIZES, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    pairs = []
    n_online = len(online)
    n_hist = len(hist)

    for w in window_sizes:
        if n_hist < w or n_online < w:
            continue

        hist_starts = rng.integers(0, n_hist - w + 1, size=N_HIST_REF_WINDOWS)
        ref_windows = [hist[s:s + w] for s in hist_starts]

        candidates = []  # (end_index t, label) -- window is online[t-w+1 : t+1]
        for t in range(w - 1, n_online):
            start = t - w + 1
            if tau_index == -1 or t < tau_index:
                label = 0
            elif start >= tau_index:
                label = 1
            else:
                continue  # straddles the break -- ambiguous, skip
            candidates.append((t, label))
        if not candidates:
            continue

        pos = [c for c in candidates if c[1] == 1]
        neg = [c for c in candidates if c[1] == 0]
        n_pos = min(len(pos), N_ONLINE_POINTS_PER_SCALE // 2 + 1)
        n_neg = min(len(neg), N_ONLINE_POINTS_PER_SCALE - n_pos)
        chosen = []
        if pos:
            chosen += [pos[i] for i in rng.choice(len(pos), size=n_pos, replace=False)]
        if neg:
            chosen += [neg[i] for i in rng.choice(len(neg), size=n_neg, replace=False)]

        for t, label in chosen:
            cur_window = online[t - w + 1:t + 1]
            for ref in ref_windows:
                pairs.append({"scale": w, "current": cur_window, "reference": ref, "label": label})

        for _ in range(N_HIST_HIST_PAIRS):
            a, b = rng.integers(0, n_hist - w + 1, size=2)
            pairs.append({"scale": w, "current": hist[a:a + w], "reference": hist[b:b + w], "label": 0})

    return pairs


def sample_pairs_for_dataset(series: list[tuple], seed: int = 0) -> list[dict]:
    """`series`: list of (hist, online, tau_index) triples."""
    all_pairs = []
    for i, (hist, online, tau_index) in enumerate(series):
        pairs = sample_pairs_for_series(
            np.asarray(hist), np.asarray(online), tau_index, seed=seed + i
        )
        all_pairs.extend(pairs)
    return all_pairs
