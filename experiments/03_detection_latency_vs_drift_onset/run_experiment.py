"""Experiment: How fast do detectors notice gradual drift?

Streaming drift scenario on AG News embeddings. We build 20 sequential
windows of 300 docs each from a sentence-transformers model. For windows
1-5 the stream is pure "World" news (reference distribution). Starting at
window 6, we linearly ramp in contamination from the "Sports" class, from
0% at window 5 up to 60% at window 20.

For each window we run three two-sample drift detectors against a fixed
reference window:
  - per-dim KS test with Bonferroni correction
  - MMD (RBF kernel) with a permutation test
  - classifier two-sample test (logistic regression AUC vs 0.5)

We sweep 3 alpha levels (0.05, 0.01, 0.001) over 5 seeds and report:
  - detection delay (windows after onset at window 6 to first SUSTAINED
    flag, i.e. two consecutive windows flagged)
  - false alarm rate on the pre-drift control windows (windows 1-5)
  - severity score trajectory per detector

Artifacts land in experiments/03_detection_latency_vs_drift_onset/.

Read results.json for headline numbers; severity_trajectories.png for the
visual of how each detector's signal evolves; detection_delay_table.md
for a quick scannable summary.
"""

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

SEED = 42
np.random.seed(SEED)

SLUG = "03_detection_latency_vs_drift_onset"
OUT_DIR = Path("experiments") / SLUG
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- scenario config ----
N_WINDOWS = 20
WINDOW_SIZE = 300
DRIFT_ONSET_WINDOW = 6  # 1-indexed; windows 1..5 are pre-drift
RAMP_END_WINDOW = 20
RAMP_END_FRAC = 0.60
REF_WINDOW_IDX = 0  # use window 1 (index 0) as reference

ALPHAS = [0.05, 0.01, 0.001]
SEEDS = [42, 43, 44, 45, 46]

MMD_PERMUTATIONS = 100
C2ST_FOLDS = 3


def contamination_fraction(window_idx_1based: int) -> float:
    """Linear ramp from 0% at DRIFT_ONSET_WINDOW-1 to RAMP_END_FRAC at RAMP_END_WINDOW."""
    if window_idx_1based < DRIFT_ONSET_WINDOW:
        return 0.0
    # at DRIFT_ONSET_WINDOW the fraction is just above 0 (we start the ramp here)
    denom = RAMP_END_WINDOW - (DRIFT_ONSET_WINDOW - 1)
    frac = (window_idx_1based - (DRIFT_ONSET_WINDOW - 1)) / denom * RAMP_END_FRAC
    return min(frac, RAMP_END_FRAC)


def load_embeddings():
    """Load AG News, embed with MiniLM, return (world_emb, sports_emb)."""
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    print("[step 1/4] loading AG News and embedding model...")
    ds = load_dataset("ag_news", split="train")
    # AG News labels: 0 World, 1 Sports, 2 Business, 3 Sci/Tech
    texts_by_label = {0: [], 1: []}
    for row in ds:
        lbl = row["label"]
        if lbl in texts_by_label and len(texts_by_label[lbl]) < 4000:
            texts_by_label[lbl].append(row["text"])
        if all(len(v) >= 4000 for v in texts_by_label.values()):
            break
    print(f"  collected {len(texts_by_label[0])} World, {len(texts_by_label[1])} Sports")

    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    print("  encoding World...")
    world_emb = model.encode(
        texts_by_label[0], batch_size=64, show_progress_bar=False, convert_to_numpy=True
    )
    print("  encoding Sports...")
    sports_emb = model.encode(
        texts_by_label[1], batch_size=64, show_progress_bar=False, convert_to_numpy=True
    )
    return world_emb.astype(np.float32), sports_emb.astype(np.float32)


# ---------- detectors ----------

def ks_detector(ref: np.ndarray, cur: np.ndarray, alpha: float):
    """Per-dim KS with Bonferroni. Severity = fraction of dims rejected at alpha."""
    d = ref.shape[1]
    pvals = np.empty(d)
    for j in range(d):
        _, p = stats.ks_2samp(ref[:, j], cur[:, j], method="asymp")
        pvals[j] = p
    corrected = pvals * d
    rejected = (corrected < alpha).sum()
    severity = rejected / d
    # flag if any dim rejects after Bonferroni
    flag = rejected > 0
    return flag, severity


def _rbf_mmd2(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    XX = np.exp(-gamma * _sqdist(X, X))
    YY = np.exp(-gamma * _sqdist(Y, Y))
    XY = np.exp(-gamma * _sqdist(X, Y))
    return XX.mean() + YY.mean() - 2 * XY.mean()


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = (A * A).sum(axis=1, keepdims=True)
    b2 = (B * B).sum(axis=1, keepdims=True)
    return np.maximum(a2 + b2.T - 2 * A @ B.T, 0.0)


def mmd_detector(ref: np.ndarray, cur: np.ndarray, alpha: float, rng: np.random.Generator):
    """MMD with RBF, permutation test. Severity = observed MMD^2."""
    # gamma via median heuristic on reference sample (subsample for speed)
    sub_n = min(200, ref.shape[0])
    idx = rng.choice(ref.shape[0], sub_n, replace=False)
    sub = ref[idx]
    d2 = _sqdist(sub, sub)
    med = np.median(d2[d2 > 0])
    gamma = 1.0 / (med + 1e-12)

    # for speed, subsample ref and cur equally
    n = min(200, ref.shape[0], cur.shape[0])
    ri = rng.choice(ref.shape[0], n, replace=False)
    ci = rng.choice(cur.shape[0], n, replace=False)
    X = ref[ri]
    Y = cur[ci]

    observed = _rbf_mmd2(X, Y, gamma)

    combined = np.vstack([X, Y])
    perm_stats = np.empty(MMD_PERMUTATIONS)
    for b in range(MMD_PERMUTATIONS):
        perm = rng.permutation(2 * n)
        Xp = combined[perm[:n]]
        Yp = combined[perm[n:]]
        perm_stats[b] = _rbf_mmd2(Xp, Yp, gamma)
    pval = (1 + (perm_stats >= observed).sum()) / (1 + MMD_PERMUTATIONS)
    flag = pval < alpha
    severity = float(max(observed, 0.0))
    return flag, severity


def c2st_detector(ref: np.ndarray, cur: np.ndarray, alpha: float, rng: np.random.Generator):
    """Classifier two-sample test. Severity = 2*|AUC - 0.5| in [0,1]."""
    n = min(ref.shape[0], cur.shape[0])
    ri = rng.choice(ref.shape[0], n, replace=False)
    ci = rng.choice(cur.shape[0], n, replace=False)
    X = np.vstack([ref[ri], cur[ci]])
    y = np.concatenate([np.zeros(n), np.ones(n)])

    skf = StratifiedKFold(n_splits=C2ST_FOLDS, shuffle=True, random_state=int(rng.integers(1e9)))
    aucs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=200, C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
    auc = float(np.mean(aucs))
    # z-test on AUC under null AUC=0.5, var ~ 1/(12*n) for balanced binormal approx;
    # use permutation-free approx: SE ~= sqrt(auc*(1-auc)/n_per_class)
    se = np.sqrt(max(auc * (1 - auc), 1e-6) / n)
    z = (auc - 0.5) / se
    pval = 1 - stats.norm.cdf(z)  # one-sided: AUC > 0.5
    flag = pval < alpha
    severity = float(2 * abs(auc - 0.5))
    return flag, severity


# ---------- streaming simulation ----------

def build_windows(world_emb, sports_emb, seed: int):
    """Return list of window embeddings for one seed."""
    rng = np.random.default_rng(seed)
    # shuffle pools so each seed gets fresh ordering
    w_perm = rng.permutation(world_emb.shape[0])
    s_perm = rng.permutation(sports_emb.shape[0])
    w_ptr, s_ptr = 0, 0

    windows = []
    for i in range(1, N_WINDOWS + 1):
        frac = contamination_fraction(i)
        n_sports = int(round(WINDOW_SIZE * frac))
        n_world = WINDOW_SIZE - n_sports

        if w_ptr + n_world > len(w_perm):
            w_perm = rng.permutation(world_emb.shape[0])
            w_ptr = 0
        if s_ptr + n_sports > len(s_perm):
            s_perm = rng.permutation(sports_emb.shape[0])
            s_ptr = 0

        w_idx = w_perm[w_ptr : w_ptr + n_world]
        s_idx = s_perm[s_ptr : s_ptr + n_sports]
        w_ptr += n_world
        s_ptr += n_sports

        parts = [world_emb[w_idx]]
        if n_sports > 0:
            parts.append(sports_emb[s_idx])
        win = np.vstack(parts)
        rng.shuffle(win)
        windows.append(win)
    return windows


def first_sustained(flags, onset_idx_1based: int):
    """Return first window index (1-based) >= onset where two consecutive flags occur.
    Returns None if never sustained.
    """
    for i in range(onset_idx_1based - 1, len(flags) - 1):
        if flags[i] and flags[i + 1]:
            return i + 1  # 1-based
    return None


def main():
    world_emb, sports_emb = load_embeddings()

    print("[step 2/4] running streaming detectors across seeds and alphas...")
    # collect per-window severity and flags per (detector, alpha, seed, window)
    records = []
    severities = {d: {a: [] for a in ALPHAS} for d in ["ks", "mmd", "c2st"]}

    for seed in SEEDS:
        print(f"  seed={seed}: building windows...")
        windows = build_windows(world_emb, sports_emb, seed)
        ref = windows[REF_WINDOW_IDX]
        rng = np.random.default_rng(seed + 1000)

        # Compute severities ONCE per window (severity doesn't depend on alpha for the
        # continuous score). For flags, we recompute per alpha via thresholds returned
        # by detectors that use p-values.
        # For simplicity (and because alpha changes the decision, not the raw stat),
        # we call detectors once and derive flags for all alphas from internal p/stat.

        # Re-run detectors but capture raw pvals/scores for multi-alpha reuse.
        for w_idx, cur in enumerate(windows, start=1):
            if w_idx == REF_WINDOW_IDX + 1:
                # skip self-comparison; record NaN-equivalents
                for det in ["ks", "mmd", "c2st"]:
                    for a in ALPHAS:
                        severities[det][a].append(
                            {"seed": seed, "window": w_idx, "severity": 0.0, "flag": False}
                        )
                continue

            # KS: compute pvals once
            d = ref.shape[1]
            pvals = np.empty(d)
            for j in range(d):
                _, p = stats.ks_2samp(ref[:, j], cur[:, j], method="asymp")
                pvals[j] = p
            corrected = pvals * d

            # MMD: compute observed + permutation null once
            sub_n = min(200, ref.shape[0])
            sub_idx = rng.choice(ref.shape[0], sub_n, replace=False)
            sub = ref[sub_idx]
            d2 = _sqdist(sub, sub)
            med = np.median(d2[d2 > 0])
            gamma = 1.0 / (med + 1e-12)
            n_mmd = min(200, ref.shape[0], cur.shape[0])
            ri = rng.choice(ref.shape[0], n_mmd, replace=False)
            ci = rng.choice(cur.shape[0], n_mmd, replace=False)
            X = ref[ri]
            Y = cur[ci]
            observed = _rbf_mmd2(X, Y, gamma)
            combined = np.vstack([X, Y])
            perm_stats = np.empty(MMD_PERMUTATIONS)
            for b in range(MMD_PERMUTATIONS):
                perm = rng.permutation(2 * n_mmd)
                perm_stats[b] = _rbf_mmd2(combined[perm[:n_mmd]], combined[perm[n_mmd:]], gamma)
            mmd_pval = (1 + (perm_stats >= observed).sum()) / (1 + MMD_PERMUTATIONS)
            mmd_sev = float(max(observed, 0.0))

            # C2ST: one AUC
            n_c = min(ref.shape[0], cur.shape[0])
            ri2 = rng.choice(ref.shape[0], n_c, replace=False)
            ci2 = rng.choice(cur.shape[0], n_c, replace=False)
            Xc = np.vstack([ref[ri2], cur[ci2]])
            yc = np.concatenate([np.zeros(n_c), np.ones(n_c)])
            skf = StratifiedKFold(
                n_splits=C2ST_FOLDS, shuffle=True, random_state=int(rng.integers(1e9))
            )
            aucs = []
            for tr, te in skf.split(Xc, yc):
                clf = LogisticRegression(max_iter=200, C=1.0)
                clf.fit(Xc[tr], yc[tr])
                p = clf.predict_proba(Xc[te])[:, 1]
                aucs.append(roc_auc_score(yc[te], p))
            auc = float(np.mean(aucs))
            se = np.sqrt(max(auc * (1 - auc), 1e-6) / n_c)
            z = (auc - 0.5) / se
            c2st_pval = 1 - stats.norm.cdf(z)
            c2st_sev = float(2 * abs(auc - 0.5))

            # per-alpha flags
            for a in ALPHAS:
                ks_rejected = int((corrected < a).sum())
                ks_sev = ks_rejected / d
                ks_flag = ks_rejected > 0
                mmd_flag = bool(mmd_pval < a)
                c2st_flag = bool(c2st_pval < a)

                severities["ks"][a].append(
                    {"seed": seed, "window": w_idx, "severity": ks_sev, "flag": ks_flag}
                )
                severities["mmd"][a].append(
                    {"seed": seed, "window": w_idx, "severity": mmd_sev, "flag": mmd_flag}
                )
                severities["c2st"][a].append(
                    {"seed": seed, "window": w_idx, "severity": c2st_sev, "flag": c2st_flag}
                )

                records.append(
                    dict(
                        seed=seed,
                        window=w_idx,
                        contamination=contamination_fraction(w_idx),
                        alpha=a,
                        ks_flag=ks_flag,
                        ks_severity=ks_sev,
                        mmd_flag=mmd_flag,
                        mmd_severity=mmd_sev,
                        c2st_flag=c2st_flag,
                        c2st_severity=c2st_sev,
                    )
                )
            if w_idx % 5 == 0:
                print(f"    seed={seed} window={w_idx}/{N_WINDOWS} done")

    df = pd.DataFrame(records)

    print("[step 3/4] computing detection delay and false alarm rates...")

    summary = {"detectors": {}, "config": {
        "n_windows": N_WINDOWS,
        "window_size": WINDOW_SIZE,
        "drift_onset_window": DRIFT_ONSET_WINDOW,
        "ramp_end_window": RAMP_END_WINDOW,
        "ramp_end_frac": RAMP_END_FRAC,
        "seeds": SEEDS,
        "alphas": ALPHAS,
    }}

    detectors = ["ks", "mmd", "c2st"]
    delay_rows = []

    for det in detectors:
        summary["detectors"][det] = {}
        for a in ALPHAS:
            sub = df[df["alpha"] == a]
            delays = []
            far_list = []
            for seed in SEEDS:
                seed_sub = sub[sub["seed"] == seed].sort_values("window")
                flags = seed_sub[f"{det}_flag"].tolist()
                # windows are 1..N_WINDOWS
                # false alarms = flags on pre-drift windows (1 .. DRIFT_ONSET_WINDOW-1)
                pre = flags[: DRIFT_ONSET_WINDOW - 1]
                far_list.append(float(np.mean(pre)) if pre else 0.0)

                detect_at = first_sustained(flags, DRIFT_ONSET_WINDOW)
                if detect_at is None:
                    delays.append(None)
                else:
                    delays.append(detect_at - DRIFT_ONSET_WINDOW)

            finite_delays = [d for d in delays if d is not None]
            miss_rate = 1 - len(finite_delays) / len(delays)
            mean_delay = float(np.mean(finite_delays)) if finite_delays else None
            median_delay = float(np.median(finite_delays)) if finite_delays else None
            mean_far = float(np.mean(far_list))

            summary["detectors"][det][str(a)] = {
                "mean_detection_delay_windows": mean_delay,
                "median_detection_delay_windows": median_delay,
                "miss_rate": miss_rate,
                "mean_false_alarm_rate": mean_far,
                "per_seed_delays": delays,
                "per_seed_false_alarm_rate": far_list,
            }
            delay_rows.append(
                dict(
                    detector=det,
                    alpha=a,
                    mean_delay=mean_delay,
                    median_delay=median_delay,
                    miss_rate=miss_rate,
                    mean_far=mean_far,
                )
            )

    results_path = OUT_DIR / "results.json"
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  wrote {results_path}")

    # severity trajectory plot: one subplot per alpha
    print("[step 4/4] plotting severity trajectories and writing markdown table...")
    fig, axes = plt.subplots(1, len(ALPHAS), figsize=(5 * len(ALPHAS), 4), sharey=False)
    if len(ALPHAS) == 1:
        axes = [axes]
    colors = {"ks": "tab:blue", "mmd": "tab:orange", "c2st": "tab:green"}

    for ax, a in zip(axes, ALPHAS):
        sub = df[df["alpha"] == a]
        for det in detectors:
            # mean severity per window across seeds, normalized to [0,1] by max over windows
            agg = sub.groupby("window")[f"{det}_severity"].mean().sort_index()
            vals = agg.values
            vmax = vals.max() if vals.max() > 0 else 1.0
            norm = vals / vmax
            ax.plot(agg.index.values, norm, label=det, color=colors[det], marker="o", markersize=3)
        ax.axvline(DRIFT_ONSET_WINDOW, color="red", linestyle="--", alpha=0.5, label="drift onset")
        ax.set_title(f"alpha={a}")
        ax.set_xlabel("window")
        ax.set_ylabel("severity (normalized)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Detector severity vs streaming drift (mean over seeds)")
    fig.tight_layout()
    plot_path = OUT_DIR / "severity_trajectories.png"
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)
    print(f"  wrote {plot_path}")

    # markdown table
    md_lines = [
        "# Detection delay vs drift onset",
        "",
        f"Drift onset at window {DRIFT_ONSET_WINDOW}. Delay = windows after onset until "
        "two consecutive flags. Miss rate = fraction of seeds that never sustained a flag. "
        "FAR = mean fraction of pre-drift windows flagged.",
        "",
        "| detector | alpha | mean delay | median delay | miss rate | mean FAR |",
        "|---|---|---|---|---|---|",
    ]
    for row in delay_rows:
        md = row["mean_delay"]
        md_s = f"{md:.2f}" if md is not None else "n/a"
        mdn = row["median_delay"]
        mdn_s = f"{mdn:.2f}" if mdn is not None else "n/a"
        md_lines.append(
            f"| {row['detector']} | {row['alpha']} | {md_s} | {mdn_s} | "
            f"{row['miss_rate']:.2f} | {row['mean_far']:.3f} |"
        )
    md_path = OUT_DIR / "detection_delay_table.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"  wrote {md_path}")

    # also save raw per-window df for future analysis
    df.to_csv(OUT_DIR / "per_window_records.csv", index=False)

    print("done.")


if __name__ == "__main__":
    try:
        main()
    except