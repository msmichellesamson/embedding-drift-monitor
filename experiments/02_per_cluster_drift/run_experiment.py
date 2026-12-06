"""Experiment 02: Per-cluster drift detection.

Question: When drift only affects one semantic cluster of the embedding space,
do global two-sample tests (MMD, classifier) still detect it, or do we need
per-cluster monitoring?

Method: Embed ~3000 AG News samples with all-MiniLM-L6-v2. Fit KMeans (k=4)
on reference embeddings. Construct test sets where only ONE cluster is
partially replaced by OOD text at mixing rates {0, 10, 25, 50}%. Run three
detectors on each test set: (a) global MMD with permutation test,
(b) global classifier two-sample test, (c) per-cluster MMD with Bonferroni
correction. Report detection (reject H0 at alpha=0.01) and effect sizes.

Output: results.json plus two PNG figures under experiments/02_per_cluster_drift/.
Read results.json["summary"] for the headline table.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SEED = 42
np.random.seed(SEED)

OUT_DIR = Path("experiments/02_per_cluster_drift")
ALPHA = 0.01
N_PERM = 200  # permutations for MMD p-value
K_CLUSTERS = 4
MIXING_RATES = [0.0, 0.10, 0.25, 0.50]
AFFECTED_TOPIC = "Sports"   # cluster to corrupt
OOD_TOPIC = "Sci/Tech"      # what we swap in


def rbf_mmd2(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """Biased MMD^2 estimate with an RBF kernel. Vectorized."""
    gamma = 1.0 / (2.0 * sigma * sigma)

    def k(A, B):
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        aa = np.sum(A * A, axis=1)[:, None]
        bb = np.sum(B * B, axis=1)[None, :]
        ab = A @ B.T
        d2 = np.maximum(aa + bb - 2 * ab, 0.0)
        return np.exp(-gamma * d2)

    Kxx = k(X, X)
    Kyy = k(Y, Y)
    Kxy = k(X, Y)
    return float(Kxx.mean() + Kyy.mean() - 2 * Kxy.mean())


def median_heuristic_sigma(Z: np.ndarray, max_n: int = 500) -> float:
    rng = np.random.default_rng(SEED)
    if Z.shape[0] > max_n:
        idx = rng.choice(Z.shape[0], size=max_n, replace=False)
        Z = Z[idx]
    # pairwise distances
    d = Z[:, None, :] - Z[None, :, :]
    dist = np.sqrt(np.sum(d * d, axis=-1))
    iu = np.triu_indices_from(dist, k=1)
    med = np.median(dist[iu])
    return float(med if med > 1e-8 else 1.0)


def mmd_permutation_test(X: np.ndarray, Y: np.ndarray, sigma: float,
                         n_perm: int = N_PERM, seed: int = SEED):
    """Return (mmd2_observed, p_value)."""
    rng = np.random.default_rng(seed)
    observed = rbf_mmd2(X, Y, sigma)
    Z = np.concatenate([X, Y], axis=0)
    n = X.shape[0]
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(Z.shape[0])
        Xp = Z[perm[:n]]
        Yp = Z[perm[n:]]
        stat = rbf_mmd2(Xp, Yp, sigma)
        if stat >= observed:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return observed, p


def classifier_two_sample_test(X: np.ndarray, Y: np.ndarray, seed: int = SEED):
    """Binary classifier auc with a permutation null. Returns (auc, p)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from scipy import stats

    Z = np.concatenate([X, Y], axis=0)
    y = np.concatenate([np.zeros(len(X)), np.ones(len(Y))])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = np.zeros(len(y))
    for tr, te in skf.split(Z, y):
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(Z[tr], y[tr])
        probs[te] = clf.predict_proba(Z[te])[:, 1]
    auc = float(roc_auc_score(y, probs))
    # Analytic Mann-Whitney U based p-value as a cheap null for AUC.
    # H0: AUC = 0.5. Use Wilcoxon rank-sum on probs by label.
    pos = probs[y == 1]
    neg = probs[y == 0]
    try:
        _, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    except ValueError:
        p = 1.0
    return auc, float(p)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[step 1/5] loading AG News and model...")
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    ds = load_dataset("ag_news", split="train")
    label_names = ds.features["label"].names  # ['World','Sports','Business','Sci/Tech']
    print(f"         labels: {label_names}")

    # Subsample balanced across topics
    per_class = 750
    rng = np.random.default_rng(SEED)
    texts_by_label = {name: [] for name in label_names}
    for ex in ds:
        name = label_names[ex["label"]]
        if len(texts_by_label[name]) < per_class * 2:
            texts_by_label[name].append(ex["text"])
    # trim to balanced size and shuffle
    sampled = {}
    for name, arr in texts_by_label.items():
        idx = rng.permutation(len(arr))[: per_class * 2]
        sampled[name] = [arr[i] for i in idx]
    total_docs = sum(len(v) for v in sampled.values())
    print(f"         sampled {total_docs} docs across {len(label_names)} topics")

    print("[step 2/5] embedding (all-MiniLM-L6-v2, CPU)...")
    t0 = time.time()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    emb_by_label = {}
    for name, docs in sampled.items():
        emb = model.encode(docs, batch_size=64, show_progress_bar=False,
                           convert_to_numpy=True, normalize_embeddings=True)
        emb_by_label[name] = emb.astype(np.float32)
    print(f"         embedding took {time.time()-t0:.1f}s; dim={emb_by_label[label_names[0]].shape[1]}")

    # Build reference and candidate pools. Split each topic's 2*per_class
    # into [reference | test-pool].
    ref_parts, test_parts = {}, {}
    for name, emb in emb_by_label.items():
        ref_parts[name] = emb[:per_class]
        test_parts[name] = emb[per_class:]
    reference = np.concatenate([ref_parts[n] for n in label_names], axis=0)
    print(f"         reference shape: {reference.shape}")

    print("[step 3/5] fitting KMeans and mapping clusters to topics...")
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=K_CLUSTERS, random_state=SEED, n_init=10)
    ref_labels = km.fit_predict(reference)
    # topic labels for reference (block order == label_names order)
    ref_topic = np.concatenate([
        np.full(per_class, i, dtype=int) for i in range(len(label_names))
    ])
    # map cluster id -> dominant topic
    cluster_to_topic = {}
    for c in range(K_CLUSTERS):
        topics_in_c = ref_topic[ref_labels == c]
        if len(topics_in_c) == 0:
            cluster_to_topic[c] = -1
            continue
        vals, counts = np.unique(topics_in_c, return_counts=True)
        cluster_to_topic[c] = int(vals[np.argmax(counts)])
    for c, t in cluster_to_topic.items():
        name = label_names[t] if t >= 0 else "none"
        n_in_c = int((ref_labels == c).sum())
        print(f"         cluster {c}: n={n_in_c}, dominant='{name}'")

    affected_topic_idx = label_names.index(AFFECTED_TOPIC)
    ood_topic_idx = label_names.index(OOD_TOPIC)
    # find cluster whose dominant topic is the affected one
    affected_cluster = None
    for c, t in cluster_to_topic.items():
        if t == affected_topic_idx:
            affected_cluster = c
            break
    if affected_cluster is None:
        # fallback: most 'sports'-heavy cluster
        counts = []
        for c in range(K_CLUSTERS):
            topics_in_c = ref_topic[ref_labels == c]
            counts.append((topics_in_c == affected_topic_idx).sum())
        affected_cluster = int(np.argmax(counts))
    print(f"         corrupting cluster {affected_cluster} "
          f"(dominant='{label_names[cluster_to_topic[affected_cluster]]}') "
          f"with '{OOD_TOPIC}' samples")

    print("[step 4/5] running detectors across mixing rates...")
    sigma = median_heuristic_sigma(reference)
    print(f"         rbf sigma (median heuristic) = {sigma:.4f}")

    # Precompute per-cluster reference partitions
    ref_by_cluster = {c: reference[ref_labels == c] for c in range(K_CLUSTERS)}

    results = {
        "config": {
            "seed": SEED,
            "alpha": ALPHA,
            "n_perm": N_PERM,
            "k_clusters": K_CLUSTERS,
            "mixing_rates": MIXING_RATES,
            "affected_topic": AFFECTED_TOPIC,
            "ood_topic": OOD_TOPIC,
            "affected_cluster": int(affected_cluster),
            "cluster_to_topic": {str(k): label_names[v] if v >= 0 else "none"
                                 for k, v in cluster_to_topic.items()},
            "reference_n": int(reference.shape[0]),
            "sigma": sigma,
        },
        "runs": [],
    }

    # pool of candidate OOD embeddings for swapping
    ood_pool = test_parts[OOD_TOPIC]
    affected_pool = test_parts[AFFECTED_TOPIC]

    for rate in MIXING_RATES:
        print(f"\n         --- mixing rate {int(rate*100)}% ---")
        # Build a test set the same size as reference, with same per-topic counts
        # as the reference block, except inside the affected topic we swap
        # `rate` fraction of its samples for OOD samples.
        test_blocks = []
        test_labels_topic = []
        for i, name in enumerate(label_names):
            pool = test_parts[name]
            n = per_class
            if i == affected_topic_idx:
                n_swap = int(round(rate * n))
                n_keep = n - n_swap
                kept = pool[:n_keep]
                swapped = ood_pool[:n_swap] if n_swap > 0 else ood_pool[:0]
                block = np.concatenate([kept, swapped], axis=0) if n_swap else kept
            else:
                block = pool[:n]
            test_blocks.append(block)
            test_labels_topic.append(np.full(block.shape[0], i, dtype=int))
        test = np.concatenate(test_blocks, axis=0)
        # assign clusters for the test set using the fitted KMeans
        test_clusters = km.predict(test)

        run = {"mixing_rate": rate, "detectors": {}}

        # (a) global MMD
        t0 = time.time()
        mmd2, p_mmd = mmd_permutation_test(reference, test, sigma, n_perm=N_PERM, seed=SEED)
        dt = time.time() - t0
        run["detectors"]["global_mmd"] = {
            "mmd2": mmd2, "p_value": p_mmd,
            "reject": bool(p_mmd < ALPHA), "seconds": dt,
        }
        print(f"           global MMD:        mmd2={mmd2:.5f}  p={p_mmd:.4f}  "
              f"reject={p_mmd<ALPHA}  ({dt:.1f}s)")

        # (b) classifier two-sample test
        t0 = time.time()
        auc, p_clf = classifier_two_sample_test(reference, test, seed=SEED)
        dt = time.time() - t0
        run["detectors"]["global_classifier"] = {
            "auc": auc, "p_value": p_clf,
            "reject": bool(p_clf < ALPHA), "seconds": dt,
        }
        print(f"           global classifier: auc={auc:.3f}   p={p_clf:.2e} "
              f"reject={p_clf<ALPHA}  ({dt:.1f}s)")

        # (c) per-cluster MMD with Bonferroni across clusters
        t0 = time.time()
        per_cluster = {}
        pvals = []
        for c in range(K_CLUSTERS):
            Xc = ref_by_cluster[c]
            Yc = test[test_clusters == c]
            if len(Xc) < 10 or len(Yc) < 10:
                per_cluster[str(c)] = {"n_ref": int(len(Xc)), "n_test": int(len(Yc)),
                                       "mmd2": None, "p_value": 1.0, "skipped": True}
                pvals.append(1.0)
                continue
            # cap size for permutation speed
            cap = 300
            if len(Xc) > cap:
                Xc = Xc[rng.choice(len(Xc), size=cap, replace=False)]
            if len(Yc) > cap:
                Yc = Yc[rng.choice(len(Yc), size=cap, replace=False)]
            mmd2_c, p_c = mmd_permutation_test(Xc, Yc, sigma,
                                                n_perm=N_PERM, seed=SEED + c)
            per_cluster[str(c)] = {
                "n_ref": int(len(Xc)), "n_test": int(len(Yc)),
                "mmd2": mmd2_c, "p_value": p_c, "skipped": False,
                "dominant_topic": label_names[cluster_to_topic[c]],
            }
            pvals.append(p_c)
        dt = time.time() - t0
        # Bonferroni: reject if any p < alpha / K
        bonf_threshold = ALPHA / K_CLUSTERS
        any_reject = any(p < bonf_threshold for p in pvals)
        run["detectors"]["per_cluster_mmd"] = {
            "per_cluster": per_cluster,
            "bonferroni_threshold": bonf_threshold,
            "min_p": float(min(pvals)) if pvals else 1.0,
            "reject": bool(any_reject),
            "seconds": dt,
        }
        print(f"           per-cluster MMD:   min_p={min(pvals):.4f}  "
              f"bonf_thr={bonf_threshold:.4f}  reject={any_reject}  ({dt:.1f}s)")
        # Show which cluster triggered
        for c in range(K_CLUSTERS):
            pc = per_cluster[str(c)]
            if not pc.get("skipped") and pc["p_value"] < bonf_threshold:
                print(f"             -> cluster {c} ('{pc.get('dominant_topic','?')}') "
                      f"flags: mmd2={pc['mmd2']:.5f} p={pc['p_value']:.4f}")

        results["runs"].append(run)

    print("\n[step 5/5] writing artifacts...")

    # Headline summary table: rate -> which detectors fired + key stats
    summary = []
    for run in results["runs"]:
        d = run["detectors"]
        row = {
            "mixing_rate": run["mixing_rate"],
            "global_mmd_reject": d["global_mmd"]["reject"],
            "global_mmd_p": d["global_mmd"]["p_value"],
            "global_mmd_mmd2": d["global_mmd"]["mmd2"],
            "global_classifier_reject": d["global_classifier"]["reject"],
            "global_classifier_auc": d["global_classifier"]["auc"],
            "global_classifier_p": d["global_classifier"]["p_value"],
            "per_cluster_reject": d["per_cluster_mmd"]["reject"],
            "per_cluster_min_p": d["per_cluster_mmd"]["min_p"],
            "affected_cluster_mmd2": d["per_cluster_mmd"]["per_cluster"][str(affected_cluster)].get("mmd2"),
            "affected_cluster_p": d["per_cluster_mmd"]["per_cluster"][str(affected_cluster)].get("p_value"),
        }
        summary.append(row)
    results["summary"] = summary

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"         wrote {OUT_DIR/'results.json'}")

    # Plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Detection heatmap
    detectors = ["global_mmd", "global_classifier", "per_cluster_mmd"]
    det_labels = ["global MMD", "global classifier", "per-cluster MMD (Bonf.)"]
    H = np.zeros((len(detectors), len(MIXING_RATES)))
    for j, run in enumerate(results["runs"]):
        for i, det in enumerate(detectors):
            H[i, j] = 1.0 if run["detectors"][det]["reject"] else 0.0
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(H, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(MIXING_RATES)))
    ax.set_xticklabels([f"{int(r*100)}%" for r in MIXING_RATES])
    ax.set_yticks(range(len(detectors)))
    ax.set_yticklabels(det_labels)
    ax.set_xlabel(f"mixing rate ({AFFECTED_TOPIC} replaced by {OOD_TOPIC})")
    ax.set_title(f"drift detection at alpha={ALPHA}")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, "reject" if H[i, j] > 0.5 else "miss",
                    ha="center", va="center",
                    color="black" if H[i, j] < 0.5 else "white", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "detection_heatmap.png", dpi=140)
    plt.close(fig)
    print(f"         wrote {OUT_DIR/'detection_heatmap.png'}")

    # MMD by cluster across mixing rates
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [r * 100 for r in MIXING_RATES]
    # affected cluster
    aff = [row["affected_cluster_mmd2"] or 0.0 for row in summary]
    glob = [row["global_mmd_mmd2"] for row in summary]
    ax.plot(xs, aff, marker="o",
            label=f"affected cluster {affected_cluster} ({AFFECTED_TOPIC})")
    ax.plot(xs, glob, marker="s", label="global MMD")
    # other clusters, averaged
    others_avg = []
    for run in results["runs"]:
        pc = run["detectors"]["per_cluster_mmd"]["per_cluster"]
        vals = [pc[str(c)]["mmd2"] for c in range(K_CLUSTERS)
                if c != affected_cluster and not pc[str(c)].get("skipped")
                and pc[str(c)]["mmd2"] is not None]
        others_avg.append(float(np.mean(vals)) if vals else 0.0)
    ax.plot(xs, others_avg, marker="^", linestyle="--",
            label="mean of other clusters")
    ax.set_xlabel("mixing rate (%)")
    ax.set_ylabel("MMD^2 (RBF, median-heuristic sigma)")
    ax.set_title("where does the drift signal actually show up?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mmd_by_cluster.png", dpi=140)
    plt.close(fig)
    print(f"         wrote {OUT_DIR/'mmd_by_cluster.png'}")

    print("\ndone.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: experiment failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
```