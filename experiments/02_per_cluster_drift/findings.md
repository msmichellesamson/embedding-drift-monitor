# Per-cluster drift: can global detectors catch localized shift? (work in progress)

**Question.** When drift only affects one semantic cluster of the embedding space, do global two-sample tests (MMD, classifier) still detect it, or do we need per-cluster monitoring?

**Status.** Script ran but did not finish cleanly: exit None (0.0s).

**What was tried.** Embed ~3000 AG News samples with all-MiniLM-L6-v2 (CPU). Fit KMeans (k=4) on a reference split. Construct test sets where only ONE cluster is partially replaced by out-of-distribution text (swap 'sports' articles for 'science' at mixing rates 0%, 10%, 25%, 50%). Run three detectors on each test set: (a) global MMD with permutation, (b) global classifier two-sample test (reusing experiment 01's setup), (c) per-cluster MMD with Bonferroni correction across clusters. Report detection (reject H0 at α=0.01) and effect sizes per condition.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.
