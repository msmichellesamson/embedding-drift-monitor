# How fast do detectors notice gradual drift? (work in progress)

**Question.** When drift ramps in gradually over time rather than appearing as a sharp break, how many windows does each detector take to fire, and at what false-alarm cost?

**Status.** Script ran but did not finish cleanly: exit 1 (0.0s).

**What was tried.** Using AG News embeddings from a small sentence-transformers model (all-MiniLM-L6-v2, CPU), construct a streaming scenario: 20 sequential windows of 300 docs each, where the fraction of off-topic (contaminating class) documents ramps linearly from 0% at window 5 to 60% at window 20. Run per-dim KS (Bonferroni), MMD with permutation, and classifier two-sample on each window vs a fixed reference window. Repeat across 5 seeds and 3 alpha levels (0.05, 0.01, 0.001). Report detection delay (windows from drift onset to first sustained flag), false alarm rate on pre-drift windows, and per-window severity score.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.

```
File "/tmp/portfolio-agent/embedding-drift-monitor/experiments/03_detection_latency_vs_drift_onset/run_experiment.py", line 487
    except
          ^
SyntaxError: expected ':'
```
