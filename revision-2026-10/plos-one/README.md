# Window retrieval costs in streaming inference

This PLOS ONE draft reanalyses the archived DASH timing results. The JSS sources, raw data, model files and original manifests are unchanged. The two PDFs can be built without downloading the input datasets.

## Build and check

Run these commands from revision-2026-10/plos-one with Python 3.10 or newer and TeX Live installed.

```sh
python check.py
latexmk -pdf -halt-on-error DASH_PLOS_ONE.tex
latexmk -pdf -halt-on-error DASH_S1.tex
```

Use Python with assertions enabled. The three generated TeX fragments are included for standalone compilation. The checker needs the parent directory's SHA256SUMS.json, four CSVs in evidence_recomputed and the four per_repeat.csv files under breadth_runs. It checks these eight file digests, rebuilds Tables 1 and 2 and the S1 repeat tables, checks label mismatches and memory checkpoints, and prints the exploratory regression coefficients. The archival manifest covers the original data, not the newly written article.

The source of the original measurements is [dash-bound-state at 5335376](https://github.com/swk99/dash-bound-state/tree/53353760db37921a8da5e231169d9dcec3027cff). See the parent README and scripts/reanalyse.py for the original request-level workflow. This revision starts from repeat summaries. No latency measurement or model training was repeated.

## Changes and remaining checks

- The manuscript distinguishes a deliberately redundant retrieval from an optimised alternative. Single-entry and atomic-return controls remain proposed experiments.
- All 28 conditions are shown, including nine additional conditions flagged by the local reference. S1 replaces the old table numbering with complete tables for the original comparison and all four additional runs. Historical predictive scores and unrelated earlier experiments are excluded.
- The fitted intercept is an extrapolation. The original emphasis on P99 is disclosed alongside the retrospective P50 analysis.
- The [threshold fix](https://github.com/swk99/dash-bound-state/tree/fix/precision-recall-alignment) applies to future training. It does not change the stored models or resolve the historical overlap between validation and evaluation rows.
- Before submission, both authors should verify affiliations, contributions, disclosures, data redistribution terms and the description of AI use. Confirm the journal's submission fields and archive the final source and data version. The local training export was not verified in this reanalysis. No independent predictive test is claimed.
