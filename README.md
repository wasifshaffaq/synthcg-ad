# SynthCG-AD & CF-CAD

Reproducible codebase, datasets, benchmark results, figures, and IEEE journal LaTeX manuscript for:

> **SynthCG-AD: Empirically Calibrated Synthetic Traffic Generation and Dual-Subspace Sub-Millisecond Anomaly Detection for Encrypted Cloud Gaming**  
> Wasif Shaffaq and Chirag Sharma (Lovely Professional University)

## Repository Structure

- `main.tex` — Standalone `IEEEtran` journal LaTeX manuscript (upload `main.tex` + `figures/*.pdf` directly to Overleaf).
- `src/extract_pcap_features.py` — Strictly $O(1)$ per-packet streaming feature extractor converting raw `.pcap` captures into 100 ms 14-dimensional windows.
- `src/run_benchmarks.py` — Complete experimental suite running KS/RMSE/$R^2$ validation, clean-training benchmarks, A1–A6 per-attack breakdowns, real LORIA PCAP evaluation, $\beta_{\text{cpl}}$ sweep, 0%–20% training contamination robustness, WAD horizons ($p \in \{10, 20, 30\}$), and pinned single-core latency/CPU/RAM profiling.
- `src/generate_figures.py` — Generates all 5 publication figures (`.pdf` + `.png`) directly from `results/benchmark_results.json`.
- `data/real_gfn_windows.csv` — Extracted 20,472 real 100 ms windows from the 6 LORIA/INRIA GeForce NOW PCAP captures (`gfn_comp_dc`, `gfn_eq_warframe`, `Filt_gfn_hvy_trackM_Jitt1/4`, `Filt_rat10_gfn_trackmania`, `Filt_lat20_gfn_trackmania`).
- `data/synthcg_v1_corpus.csv.gz` — Generated 800-session (80,000-window) GMM-calibrated SynthCG-v1 training/test corpus.
- `results/benchmark_results.json` — Complete JSON dump of all metrics, curves, ECDFs, and resource profiles.
- `results/journal_tables_report.txt` — Human-readable summary of all experimental tables.
- `figures/` — 5 vector PDF and 300-DPI PNG figures ready for Overleaf.

## Quick Start

```bash
pip install -r requirements.txt
python src/run_benchmarks.py
python src/generate_figures.py
```

To extract 14-dimensional 100 ms windows from a raw LORIA `.pcap` trace:

```bash
python src/extract_pcap_features.py --pcap path/to/trace.pcap --condition real_clean --out windows.csv
```
