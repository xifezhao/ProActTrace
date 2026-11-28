# Artifact Evaluation Appendix (Self-Assessed Checklist)

This document provides **self-assessed** verification steps (not externally reviewed) for Artifact Evaluation Committees assessing **ProActTrace** against standard artifact criteria:
1. **Artifacts Available**
2. **Artifacts Evaluated — Functional**
3. **Artifacts Evaluated — Reusable**
4. **Results Reproduced**

---

## 1. Artifact Identification & Availability

- **Repository URL:** https://github.com/xifezhao/ProActTrace
- **Citation Metadata:** `CITATION.cff`
- **License:** MIT License with Responsible Research Addendum (`LICENSE`)
- **Dataset Governance:** `DATASHEET.md` (Gebru et al., 2021)

## 2. Hardware & Software Requirements

- **OS:** macOS, Linux, or Windows (WSL2), or Docker (`Dockerfile`).
- **Python:** >= 3.10 (zero third-party runtime dependencies for core library and offline reproduction).
- **Hardware:** Standard CPU (2+ cores, 2 GB RAM). No GPU required.
- **Optional Live LLM Execution:** Set `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE`) to use `proacttrace.scaffolds.OpenAICompatibleBackend`.

## 3. Step-by-Step Verification

### Step A: Unit & Formal Property Tests (~1 second)
Verifies causal hypergraph invariants, 4-stage anonymization $\Psi$ (including key wiping, Algorithm 1 edit budgets, and strict causal order preservation), exact `restore(snap(w_t)) == w_t` round-trip identity, Proposition 1 constructive realizability of $\Phi_{\text{proact}}$ via $\pi_{\text{imm}}$, BDD-to-$\mathrm{MTL}_f$ compilation, Protocol I/II zero cross-boundary overlap, Fleiss' $\kappa$, and Wilcoxon/Holm--Bonferroni statistics:

```bash
make test
```

Expected output: all unit and integration tests pass with `OK`.

### Step B: Kick-the-Tires Smoke Reproduction (~5 seconds)
Executes the entire end-to-end experimental pipeline (Privacy Audit, Main Benchmark, RQ1, RQ2, RQ3, RQ4, Sensitivity & Stat Tests) on a compact corpus and writes JSON + PGFPlots `.dat` artifacts to `results/`:

```bash
make kick-the-tires
```

### Step C: Full Reproduction (~20–40 seconds)
Runs the full multi-seed evaluation and exports all tables and figure data files to `results/` and `results/latex/`:

```bash
make reproduce
```

### Step D: Live API, Open-Weight GPU & Cross-Family RQ4 Reproduction (Optional)
Committed outputs from the paper's live API, Colab T4 open-weight GPU, and cross-family RQ4 runs are included in `results/`. To re-run live endpoints (requires `DASHSCOPE_API_KEY` or `OPENAI_API_KEY`):

```bash
PYTHONPATH=src:. python3 experiments/run_expanded_live_api.py
PYTHONPATH=src:. python3 experiments/run_rq4_cross_family.py
```

For open-weight GPU evaluation (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, requires `torch` + `transformers` + CUDA):
```bash
PYTHONPATH=src:. python3 experiments/run_colab_open_weight.py
```

## 4. Mapping of Paper Claims, Figures, and Tables to Generated Artifacts

| Paper Item | Script | Generated Output |
|---|---|---|
| Table 2 (`tab:corpus-stats`) & App. C.2 (`tab:kappa-breakdown`) | `experiments/run_benchmark.py` | `results/main_benchmark.json` |
| Figure 2 (`fig:audit`) — Privacy--Utility Audit | `experiments/run_privacy_audit.py` | `results/privacy_audit.json`, `results/latex/fig2a_linkage.dat`, `results/latex/fig2b_predicate.dat` |
| Table 3 (`tab:main-results`) — Main Benchmark (Offline) | `experiments/run_benchmark.py` | `results/main_benchmark.json` |
| Table 3 (`tab:main-results`) — Live API ($S=3$) | `experiments/run_expanded_live_api.py` | `results/expanded_live_api.json` |
| Table 3 (`tab:main-results`) — Open-Weight GPU ($S=3$) | `experiments/run_colab_open_weight.py` | `results/open_weight_gpu.json` |
| Sec. 6.3 RQ1 — Staleness vs. Context-Sharing Paradox | `experiments/run_rq1_staleness.py` | `results/rq1_staleness.json` |
| Figure 3 (`fig:proactivity-frontier`) — RQ2 Pareto Frontier | `experiments/run_rq2_frontier.py` | `results/rq2_frontier.json`, `results/latex/fig3_*.dat` |
| Figure 4 (`fig:leakage-audit`) — RQ3 Leakage Inflation | `experiments/run_rq3_leakage.py` | `results/rq3_leakage.json`, `results/latex/fig4_leakage.dat` |
| Table 4 (`tab:oracle-vs-judge`) — RQ4 Live Cross-Family Judge | `experiments/run_rq4_cross_family.py` | `results/rq4_cross_family_live.json` |
| Sec. 6.3 RQ4 (Offline Simulated Reference) | `experiments/run_rq4_judge_audit.py` | `results/rq4_judge_audit.json` |
| Table 11 (`tab:stat-tests`) & Sensitivity Sweeps | `experiments/run_sensitivity.py` | `results/sensitivity_and_stats.json` |

## 5. Reusability & Extensibility

- **Custom Models:** Implement a backend or register a new `ModelProfile` in `configs/models.json`.
- **Custom BDD Scenarios:** Add `.feature` files under `features/` and compile them with `proacttrace.bdd_compiler.compile_bdd_file()`.
- **Custom Hypergraph Traces:** Serialize any trace matching `TemporalHypergraph.from_dict()` and pass it directly to `AnonymizationOperator` and `BranchingSandbox`.
