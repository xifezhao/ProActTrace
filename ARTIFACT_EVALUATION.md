# Artifact Evaluation Appendix (IEEE / ACM 4-Badge Standard)

This document provides structured verification steps for Artifact Evaluation Committees assessing **ProActTrace** against all four IEEE/ACM artifact badges:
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

## 4. Mapping of Paper Claims, Figures, and Tables to Generated Artifacts

| Paper Item | Script | Generated Output |
|---|---|---|
| Table 1 (`tab:corpus-stats`) & App. C.2 (`tab:kappa-breakdown`) | `experiments/run_benchmark.py` | `results/main_benchmark.json` |
| Figure 2 (`fig:audit`) — Privacy--Utility Audit | `experiments/run_privacy_audit.py` | `results/privacy_audit.json`, `results/latex/fig2a_linkage.dat`, `results/latex/fig2b_predicate.dat` |
| Table 2 (`tab:main-results`) — Main Benchmark | `experiments/run_benchmark.py` | `results/main_benchmark.json` |
| Sec. 6.3 RQ1 — Staleness vs. Context-Sharing Paradox | `experiments/run_rq1_staleness.py` | `results/rq1_staleness.json` |
| Figure 3 (`fig:proactivity-frontier`) — RQ2 Pareto Frontier | `experiments/run_rq2_frontier.py` | `results/rq2_frontier.json`, `results/latex/fig3_*.dat` |
| Figure 4 (`fig:leakage-audit`) — RQ3 Leakage Inflation | `experiments/run_rq3_leakage.py` | `results/rq3_leakage.json`, `results/latex/fig4_leakage.dat` |
| Table 3 (`tab:oracle-vs-judge`) — RQ4 Oracle vs. Judge | `experiments/run_rq4_judge_audit.py` | `results/rq4_judge_audit.json` |
| Table 6 (`tab:stat-tests`) & Sensitivity Sweeps | `experiments/run_sensitivity.py` | `results/sensitivity_and_stats.json` |

## 5. Reusability & Extensibility

- **Custom Models:** Implement a backend or register a new `ModelProfile` in `configs/models.json`.
- **Custom BDD Scenarios:** Add `.feature` files under `features/` and compile them with `proacttrace.bdd_compiler.compile_bdd_file()`.
- **Custom Hypergraph Traces:** Serialize any trace matching `TemporalHypergraph.from_dict()` and pass it directly to `AnonymizationOperator` and `BranchingSandbox`.
