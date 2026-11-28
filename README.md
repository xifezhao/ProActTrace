# ProActTrace

**ProActTrace: A Privacy-Preserving, Counterfactual-Branching Benchmark for Proactive Multi-Agent LLM Systems**

[![License: MIT + Responsible Research](https://img.shields.io/badge/License-MIT%20%2B%20RRA-lightgrey)](LICENSE)

> **Review & Artifact Status:** Anonymized for double-blind review (author list, DOI, and arXiv link will be added upon acceptance). See [ARTIFACT_EVALUATION.md](ARTIFACT_EVALUATION.md) for our **self-assessed** reproducibility checklist (not externally reviewed).

`ProActTrace` is a complete, zero-external-dependency Python reference implementation and reproducible evaluation suite for proactive multi-agent LLM systems over longitudinal workplace workflows.

## Key Components (Paper-to-Code Mapping)

| Paper Section / Artifact | Module / Script | Summary |
|---|---|---|
| Sec. 3.1 (Eq. 1) | `src/proacttrace/hypergraph.py` | Attributed temporal hypergraph $\mathcal{T} = (V_{\text{ent}}, E_{\text{dep}}, \mathcal{U}, t, \mathcal{F})$ and structural predicates $\mathcal{F}_{\text{struct}}$ |
| Sec. 3.2–3.3, App. B.1–B.2 (Alg. 1) | `src/proacttrace/anonymizer.py` | 4-stage anonymization operator $\Psi$: PII scrubbing, workspace-scoped length-matched PRF pseudonymization (with key wiping), causality-preserving $k$-structural heuristic, and temporal perturbation $\delta_0 + \eta_x$ |
| Sec. 5.3, App. B.3 (Fig. 2) | `src/proacttrace/linkage_audit.py` | Linkage-attack simulator (Local MAP + Global Hungarian), $\widehat{D}_{\mathrm{JS}}(L,\varrho)$, continuous $W_1$, and empirical $\epsilon_{\text{pred}} = \hat{g}(\epsilon_{\text{struct}})$ |
| Sec. 4.1 (Eq. 7) | `src/proacttrace/sandbox.py` | Deterministic snapshot-branching sandbox $\mathcal{M}_{\text{sb}}$ with exact `restore(snap(w_t)) == w_t` round-trip identity |
| Sec. 4.2, App. A.1–A.2 (Eqs. 8–9, Prop. 1) | `src/proacttrace/mtl_oracle.py` | Linear-time $O(N_\tau)$ finite-trace $\mathrm{MTL}_f$ monitors ($\Phi_{\text{fresh}}, \Phi_{\text{proact}}$), optional STL robustness margins, and constructive witness schedule $\pi_{\text{imm}}$ |
| Sec. 4.2, App. A.3 (Table 5) | `src/proacttrace/bdd_compiler.py`, `features/` | Deterministic PyTest-BDD `Given--When--Then` to $\mathrm{MTL}_f$ compiler |
| Sec. 4.3 (Eqs. 10–12) | `src/proacttrace/protocols.py`, `metrics.py` | Protocol I (Chrono-Filtered Test-All/Test-Scored), Protocol II (Project--Entity Disjoint), and metric aggregation |
| Sec. 5.1–5.2, App. C | `src/proacttrace/synthetic_corpus.py`, `annotation.py` | 4-workflow benchmark trace generator and Fleiss' $\kappa_{\text{Fleiss}}$ breakdown |
| Sec. 6.1–6.3, App. D | `src/proacttrace/scaffolds.py`, `llm_judge.py`, `stats.py` | Multi-agent scaffolds (Hard Isolation vs. Full Sharing, Vector RAG vs. TTL, Conservative/Balanced/Aggressive), RQ4 LLM-as-a-Judge, paired bootstrap CI, Wilcoxon, Holm--Bonferroni |
| Sec. 6.2–6.3 (Live API, $S=3$) | `experiments/run_expanded_live_api.py` | Full-split ($S=3$) live API evaluation (`qwen3.5-flash`, `qwen-plus`, `deepseek-v4.1-flash*`) $\to$ `results/expanded_live_api.json` |
| Sec. 6.2 (Open-Weight GPU) | `experiments/run_colab_open_weight.py` | Local open-weight evaluation (`Qwen2.5-1.5B/3B-Instruct`, Tesla T4 FP16) $\to$ `results/open_weight_gpu.json` |
| Sec. 6.3 RQ4 (Live Cross-Family) | `experiments/run_rq4_cross_family.py` | Live cross-family LLM-as-a-Judge audit on 32 stratified trajectories $\to$ `results/rq4_cross_family_live.json` |
| Sec. 6.3 RQ4 (Offline Simulated) | `experiments/run_rq4_judge_audit.py` | Offline calibrated simulation (`Simulated-Judge-A/B (calibrated)`) $\to$ `results/rq4_judge_audit.json` |

## Quickstart

Requires **Python >= 3.10** (standard library only; no GPU or API keys required for deterministic offline reproduction).

```bash
# 1. Run full unit & integration test suite
make test

# 2. Fast kick-the-tires verification (~5 seconds)
make kick-the-tires

# 3. Full offline reproduction of all tables, figures, and PGFPlots .dat artifacts
make reproduce

# 4. Optional: Live API & Cross-Family RQ4 reproduction (requires DASHSCOPE_API_KEY / OPENAI_API_KEY)
PYTHONPATH=src:. python3 experiments/run_expanded_live_api.py
PYTHONPATH=src:. python3 experiments/run_rq4_cross_family.py
```

Pre-generated live API, open-weight Colab T4 GPU, and cross-family RQ4 outputs from the paper are committed under `results/` (`results/expanded_live_api.json`, `results/open_weight_gpu.json`, `results/rq4_cross_family_live.json`). Note that `experiments/run_rq4_judge_audit.py` is an offline calibrated simulation (`Simulated-Judge-A/B (calibrated)`), whereas `experiments/run_rq4_cross_family.py` invokes live judge models.

Or run via Docker:

```bash
docker build -t proacttrace:1.0 .
docker run --rm -v "$(pwd)/results:/workspace/ProActTrace/results" proacttrace:1.0
```

## Responsible Research & Ethics

Raw enterprise traces are never distributed. All code and synthetic artifacts are governed by [LICENSE](LICENSE) (MIT + Responsible Research Addendum) and documented in [DATASHEET.md](DATASHEET.md), explicitly prohibiting re-identification attempts and workplace surveillance misuse.
