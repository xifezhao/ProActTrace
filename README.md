# ProActTrace

**ProActTrace: A Privacy-Preserving, Counterfactual-Branching Benchmark for Proactive Multi-Agent LLM Systems**

[![Artifacts Available](https://img.shields.io/badge/ACM%2FIEEE-Artifacts%20Available-brightgreen)](ARTIFACT_EVALUATION.md)
[![Artifacts Functional](https://img.shields.io/badge/ACM%2FIEEE-Artifacts%20Functional-blue)](ARTIFACT_EVALUATION.md)
[![Artifacts Reusable](https://img.shields.io/badge/ACM%2FIEEE-Artifacts%20Reusable-teal)](ARTIFACT_EVALUATION.md)
[![Results Reproduced](https://img.shields.io/badge/ACM%2FIEEE-Results%20Reproduced-orange)](ARTIFACT_EVALUATION.md)
[![License: MIT + Responsible Research](https://img.shields.io/badge/License-MIT%20%2B%20RRA-lightgrey)](LICENSE)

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

## Quickstart

Requires **Python >= 3.10** (standard library only; no GPU or API keys required for deterministic offline reproduction).

```bash
# 1. Run full unit & integration test suite
make test

# 2. Fast kick-the-tires verification (~5 seconds)
make kick-the-tires

# 3. Full reproduction of all tables, figures, and PGFPlots .dat artifacts
make reproduce
```

Or run via Docker:

```bash
docker build -t proacttrace:1.0 .
docker run --rm -v "$(pwd)/results:/workspace/ProActTrace/results" proacttrace:1.0
```

## Responsible Research & Ethics

Raw enterprise traces are never distributed. All code and synthetic artifacts are governed by [LICENSE](LICENSE) (MIT + Responsible Research Addendum) and documented in [DATASHEET.md](DATASHEET.md), explicitly prohibiting re-identification attempts and workplace surveillance misuse.
