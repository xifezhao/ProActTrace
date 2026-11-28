# Datasheet for ProActTrace (Gebru et al., 2021)

This datasheet accompanies the **ProActTrace** benchmark and software artifact (Appendix C.3 of the manuscript).

## 1. Motivation
- **Purpose:** Provide a privacy-audited, counterfactual-branching resource for evaluating proactive multi-agent LLM systems on long-horizon workplace workflows using deterministic $\mathrm{MTL}_f$ temporal oracles and dual anti-leakage splits.
- **Creators:** ProActTrace Authors (see `CITATION.cff`).

## 2. Composition
- **Instances:** Each instance is a sanitized multi-agent workplace episode $\mathcal{T}_{\text{anon}} = (V'_{\text{ent}}, E'_{\text{dep}}, \mathcal{U}', t', \mathcal{F}')$ paired with sandbox replay hooks, compiled $\mathrm{MTL}_f$ behavioral monitors, blind-annotated $\mathrm{Need}(e)$ onset checkpoints (with multi-rater votes and borderline flags), and structural task predicates $\varphi_{\text{goal}} \in \mathcal{F}_{\text{struct}}$.
- **Workflow Categories:**
  1. Cross-team specification evolution
  2. Engineering issue triage
  3. Collaborative document co-editing
  4. Review and approval workflows
- **Privacy Guarantee Scope:** Contains no raw PII. The full-corpus anonymization release gate targets $\mathrm{Risk}_{\text{link}} \le \delta_{\text{priv}} = 0.10$ against the modeled structural--temporal adversary class $\mathcal{B}_{\text{adv}}$ (Local MAP + Global Hungarian). Note that this is an explicit non-DP, adversary-scoped audit (Section 3.2 & Limitations). **Synthetic micro-trace caveat:** in the standalone offline synthetic sweep (`experiments/run_privacy_audit.py` $\to$ `results/privacy_audit.json`), small 3--4 role synthetic episodes remain structurally identifiable under $k=2$ (`hungarian = 1.0`, `map = 1.0` across $\epsilon_{\text{struct}} \in [0, 0.20]$) because tiny 3--4 node role graphs have limited degree-equivalence classes.
- **RQ4 Judge Audit Scope:** Live cross-family LLM-as-a-Judge results (`qwen-plus`, `deepseek-v4.1-flash-1017`, `deepseek-v4.1-flash`) are recorded in `results/rq4_cross_family_live.json` via `experiments/run_rq4_cross_family.py`; the offline script `experiments/run_rq4_judge_audit.py` (`results/rq4_judge_audit.json`) provides calibrated simulated baselines (`Simulated-Judge-A/B (calibrated)`).

## 3. Collection & Preprocessing
- **Sanitization Pipeline ($\Psi$):**
  1. Stage 1: Multi-stage rule-based secret/credential and PII scrubbing.
  2. Stage 2: Workspace-scoped, length-matched deterministic pseudonymization via keyed PRF $h_{K_{\text{ws}}}(s)$ with immediate cryptographic key wiping, plus strictly monotone numeric encoding for order-preserving predicates.
  3. Stage 3: Causality-preserving $k$-structural anonymity heuristic (Algorithm 1) under edit budget $d_{\text{edit}} \le \epsilon_{\text{struct}}$.
  4. Stage 4: Causal-order-preserving temporal perturbation ($\delta_0 + \eta_x$) and release gate ($\mathrm{Risk}_{\text{link}} \le \delta_{\text{priv}}$, $\widehat{D}_{\mathrm{JS}} \le \varepsilon_{\text{dist}}$).
- **Synthetic Artifact Mode:** This public code release includes a deterministic synthetic corpus generator (`src/proacttrace/synthetic_corpus.py`) reproducing all structural, churn, and delayed-feedback properties without containing any real organizational text.

## 4. Intended and Prohibited Uses
- **Intended Uses:** Reproducible benchmarking and error diagnosis of proactive multi-agent LLM systems, memory-staleness evaluation, and temporal verification research.
- **Prohibited Uses:** Attempting to re-identify individuals or organizations; deploying benchmark artifacts for employee surveillance or punitive productivity scoring; extrapolating benchmark results without domain re-validation to high-stakes medical, legal, or regulated financial settings.

## 5. Distribution & Maintenance
- **Distribution:** Released via https://github.com/xifezhao/ProActTrace under the MIT License with Responsible Research Addendum (`LICENSE`).
- **Maintenance:** Maintained with semantic versioning and an issue tracker for bug reports and privacy remediation requests.
