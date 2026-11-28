"""ProActTrace: A Privacy-Preserving, Counterfactual-Branching Benchmark
for Proactive Multi-Agent LLM Systems.

This package implements all formalisms, algorithms, monitors, protocols,
and empirical audit pipelines described in the ProActTrace manuscript:
  - Section 3 & Appendix B: Attributed temporal hypergraph, 4-stage
    structure-preserving anonymization operator (Psi), causality-preserving
    k-structural anonymity heuristic (Algorithm 1), and linkage-attack
    simulator (Local MAP + Global Hungarian).
  - Section 4 & Appendix A: Deterministic snapshot-branching sandbox (M_sb),
    executable finite-trace Metric Temporal Logic (MTL_f) monitors with
    optional STL quantitative robustness, PyTest-BDD scenario compiler,
    and dual anti-leakage evaluation protocols (Protocol I & Protocol II).
  - Section 5 & Appendix C: Reproducible 4-workflow benchmark trace
    generator and multi-annotator Fleiss' kappa agreement calculator.
  - Section 6 & Appendix D: Standardized multi-agent scaffolds, RAG/TTL
    memory baselines, information-matched LLM-as-a-Judge baseline, and
    paired bootstrap / Wilcoxon / Holm-Bonferroni statistical testing.
"""

__version__ = "1.0.0"

from proacttrace.hypergraph import (
    DependencyHyperedge,
    EntityNode,
    HumanFeedback,
    InvocationCall,
    NeedAnnotation,
    StructuralPredicate,
    TemporalHypergraph,
)
from proacttrace.anonymizer import (
    AnonymizationConfig,
    AnonymizationOperator,
    AnonymizationResult,
    k_structural_anonymize,
)
from proacttrace.mtl_oracle import (
    MTLParameters,
    MTLTrace,
    MTLVerdict,
    evaluate_phi_fresh,
    evaluate_phi_proact,
    constructive_witness_schedule,
)
from proacttrace.sandbox import BranchingSandbox, SandboxSnapshot, WorldState

__all__ = [
    "__version__",
    "DependencyHyperedge",
    "EntityNode",
    "HumanFeedback",
    "InvocationCall",
    "NeedAnnotation",
    "StructuralPredicate",
    "TemporalHypergraph",
    "AnonymizationConfig",
    "AnonymizationOperator",
    "AnonymizationResult",
    "k_structural_anonymize",
    "MTLParameters",
    "MTLTrace",
    "MTLVerdict",
    "evaluate_phi_fresh",
    "evaluate_phi_proact",
    "constructive_witness_schedule",
    "BranchingSandbox",
    "SandboxSnapshot",
    "WorldState",
]
