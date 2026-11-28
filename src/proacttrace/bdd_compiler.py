"""PyTest-BDD to Executable MTL_f Monitor Compiler (Section 4.2 & Appendix A.3).

Deterministically compiles structured Given--When--Then scenarios (Table 5 /
tab:bdd-compilation) into parameterized executable MTL_f monitor callables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from proacttrace.mtl_oracle import (
    MTLParameters,
    MTLTrace,
    MTLVerdict,
    evaluate_phi_fresh,
    evaluate_phi_proact,
)

_SCENARIO_RE = re.compile(r"^\s*Scenario:\s*(.+)$")
_STEP_RE = re.compile(r"^\s*(Given|When|Then|And)\s+(.+)$")
_PARAM_RE = re.compile(r"<([A-Za-z0-9_]+)>\s*=\s*([0-9.]+)")


@dataclass
class CompiledBDDMonitor:
    """Executable MTL_f monitor deterministically compiled from a BDD scenario."""

    scenario_name: str
    formula_type: str  # "phi_fresh" or "phi_proact"
    params: MTLParameters
    raw_steps: List[str] = field(default_factory=list)

    def monitor(self, trace: MTLTrace, include_implicit_stale: bool = False) -> MTLVerdict:
        if self.formula_type == "phi_fresh":
            return evaluate_phi_fresh(trace, self.params, include_implicit_stale=include_implicit_stale)
        if self.formula_type == "phi_proact":
            return evaluate_phi_proact(trace, self.params)
        raise ValueError(f"Unsupported compiled formula_type={self.formula_type!r}")


def compile_bdd_text(
    feature_text: str,
    default_params: Optional[MTLParameters] = None,
) -> List[CompiledBDDMonitor]:
    """Compile structured PyTest-BDD .feature text into executable MTL_f monitors."""
    base = default_params or MTLParameters()
    monitors: List[CompiledBDDMonitor] = []

    current_name: Optional[str] = None
    current_steps: List[str] = []

    def _flush() -> None:
        if current_name is None or not current_steps:
            return
        joined = " ".join(current_steps).lower()
        overrides: Dict[str, float] = {}
        for line in current_steps:
            for key, val in _PARAM_RE.findall(line):
                overrides[key.lower()] = float(val)

        params = MTLParameters(
            delta_sync=overrides.get("delta_sync", base.delta_sync),
            delta_sla=overrides.get("delta_sla", base.delta_sla),
            delta_look=overrides.get("delta_look", base.delta_look),
            delta_cool=overrides.get("delta_cool", base.delta_cool),
            delta_mute=overrides.get("delta_mute", base.delta_mute),
        )

        if "stale" in joined or "mutates" in joined or "superseded" in joined:
            formula_type = "phi_fresh"
        elif "cooldown" in joined or "dismiss" in joined or "delta_sla" in joined or "need" in joined:
            formula_type = "phi_proact"
        else:
            raise ValueError(
                f"Scenario {current_name!r} does not match supported ProActTrace BDD templates."
            )

        monitors.append(
            CompiledBDDMonitor(
                scenario_name=current_name,
                formula_type=formula_type,
                params=params,
                raw_steps=list(current_steps),
            )
        )

    for line in feature_text.splitlines():
        m_sc = _SCENARIO_RE.match(line)
        if m_sc:
            _flush()
            current_name = m_sc.group(1).strip()
            current_steps = []
            continue
        m_st = _STEP_RE.match(line)
        if m_st and current_name is not None:
            current_steps.append(f"{m_st.group(1)} {m_st.group(2).strip()}")

    _flush()
    return monitors


def compile_bdd_file(
    path: str | Path,
    default_params: Optional[MTLParameters] = None,
) -> List[CompiledBDDMonitor]:
    """Load and compile a .feature file into executable MTL_f monitors."""
    text = Path(path).read_text(encoding="utf-8")
    return compile_bdd_text(text, default_params=default_params)
