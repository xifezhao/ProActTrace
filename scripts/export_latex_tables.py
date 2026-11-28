"""Export PGFPlots .dat tables and LaTeX table snippets from JSON results."""

from __future__ import annotations

import json
from pathlib import Path


def export_all_latex_artifacts(results_dir: Path) -> None:
    """Generate ready-to-include PGFPlots .dat files in `results_dir/latex/`."""
    latex_dir = results_dir / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    # Figure 2 data tables
    audit_path = results_dir / "privacy_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        lines_a = ["eps hungarian map"]
        for row in audit["panel_a_linkage"]:
            lines_a.append(f"{row['eps']:.2f} {row['hungarian']:.4f} {row['map']:.4f}")
        (latex_dir / "fig2a_linkage.dat").write_text("\n".join(lines_a) + "\n", encoding="utf-8")

        lines_b = ["eps mean lo hi"]
        for row in audit["panel_b_predicate"]:
            lines_b.append(f"{row['eps']:.2f} {row['mean']:.4f} {row['lo']:.4f} {row['hi']:.4f}")
        (latex_dir / "fig2b_predicate.dat").write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    # Figure 3 data tables
    rq2_path = results_dir / "rq2_frontier.json"
    if rq2_path.exists():
        rq2 = json.loads(rq2_path.read_text(encoding="utf-8"))
        for model_name, pts in rq2["curves"].items():
            safe = model_name.lower().replace(".", "").replace("-", "_")
            lines = ["dist cov dist_ci cov_ci"]
            for p in pts:
                lines.append(f"{p['dist']:.2f} {p['cov']:.2f} {p['dist_ci']:.2f} {p['cov_ci']:.2f}")
            (latex_dir / f"fig3_{safe}.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 4 data table
    rq3_path = results_dir / "rq3_leakage.json"
    if rq3_path.exists():
        rq3 = json.loads(rq3_path.read_text(encoding="utf-8"))
        lines = ["idx succ succ_ci fresh fresh_ci proact proact_ci"]
        for r in rq3["regimes"]:
            lines.append(
                f"{r['idx']} {r['succ']:.2f} {r['succ_ci']:.2f} "
                f"{r['fresh']:.2f} {r['fresh_ci']:.2f} {r['proact']:.2f} {r['proact_ci']:.2f}"
            )
        (latex_dir / "fig4_leakage.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    export_all_latex_artifacts(Path("results"))
