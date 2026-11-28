"""Remote driver executed inside Google Colab VM via `colab exec -s proacttrace -f ...`."""

import json
import os
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/ProActTrace")
BUNDLE = Path("/content/proacttrace_bundle.tar.gz")
OUT_TAR = Path("/content/proacttrace_results.tar.gz")

print(f"[Colab VM] Host={platform.node()} Python={sys.version.split()[0]} CPUs={os.cpu_count()}")
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open(BUNDLE, "r:gz") as tf:
    tf.extractall(WORK)
print(f"[Colab VM] Extracted bundle to {WORK}")

env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK / 'src'}:{WORK}"

print("[Colab VM] Running unit & formal property test suite...")
subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    cwd=WORK,
    env=env,
    check=True,
)

print("[Colab VM] Running full reproduction pipeline (mode=full)...")
subprocess.run(
    [sys.executable, "scripts/reproduce_all.py", "--mode", "full"],
    cwd=WORK,
    env=env,
    check=True,
)

results_dir = WORK / "results"
with tarfile.open(OUT_TAR, "w:gz") as tf:
    tf.add(results_dir, arcname="results")
print(f"[Colab VM] Packed results archive to {OUT_TAR} ({OUT_TAR.stat().st_size} bytes)")

# Print concise summary of key reproduced metrics
bench = json.loads((results_dir / "main_benchmark.json").read_text(encoding="utf-8"))
print("[Colab VM] Protocol II Main Benchmark Summary:")
for model, m in bench["protocol_ii_disjoint"].items():
    print(
        f"  {model:16s} | PR(fresh)={m['pr_fresh']:5.1f}% | PR(proact)={m['pr_proact']:5.1f}% "
        f"| Stale={m['stale_cit']:5.1f}% | EffCov={m['eff_cov']:5.1f}% | TaskSucc={m['task_succ']:5.1f}%"
    )
