"""Reduce the experiment ledger to a small, auditable offline chart dataset."""

import json
from pathlib import Path
from statistics import mean

from selection_experiment import run

ROOT = Path(__file__).resolve().parents[1]


def summary():
    ledger = json.loads((ROOT / "reports" / "results.json").read_text())
    groups = {}
    for path in ledger["runs"]:
        for item in path["selection"]:
            groups.setdefault(item["scenario"], []).append(item)
    result = {}
    for name, rows in groups.items():
        if len(rows) != ledger["replications"]:
            raise ValueError("Missing path in " + name)
        result[name] = {
            "n": len(rows),
            "psr": sum(r["psr"] >= 0.95 for r in rows),
            "dsr": sum(r["dsr"] >= 0.95 for r in rows),
            "pbo": round(mean(r["pbo"] for r in rows), 4),
            "forward": sum(r["forward_below_median"] for r in rows),
        }
    return {"pools": run(), "scenarios": result}


if __name__ == "__main__":
    (ROOT / "summary.json").write_text(json.dumps(summary(), indent=2) + "\n")
