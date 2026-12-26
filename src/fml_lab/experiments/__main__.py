"""Run all five reproductions and write the evidence ledger with its report."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .report import render
from .runner import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--replications", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    result = run(args.seed, args.replications)
    report = render(result)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temp:
        staging = Path(temp)
        (staging / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
        (staging / "report.md").write_text(report, encoding="utf8")
        for name in ("results.json", "report.md"):
            (staging / name).replace(args.output / name)
    print(f"Wrote {args.output / 'report.md'} and {args.output / 'results.json'}")


if __name__ == "__main__":
    main()
