"""Reproduce the baseline checks: python -m examples.verify_baselines.

Runs 1,000 hands per setting by default, with invariants enabled after every
decision. Use --games 10 for a quick check, --output PATH to save the report.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from tienlen import evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("baseline_results.json"))
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be positive")
    reports = []
    start = time.perf_counter()
    for n, cards, names in (
        (2, 13, ["heuristic", "random"]),
        (3, 13, ["heuristic", "random", "random"]),
        (3, 17, ["heuristic", "random", "random"]),
        (4, 13, ["heuristic", "random", "random", "random"]),
        (4, 13, ["random", "random", "random", "random"]),
    ):
        report = evaluate(names, num_games=args.games, seed=args.seed,
                          cards_per_player=cards, check_invariants=True)
        reports.append(asdict(report))
        print(n, cards, names[0], [(s.label, round(s.avoid_last_rate, 3))
                                  for s in report.agents], flush=True)
    output = {"elapsed_seconds": round(time.perf_counter() - start, 3), "reports": reports}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("Seconds:", output["elapsed_seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
