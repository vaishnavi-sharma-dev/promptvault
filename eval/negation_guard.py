"""Measure what the negation guard gains and costs on QQP and adversarial pairs.

Reuses the QQP subsample and cached similarities from ``eval.qqp_sweep``. Makes
no LLM calls.

Run from the repo root:
    python -m eval.negation_guard
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from app.guards import negation_mismatch
from eval.false_positives import (
    ADVERSARIAL_CASES,
    REPORT_THRESHOLDS,
    adversarial_sims,
    harvest_qqp,
)

_CSV_PATH = Path(__file__).resolve().parent.parent / "results" / "negation_guard.csv"


def main() -> None:
    qqp = harvest_qqp()
    duplicate = qqp["labels"] == 1
    blocked = np.array([negation_mismatch(a, b) for a, b in zip(qqp["q1"], qqp["q2"])])
    adv_sims = adversarial_sims()
    adv_blocked = np.array([negation_mismatch(c["a"], c["b"]) for c in ADVERSARIAL_CASES])

    rows = []
    for threshold in REPORT_THRESHOLDS:
        hit = qqp["sims"] >= threshold
        adv_hit = adv_sims >= threshold
        rows.append(
            {
                "threshold": threshold,
                "wrong_hits": int(np.sum(hit & ~duplicate)),
                "wrong_hits_guarded": int(np.sum(hit & ~duplicate & ~blocked)),
                "correct_hits": int(np.sum(hit & duplicate)),
                "correct_hits_guarded": int(np.sum(hit & duplicate & ~blocked)),
                "adversarial_hits": int(np.sum(adv_hit)),
                "adversarial_hits_guarded": int(np.sum(adv_hit & ~adv_blocked)),
            }
        )

    with _CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"Wrote {_CSV_PATH}")


if __name__ == "__main__":
    main()
