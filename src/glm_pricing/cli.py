"""CLI entrypoint for P&C Insurance GLM Ratemaking Engine."""

from __future__ import annotations

import argparse
from typing import Sequence

from .engine import generate_synthetic_auto_book, run_ratemaking_pipeline
from .lm_studio import generate_rate_filing_memo
from .report import render_ratemaking_report_html


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glm-ratemaking",
        description="Zero-dependency P&C Insurance Frequency-Severity GLM Ratemaking Engine.",
    )
    parser.add_argument("--policies", type=int, default=1200, help="Number of synthetic auto policies")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--report", default=None, help="Output path for warm SVG HTML report")
    parser.add_argument("--lm-studio", action="store_true", help="Generate Rate Filing Memo via local LM Studio")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1", help="LM Studio OpenAI-compatible base URL")
    parser.add_argument("--model", default="local-model", help="LM Studio loaded model identifier")
    args = parser.parse_args(argv)

    book = generate_synthetic_auto_book(n_policies=args.policies, seed=args.seed)
    rep = run_ratemaking_pipeline(book)
    print(f"=== P&C GLM Ratemaking ({rep.n_policies} policies, {rep.total_claims} claims, Gini={rep.gini_index:.3f}) ===")
    for k in ["young_driver", "urban_territory", "sport_vehicle", "prior_claims"]:
        print(
            f"  {k:16s} | Freq={rep.freq_glm.relativities[k]:.3f}x | "
            f"Sev={rep.sev_glm.relativities[k]:.3f}x | PurePrem={rep.pure_premium_relativities[k]:.3f}x"
        )
    if args.lm_studio:
        memo = generate_rate_filing_memo(rep, base_url=args.lm_studio_url, model=args.model)
        print(f"\n--- Rate Filing Memo [{memo.source} / {memo.model}] ---")
        print(memo.summary_markdown)
    if args.report:
        render_ratemaking_report_html(rep, args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
