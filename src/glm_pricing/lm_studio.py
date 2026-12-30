"""Zero-dependency local LM Studio Rate Filing & Relativity Memo Copilot."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .engine import RatemakingReport


@dataclass(frozen=True)
class RateFilingMemo:
    """Structured regulatory rate-filing memo produced via local LM Studio or offline fallback."""

    source: str
    model: str
    summary_markdown: str


def build_rate_filing_prompt(report: RatemakingReport) -> str:
    """Build a concise actuarial rate-filing prompt from a GLM ratemaking report."""
    rating_factors = [
        (k, v) for k, v in report.pure_premium_relativities.items() if k != "intercept"
    ]
    top_rel = sorted(
        rating_factors,
        key=lambda kv: abs(kv[1] - 1.0),
        reverse=True,
    )
    rel_lines = "\n".join(
        f"- {k}: freq={report.freq_glm.relativities[k]:.3f}x, "
        f"sev={report.sev_glm.relativities[k]:.3f}x, "
        f"pure_premium={v:.3f}x"
        for k, v in top_rel
    )
    base_rate = report.pure_premium_relativities.get("intercept", 0.0)
    tot_act = sum(row.actual_pure_prem for row in report.lift_table)
    tot_pred = sum(row.predicted_pure_prem for row in report.lift_table)
    overall_ae = tot_act / max(tot_pred, 1e-9)
    top_decile = report.lift_table[-1]
    bot_decile = report.lift_table[0]
    lift_spread = top_decile.predicted_pure_prem / max(bot_decile.predicted_pure_prem, 1e-9)
    return (
        "You are a Fellow of the Casualty Actuarial Society (FCAS) preparing a concise "
        "P&C auto insurance rate-filing memorandum.\n"
        f"Book size: {report.n_policies} policies, {report.total_claims} claims; Base Pure Premium: ${base_rate:,.2f}.\n"
        f"Actuarial Gini Index: {report.gini_index:.3f}; Overall A/E Ratio: {overall_ae:.3f}; "
        f"Decile 10 / Decile 1 Predicted Lift Spread: {lift_spread:.2f}x.\n"
        f"Multiplicative Rating Relativities:\n{rel_lines}\n\n"
        "Provide 4 concise bullet points covering: (1) primary pure-premium drivers, "
        "(2) frequency vs. severity decomposition, (3) decile lift & A/E calibration quality, "
        "and (4) regulatory rate-capping / fairness checks before filing."
    )


def _offline_rate_filing_memo(report: RatemakingReport, model: str, reason: str) -> RateFilingMemo:
    rating_factors = [
        (k, v) for k, v in report.pure_premium_relativities.items() if k != "intercept"
    ] or list(report.pure_premium_relativities.items())
    top_factor, top_mult = max(
        rating_factors,
        key=lambda kv: abs(kv[1] - 1.0),
    )
    tot_act = sum(row.actual_pure_prem for row in report.lift_table)
    tot_pred = sum(row.predicted_pure_prem for row in report.lift_table)
    overall_ae = tot_act / max(tot_pred, 1e-9)
    lift_spread = report.lift_table[-1].predicted_pure_prem / max(
        report.lift_table[0].predicted_pure_prem, 1e-9
    )
    calibration = "well-calibrated" if 0.95 <= overall_ae <= 1.05 else "requires base-rate off-balance adjustment"
    md = (
        "### P&C Rate Filing Memorandum (Deterministic Fallback)\n"
        f"- **Model Separation & Balance**: Across {report.n_policies:,} policies ({report.total_claims:,} claims), "
        f"the Poisson-Gamma GLM achieves a **Gini Index of {report.gini_index:.3f}** and a **{lift_spread:.2f}x** "
        f"top-to-bottom decile lift spread; portfolio A/E is **{overall_ae:.3f}** ({calibration}).\n"
        f"- **Largest Pure-Premium Driver**: `{top_factor}` carries the strongest pure-premium relativity at "
        f"**{top_mult:.3f}x** (frequency {report.freq_glm.relativities[top_factor]:.3f}x × "
        f"severity {report.sev_glm.relativities[top_factor]:.3f}x).\n"
        "- **Filing Action**: Apply tempering/capping to extreme single-renewal rate jumps (>15%) and re-normalize "
        "the base rate so projected portfolio revenue stays revenue-neutral under the approved loss ratio.\n"
        f"- *Note: Local LM Studio endpoint unavailable ({reason}); deterministic actuarial memo used.*"
    )
    return RateFilingMemo(source="offline_fallback", model=model, summary_markdown=md)


def generate_rate_filing_memo(
    report: RatemakingReport,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> RateFilingMemo:
    """Query local LM Studio OpenAI-compatible server for a rate-filing memo, with graceful fallback."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 420,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise FCAS P&C pricing actuary. Respond concisely with actionable filing notes.",
            },
            {"role": "user", "content": build_rate_filing_prompt(report)},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if not content:
            return _offline_rate_filing_memo(report, model, "empty completion")
        used_model = str(body.get("model") or model)
        return RateFilingMemo(source="lm_studio", model=used_model, summary_markdown=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        return _offline_rate_filing_memo(report, model, str(exc))
