"""Warm editorial HTML & inline SVG report for P&C Insurance GLM Ratemaking Engine."""

from __future__ import annotations

from pathlib import Path

from .engine import FEATURE_NAMES, RatemakingReport


def render_ratemaking_report_html(rep: RatemakingReport, output_path: str | Path | None = None) -> str:
    """Render standalone warm editorial HTML with Lorenz Lift SVG & Rating Relativities table."""
    # Downsample Lorenz curve to ~60 points for crisp SVG
    step = max(1, len(rep.lorenz_x) // 60)
    lx = rep.lorenz_x[::step] + [1.0]
    ly = rep.lorenz_y[::step] + [1.0]

    w, h = 420, 260
    pl, pr, pt, pb = 48, 20, 28, 32
    pw, ph = w - pl - pr, h - pt - pb
    pts = " ".join(f"{pl + x * pw:.1f},{pt + (1.0 - y) * ph:.1f}" for x, y in zip(lx, ly))
    svg_lorenz = (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:520px;height:auto;display:block;'
        f'background:#fffdf9;border:1px solid #f0dfd0;border-radius:12px;">'
        f'<text x="{pl}" y="18" font-size="12" font-weight="700" fill="#7c2d12">'
        f'Actuarial Lorenz Lift Curve (Gini = {rep.gini_index:.3f})</text>'
        f'<line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt}" stroke="#a88b76" stroke-dasharray="4 4"/>'
        f'<polyline fill="none" stroke="#c2410c" stroke-width="2.4" points="{pts}"/>'
        f'<text x="{pl}" y="{h - 8}" font-size="10" fill="#8b6b58">0% Exposure</text>'
        f'<text x="{pl + pw}" y="{h - 8}" text-anchor="end" font-size="10" fill="#8b6b58">100% Exposure</text>'
        "</svg>"
    )

    rel_rows = "\n".join(
        f"<tr><td><b>{name}</b></td><td>{rep.freq_glm.relativities[name]:.3f}x</td>"
        f"<td>{rep.sev_glm.relativities[name]:.3f}x</td>"
        f"<td><b>{rep.pure_premium_relativities[name]:.3f}x</b></td></tr>"
        for name in FEATURE_NAMES if name != "intercept"
    )
    lift_rows = "\n".join(
        f"<tr><td>Decile {r.decile}</td><td>{r.exposure:.1f}</td><td>${r.predicted_pure_prem:,.2f}</td>"
        f"<td>${r.actual_pure_prem:,.2f}</td><td>{r.ae_ratio:.2f}x</td></tr>"
        for r in rep.lift_table
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P&amp;C Insurance Frequency-Severity GLM Ratemaking Report</title>
<style>
body{{margin:0;padding:28px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
background:linear-gradient(155deg,#fdfaf5 0%,#fff4e6 55%,#fae8d0 100%);color:#3d2b1f}}
.wrap{{max-width:960px;margin:0 auto}}.card{{background:#fffcf8;border:1px solid #efd8c2;border-radius:16px;
padding:20px 22px;margin-bottom:18px;box-shadow:0 8px 24px rgba(124,45,18,.06)}}
h1{{margin:0 0 6px;color:#7c2d12;font-size:26px}}.sub{{color:#785a46;font-size:14px;margin:0 0 14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px}}
.kpi{{background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:12px 14px}}
.kpi .lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#9a3412}}
.kpi .val{{font-size:21px;font-weight:700;color:#431407;margin-top:4px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #f2e1d0}}
th{{color:#9a3412;font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
</style></head><body><div class="wrap">
<div class="card">
  <h1>P&amp;C Insurance Frequency-Severity GLM Ratemaking Engine</h1>
  <p class="sub">Pure-Python IRLS Poisson Frequency + Gamma Severity GLMs, Multiplicative Relativities &amp; Gini Lift · <b>insurance-glm-ratemaking-engine</b></p>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Policies / Exposure</div><div class="val">{rep.n_policies:,} / {rep.total_exposure:,.1f}y</div></div>
    <div class="kpi"><div class="lbl">Claims / Total Loss</div><div class="val">{rep.total_claims} / ${rep.total_loss:,.0f}</div></div>
    <div class="kpi"><div class="lbl">Base Pure Premium</div><div class="val">${rep.pure_premium_relativities['intercept']:,.2f}</div></div>
    <div class="kpi"><div class="lbl">Actuarial Gini Index</div><div class="val">{rep.gini_index:.3f}</div></div>
  </div>
</div>
<div class="card">
  <h2 style="margin:0 0 10px;font-size:16px;color:#7c2d12">Multiplicative Rating Factor Relativities (exp(β))</h2>
  <table><thead><tr><th>Rating Factor</th><th>Frequency Relativity</th><th>Severity Relativity</th><th>Pure Premium Relativity</th></tr></thead>
  <tbody>{rel_rows}</tbody></table>
</div>
<div class="card">{svg_lorenz}</div>
<div class="card">
  <h2 style="margin:0 0 10px;font-size:16px;color:#7c2d12">Decile Lift Table (Actual vs Expected Pure Premium)</h2>
  <table><thead><tr><th>Decile</th><th>Exposure</th><th>Predicted Pure Prem</th><th>Actual Pure Prem</th><th>A/E Ratio</th></tr></thead>
  <tbody>{lift_rows}</tbody></table>
</div></div></body></html>"""

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
    return html
