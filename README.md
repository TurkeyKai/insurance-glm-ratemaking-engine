# P&C Insurance Frequency-Severity GLM Ratemaking Engine

[![CI](https://github.com/TurkeyKai/insurance-glm-ratemaking-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/insurance-glm-ratemaking-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-15803d.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

> **Non-Life Actuarial Pricing: Pure-Python IRLS Poisson & Gamma GLMs (English + 中文详解)**  
> Inspired by trending actuarial pricing frameworks (`actuaflow`, `burning-cost`) — implements **Iteratively Reweighted Least Squares (IRLS)** from scratch in pure Python for **Poisson Claim Frequency** (with $\log(\text{exposure})$ offset) and **Gamma Claim Severity**, combines them into **Multiplicative Pure Premium Rating Relativities**, and validates model lift via **Actuarial Gini Index, Lorenz Curve & Decile A/E Tables**.  
> 参考 GitHub 热门财险精算定价框架：零第三方依赖纯 Python 手写 **IRLS（迭代重加权最小二乘）** 求解泊松赔案频率 GLM（含暴露度偏置）与伽马案均赔款严重度 GLM，输出乘法费率因子（Relativities）、精算基尼系数（Gini）、洛伦兹提升曲线与十分位 A/E 检验表。

---

## 1. Beginner Intuition | 新手直觉速懂

How do P&C actuaries (auto/home insurers) calculate the fair **Pure Premium** for a driver?  
财险精算师（车险/家财险）给一张保单定价，核心拆成**两个独立问题**：
1. **Frequency (出险频率)**: *How many claims per car-year is this driver expected to have?* → Modeled by a **Poisson GLM** with a `log(exposure)` offset (a half-year policy has half the exposure of a full-year policy!).
2. **Severity (案均赔款)**: *Given a claim occurs, how expensive is it?* → Modeled by a **Gamma GLM** (strictly positive, right-skewed loss distribution).
3. **Pure Premium (纯保费)**:
   $$\text{Pure Premium} = \mathbb{E}[\text{Frequency}] \times \mathbb{E}[\text{Severity} \mid \text{Claim}>0]$$
   Because both GLMs use a **log link** ($\ln \mu = X\beta$), exponentiating every coefficient gives an intuitive **multiplicative rating factor** (`exp(β)`): e.g., `young_driver = 1.58x` means +58% higher pure premium relative to the base profile!

---

## 2. Step-by-Step Modeling & Execution Walkthrough | 分步建模与运行讲解

1. **Step 1 — Generate or Load Policy Portfolio (准备保单数据)**:  
   Each `AutoPolicy` records earned exposure ($e_i \in (0, 1]$), rating factors (`young_driver`, `urban_territory`, `sport_vehicle`, `prior_claims`), observed claim count $N_i$, and incurred loss $L_i$.
2. **Step 2 — Fit Poisson Frequency GLM via IRLS (用 IRLS 迭代求解泊松频率模型)**:  
   At each iteration, IRLS computes working weights $W_i = \mu_i$ and working response $z_i = (\eta_i - \ln e_i) + (N_i - \mu_i)/\mu_i$, solving $(X^\top W X)\beta = X^\top W z$ until $\|\Delta\beta\|_\infty < 10^{-7}$.
3. **Step 3 — Fit Conditional Gamma Severity GLM (拟合条件伽马严重度模型)**:  
   Filter to policies with $N_i > 0$, set target $y_i = L_i / N_i$ with claim-count weights $w_i = N_i$, and run IRLS with constant log-link Gamma working weights.
4. **Step 4 — Multiply Relativities & Audit Lift (计算乘法费率因子并做十分位检验)**:  
   Rank all policies by predicted pure premium from lowest to highest, plot the **Lorenz Curve**, compute the **Actuarial Gini Index ($1 - 2 \cdot \text{AUC}$)**, and check **Actual / Expected (A/E)** across all 10 deciles.

---

## 3. Quick Start & Python API | 快速开始与代码调用

```bash
# Run 1,200-policy ratemaking pipeline & export warm SVG HTML report
PYTHONPATH=src python3 -m glm_pricing --policies 1200 --report docs/sample_ratemaking_report.html

# Generate FCAS Rate Filing & Relativity Memo via local LM Studio (offline fallback if server is stopped)
PYTHONPATH=src python3 -m glm_pricing --policies 1200 --lm-studio --lm-studio-url http://localhost:1234/v1 --model local-model

# Verify all 10 unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

```python
from glm_pricing import generate_rate_filing_memo, generate_synthetic_auto_book, run_ratemaking_pipeline

book = generate_synthetic_auto_book(n_policies=1500, seed=42)
report = run_ratemaking_pipeline(book)
print("Gini Index:", report.gini_index)
print("Pure Premium Relativities:", report.pure_premium_relativities)
memo = generate_rate_filing_memo(report, base_url="http://localhost:1234/v1")
print(memo.summary_markdown)
```

---

## 4. Local LM Studio AI Copilot (100% Privacy-First) | 本地 LM Studio 费率报备副驾驶

- Pass `--lm-studio` (optional `--lm-studio-url`, `--model`) to send anonymized GLM relativities, Gini index, and decile A/E ratios to your local **LM Studio** server (`http://localhost:1234/v1`) via Python's stdlib `urllib.request` — zero external SDKs, zero policyholder PII leaving your laptop.
- If LM Studio is not running, the engine gracefully falls back to a deterministic actuarial rate-filing memorandum so CI and batch pricing pipelines never break.

---

## 5. Project Structure & Common Pitfalls | 目录结构与新手避坑
- `src/glm_pricing/engine.py`: Pure-Python Gaussian elimination linear solver, IRLS Poisson/Gamma GLM engine, Lorenz/Gini calculator & decile lift table.
- `src/glm_pricing/lm_studio.py`: Zero-dependency LM Studio FCAS Rate Filing & Relativity Memo Copilot with deterministic offline fallback.
- `src/glm_pricing/report.py`: Warm editorial HTML & inline SVG Lorenz chart (`docs/sample_ratemaking_report.html`).
- **Pitfall 1 (Forgetting `log(exposure)` offset)**: Never divide claim counts by exposure and fit Poisson to the rate — Poisson requires integer counts with `offset = log(exposure)` so variance scales properly!
- **Pitfall 2 (Unweighted Severity GLM)**: If one policy had 2 claims totaling `$6,000`, its average severity `$3,000` must carry weight `w = 2`, not `1`.
