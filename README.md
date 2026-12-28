# P&C Insurance Frequency-Severity GLM Ratemaking Engine

[![CI](https://github.com/TurkeyKai/insurance-glm-ratemaking-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/insurance-glm-ratemaking-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-15803d.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

> **Non-Life Actuarial Pricing: Pure-Python IRLS Poisson & Gamma GLMs (English + 中文详解)**  
> Inspired by trending actuarial pricing frameworks (`actuaflow`, `burning-cost`) — implements **Iteratively Reweighted Least Squares (IRLS)** from scratch in pure Python for **Poisson Claim Frequency** (with $\log(\text{exposure})$ offset) and **Gamma Claim Severity**, combines them into **Multiplicative Pure Premium Rating Relativities**, and validates model lift via **Actuarial Gini Index, Lorenz Curve & Decile A/E Tables**.  
> 参考 GitHub 热门财险精算定价框架：零第三方依赖纯 Python 手写 **IRLS（迭代重加权最小二乘）** 求解泊松赔案频率 GLM（含暴露度偏置）与伽马案均赔款严重度 GLM，输出乘法费率因子（Relativities）、精算基尼系数（Gini）、洛伦兹提升曲线与十分位 A/E 检验表。

---

## Beginner Intuition | 新手直觉速懂

How do P&C actuaries (auto/home insurers) price a policy?
$$\text{Pure Premium} = \underbrace{\mathbb{E}[\text{Frequency}]}_{\text{Poisson GLM with }\log(\text{Exposure})} \times \underbrace{\mathbb{E}[\text{Severity} \mid \text{Claim}>0]}_{\text{Gamma GLM}}$$
Because both models use a **log link** ($\ln \mu = X\beta$), exponentiating each coefficient gives a crystal-clear **multiplicative rating factor** (`exp(β)`): e.g., `young_driver = 1.65x` means +65% higher expected claim frequency, all else equal!

---

## Quick Start | 快速开始

```bash
PYTHONPATH=src python3 -m glm_pricing --policies 1200 --report docs/sample_ratemaking_report.html
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
