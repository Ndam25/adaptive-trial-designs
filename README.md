<div align="center">

# 🔬 Adaptive Clinical Trial Designs
## Innovative Designs for GI Drug Development

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)

**Author: Dr. Adama Ndir, MD · Clinical Trial Biostatistics**

</div>

---

## Overview

This repository implements **adaptive and group sequential clinical trial designs** — methods increasingly required by FDA and EMA guidance documents for efficient, ethical drug development.

Adaptive designs are particularly relevant for **GI/IBD drug development** where:
- Patient populations are heterogeneous (biologic naive vs. experienced)
- Dose selection is complex (multiple biologics, small molecules)
- Long-term endpoints (52-week remission) create high costs per patient

---

## Methods Implemented

### 1. Group Sequential Design (`src/group_sequential.py`)

Allows early stopping for efficacy or futility with pre-specified boundaries:

| Spending Function | Characteristic | GI Trial Use |
|---|---|---|
| **O'Brien-Fleming** | Very conservative early; most alpha at final | Standard Phase 3 (FDA preferred) |
| **Pocock** | Equal boundaries across looks | Phase 2 exploratory |
| **Haybittle-Peto** | Fixed z=3 interim; adjusted final | DSMB monitoring |

**Key result (UC Phase 3 example, 2 interims + final):**

| Look | Information | O'Brien-Fleming z | α spent (cumulative) |
|---|---|---|---|
| Interim 1 | 50% | **2.77** | 0.006 |
| Interim 2 | 75% | **2.36** | 0.024 |
| Final | 100% | **2.22** | 0.050 |

**Monte Carlo simulation** (5,000 runs, p_A = 44%, p_B = 22%):
- Empirical power: **≥ 99%**
- Expected sample size: **~270** (vs. 500 fixed — **46% N savings**)
- Early stopping probability at 1st interim: **84%**

### 2. Futility Monitoring (Conditional Power)

Interim decision rule based on conditional power (CP):

| Z at 50% info | Conditional Power | Recommendation |
|---|---|---|
| 2.1 | 22.8% | Continue (promising) |
| 0.8 | 2.0% | **Stop for futility** |
| -0.5 | <1% | **Stop for futility** |

---

## Clinical Trial Context

These designs directly address key challenges in **IBD Phase 3 development**:

- **Early stopping for efficacy**: If biologic shows overwhelming remission rates at 50% recruitment → stop early, treat more patients
- **Futility stopping**: If interim data shows treatment effect clearly insufficient → avoid futilely enrolling 250 more patients
- **Adaptive randomization**: Shift allocation toward better-performing arm (see `src/bayesian_adaptive.py`)
- **Sample size re-estimation**: Blind or unblinded SSR if nuisance parameters differ from assumptions

---

## Quick Start

```bash
git clone https://github.com/Ndam25/adaptive-trial-designs.git
cd adaptive-trial-designs
pip install -r requirements.txt

# Group sequential design + simulation
python src/group_sequential.py

# Interactive notebook
jupyter notebook notebooks/01_group_sequential_design.ipynb
```

---

## Regulatory References

- FDA Guidance: *Adaptive Designs for Clinical Trials of Drugs and Biologics* (2019)
- EMA Reflection Paper on *Methodological Issues in Confirmatory Clinical Trials Planned with an Adaptive Design* (2007)
- ICH E9(R1): *Statistical Principles for Clinical Trials — Addendum on Estimands* (2019)
- Jennison & Turnbull (2000): *Group Sequential Methods with Applications to Clinical Trials*

---

📧 adamandir001@gmail.com | [github.com/Ndam25](https://github.com/Ndam25)
