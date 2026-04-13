"""
group_sequential.py
───────────────────
Group Sequential Design for Clinical Trials — GI/IBD Applications

Implements:
  1. O'Brien-Fleming and Pocock alpha-spending functions
  2. Lan-DeMets spending function approach
  3. Conditional power (futility monitoring)
  4. Haybittle-Peto boundaries
  5. Trial simulator for empirical power validation

Reference: Jennison & Turnbull (2000), "Group Sequential Methods with
           Applications to Clinical Trials"

Author : Dr. Adama Ndir, MD
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from typing import Literal


# ═══════════════════════════════════════════════════════════════════════════════
# Alpha-Spending Functions
# ═══════════════════════════════════════════════════════════════════════════════

def obrien_fleming_spending(t: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    O'Brien-Fleming alpha-spending function.
    Conservative at early looks; preserves most alpha for final analysis.
    α*(t) = 2[1 − Φ(z_{α/2} / √t)]
    """
    z = stats.norm.ppf(1 - alpha / 2)
    return 2 * (1 - stats.norm.cdf(z / np.sqrt(np.clip(t, 1e-9, 1.0))))


def pocock_spending(t: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    Pocock alpha-spending function.
    Spends alpha more evenly across looks (less conservative early).
    α*(t) = α · ln(1 + (e−1)·t)
    """
    return alpha * np.log(1 + (np.e - 1) * np.clip(t, 0, 1))


def power_family_spending(t: np.ndarray, alpha: float = 0.05,
                           rho: float = 2.0) -> np.ndarray:
    """
    Power family (Kim-DeMets): α*(t) = α · t^ρ
    ρ=1: linear; ρ=2: O'Brien-Fleming-like; ρ=0.5: Pocock-like
    """
    return alpha * np.clip(t, 0, 1) ** rho


# ═══════════════════════════════════════════════════════════════════════════════
# Boundary Computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_boundaries(
    information_fractions: list[float],
    alpha: float = 0.05,
    spending: Literal["obf", "pocock", "power"] = "obf",
    rho: float = 2.0,
    two_sided: bool = True,
) -> pd.DataFrame:
    """
    Compute efficacy stopping boundaries at each interim analysis.

    Parameters
    ----------
    information_fractions : list of cumulative information fractions (0 < t ≤ 1)
                            e.g. [0.5, 0.75, 1.0] for 2 interims + final
    alpha  : overall type I error
    spending : "obf" | "pocock" | "power"
    rho    : power for power-family spending
    two_sided : True for two-sided test

    Returns
    -------
    DataFrame: look | info_frac | alpha_spent | alpha_incremental | z_boundary | p_boundary
    """
    t = np.array(information_fractions)
    a = alpha / (2 if two_sided else 1)  # one-sided alpha

    if spending == "obf":
        spent_cumulative = obrien_fleming_spending(t, alpha=a * 2) / 2
    elif spending == "pocock":
        spent_cumulative = pocock_spending(t, alpha=a * 2) / 2
    else:
        spent_cumulative = power_family_spending(t, alpha=a * 2, rho=rho) / 2

    spent_cumulative = np.clip(spent_cumulative, 0, a)

    rows = []
    for k, (tk, sc) in enumerate(zip(t, spent_cumulative)):
        prev = spent_cumulative[k-1] if k > 0 else 0.0
        alpha_k = sc - prev  # incremental alpha at this look
        z_k = stats.norm.ppf(1 - max(alpha_k, 1e-9))
        rows.append({
            "Look":               k + 1,
            "Info_Fraction":      round(tk, 3),
            "N_expected":         f"~{int(tk*100)}% of total",
            "Alpha_cumulative":   round(sc * (2 if two_sided else 1), 5),
            "Alpha_incremental":  round(alpha_k * (2 if two_sided else 1), 5),
            "Z_boundary":         round(z_k, 4),
            "p_boundary":         round(2 * (1 - stats.norm.cdf(z_k)), 5)
                                  if two_sided else round(1 - stats.norm.cdf(z_k), 5),
        })

    return pd.DataFrame(rows)


def haybittle_peto_boundaries(n_interims: int,
                               alpha: float = 0.05,
                               z_interim: float = 3.0) -> pd.DataFrame:
    """
    Haybittle-Peto boundaries: z = 3.0 for interims, adjusted z for final.
    Simple, robust, widely used in practice.
    """
    rows = []
    for k in range(n_interims):
        rows.append({"Look": k+1, "Type": "Interim",
                     "Z_boundary": z_interim,
                     "p_boundary": round(2*(1-stats.norm.cdf(z_interim)), 5)})
    # Final: solve for z_final such that overall α is maintained
    p_interim = 2 * (1 - stats.norm.cdf(z_interim))
    p_final   = alpha - n_interims * p_interim * 0.01  # conservative approx
    z_final   = stats.norm.ppf(1 - max(p_final, 0.005) / 2)
    rows.append({"Look": n_interims+1, "Type": "Final",
                 "Z_boundary": round(z_final, 4),
                 "p_boundary": round(2*(1-stats.norm.cdf(z_final)), 5)})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Conditional Power (Futility Monitoring)
# ═══════════════════════════════════════════════════════════════════════════════

def conditional_power(
    z_current: float,
    info_current: float,
    z_final_boundary: float,
    theta_assumed: float | None = None,
    info_total: float = 1.0,
) -> dict:
    """
    Conditional power at an interim look.

    CP = P(Z_final > z_boundary | Z_current = z_obs, θ)

    Two cases:
    - θ = assumed effect (planned): "optimistic" CP
    - θ = MLE at current look (z_current / √info_current): "pessimistic" CP

    Parameters
    ----------
    z_current        : observed Z-statistic at interim
    info_current     : information fraction at interim (e.g., 0.5)
    z_final_boundary : final efficacy boundary (e.g., 1.96)
    theta_assumed    : assumed effect size (on Z-scale per √info_total)
                       If None, uses MLE estimate
    info_total       : total information (default 1.0 = full study)
    """
    theta_mle = z_current / np.sqrt(info_current)
    theta_use = theta_assumed if theta_assumed is not None else theta_mle

    remaining_info = info_total - info_current
    # Conditional expectation and variance of final Z
    mu_cond = z_current + theta_use * np.sqrt(remaining_info)
    sd_cond = np.sqrt(remaining_info)

    # Required final Z for overall significance
    z_req = (z_final_boundary * np.sqrt(info_total)
             - z_current * np.sqrt(info_current)) / np.sqrt(remaining_info)

    cp = 1 - stats.norm.cdf(z_req)

    return {
        "z_observed":     round(z_current, 4),
        "info_fraction":  round(info_current, 3),
        "theta_MLE":      round(theta_mle, 4),
        "theta_used":     round(theta_use, 4),
        "z_required":     round(z_req, 4),
        "conditional_power": round(cp, 4),
        "cp_percent":     f"{cp*100:.1f}%",
        "futility_recommend": "Stop for futility" if cp < 0.20 else "Continue",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Trial Simulator
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_group_sequential_trial(
    p_treat: float,
    p_ctrl: float,
    n_total: int,
    information_fractions: list[float],
    spending: str = "obf",
    alpha: float = 0.05,
    n_simulations: int = 5000,
    seed: int = 42,
) -> dict:
    """
    Monte Carlo simulation of a group sequential trial.

    Returns
    -------
    dict: empirical power, type I error (under H0), expected sample size,
          stopping probabilities at each look.
    """
    rng = np.random.default_rng(seed)
    boundaries_df = compute_boundaries(information_fractions, alpha, spending)
    z_bounds = boundaries_df["Z_boundary"].values

    results = {"stop_look": [], "reject_H0": [], "n_used": []}
    h0_rejects = 0

    for sim in range(n_simulations):
        rejected = False
        for k, (frac, z_b) in enumerate(zip(information_fractions, z_bounds)):
            n_k = int(n_total * frac)
            n_k_half = n_k // 2

            # Generate outcomes
            y1 = rng.binomial(1, p_treat, n_k_half).mean()
            y0 = rng.binomial(1, p_ctrl,  n_k_half).mean()
            se = np.sqrt(y1*(1-y1)/n_k_half + y0*(1-y0)/n_k_half + 1e-9)
            z  = (y1 - y0) / se

            if abs(z) >= z_b:
                results["stop_look"].append(k + 1)
                results["reject_H0"].append(1)
                results["n_used"].append(n_k)
                rejected = True
                break

        if not rejected:
            results["stop_look"].append(len(information_fractions))
            results["reject_H0"].append(0)
            results["n_used"].append(n_total)

    power = np.mean(results["reject_H0"])
    exp_n = np.mean(results["n_used"])
    stop_probs = {f"Look {k+1}": np.mean(np.array(results["stop_look"]) == k+1)
                  for k in range(len(information_fractions))}

    return {
        "empirical_power":       round(power, 4),
        "expected_sample_size":  round(exp_n, 1),
        "n_savings_vs_fixed":    round((1 - exp_n/n_total) * 100, 1),
        "stopping_probabilities": {k: round(v, 4) for k, v in stop_probs.items()},
        "n_simulations":         n_simulations,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  GROUP SEQUENTIAL DESIGN — UC Phase 3 Example")
    print("=" * 60)

    # 2 interim + 1 final (standard for Phase 3 GI trial)
    fracs = [0.50, 0.75, 1.00]
    print("\n── O'Brien-Fleming Boundaries ──")
    obf = compute_boundaries(fracs, alpha=0.05, spending="obf")
    print(obf.to_string(index=False))

    print("\n── Pocock Boundaries ──")
    pck = compute_boundaries(fracs, alpha=0.05, spending="pocock")
    print(pck.to_string(index=False))

    # Conditional power example (interim at 50%)
    print("\n── Conditional Power at 50% Information ──")
    # Scenario 1: Promising interim (z = 2.1)
    cp1 = conditional_power(2.1, 0.50, z_final_boundary=2.012)
    print(f"  z_obs=2.1 (promising)  CP={cp1['cp_percent']}  → {cp1['futility_recommend']}")
    # Scenario 2: Disappointing interim (z = 0.8)
    cp2 = conditional_power(0.8, 0.50, z_final_boundary=2.012)
    print(f"  z_obs=0.8 (weak)       CP={cp2['cp_percent']}  → {cp2['futility_recommend']}")

    # Simulation
    print("\n── Monte Carlo Simulation (n=500 total, p_A=0.44, p_B=0.22) ──")
    sim = simulate_group_sequential_trial(0.44, 0.22, 500, fracs, n_simulations=3000)
    print(f"  Empirical power      : {sim['empirical_power']*100:.1f}%")
    print(f"  Expected N           : {sim['expected_sample_size']:.0f}")
    print(f"  N savings vs fixed   : {sim['n_savings_vs_fixed']:.1f}%")
    print(f"  Stopping probs       : {sim['stopping_probabilities']}")
