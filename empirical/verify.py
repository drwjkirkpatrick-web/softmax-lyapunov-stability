"""
verify.py
=========

Empirical verification of the Softmax Lyapunov Stability Theorem.

Core insight: The softmax map S_T(x) = exp(x/T) / Σ exp(x/T) is a
dynamical system on the probability simplex Δ^{d-1}. The uniform
distribution u = (1/d, ..., 1/d) is the unique globally asymptotically
stable fixed point.

Theorems:
    1. Global Stability: all trajectories converge to u.
    2. Lyapunov: V(x) = D_KL(u || x) is strictly decreasing.
    3. Exponential Rate: ||S_T(x) - u|| ≤ ρ · ||x - u|| near u, with ρ = 1/(T·d).

Usage:
    source ~/heartlib/.venv/bin/activate
    python empirical/verify.py
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# =============================================================================
# Section 1: Reproducibility
# =============================================================================

def manual_seed(seed: int = 1729) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Section 2: Softmax Dynamics
# =============================================================================

def softmax(x: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature T."""
    x = x / T
    x_max = x.max()
    exp_x = np.exp(x - x_max)
    return exp_x / exp_x.sum()


def uniform_dist(d: int) -> np.ndarray:
    """Uniform distribution on d classes."""
    return np.ones(d) / d


def random_simplex_point(d: int) -> np.ndarray:
    """Random point in the interior of the probability simplex."""
    x = np.random.exponential(1.0, size=d)
    return x / x.sum()


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """D_KL(p || q) = Σ p_i log(p_i/q_i)."""
    eps = 1e-12
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    return float(np.sum(p_safe * np.log(p_safe / q_safe)))


def entropy(p: np.ndarray) -> float:
    """Shannon entropy H(p) = -Σ p_i log p_i."""
    eps = 1e-12
    p_safe = np.clip(p, eps, 1.0)
    return float(-np.sum(p_safe * np.log(p_safe)))


def lyapunov_V(x: np.ndarray) -> float:
    """V(x) = D_KL(u || x) where u is uniform."""
    d = len(x)
    u = uniform_dist(d)
    return kl_divergence(u, x)


# =============================================================================
# Section 3: Iteration + Convergence
# =============================================================================

def iterate_softmax(x0: np.ndarray, T: float = 1.0, n_steps: int = 100) -> List[np.ndarray]:
    """Run softmax dynamics for n_steps, returning trajectory."""
    trajectory = [x0.copy()]
    x = x0.copy()
    for _ in range(n_steps):
        x = softmax(x, T)
        trajectory.append(x.copy())
    return trajectory


def convergence_distance(trajectory: List[np.ndarray]) -> float:
    """Final L2 distance to uniform."""
    d = len(trajectory[0])
    u = uniform_dist(d)
    return float(np.linalg.norm(trajectory[-1] - u))


def kl_decrease_check(trajectory: List[np.ndarray]) -> bool:
    """Check that V(x) = D_KL(u||x) strictly decreases along trajectory."""
    V_values = [lyapunov_V(x) for x in trajectory]
    # Check monotonic decrease (allow tiny numerical noise)
    for i in range(len(V_values) - 1):
        if V_values[i + 1] > V_values[i] + 1e-8:
            return False
    return True


# =============================================================================
# Section 4: Theorem Checks
# =============================================================================

@dataclass
class TheoremResult:
    name: str
    passed: bool
    metric: float
    detail: str


def check_theorem_1() -> TheoremResult:
    """
    Theorem 1: Global Stability.
    
    From 10 random initial points, all trajectories converge to uniform.
    """
    test_dims = [2, 3, 5, 10]
    all_converged = True
    max_final_distance = 0.0
    
    for d in test_dims:
        for trial in range(10):
            x0 = random_simplex_point(d)
            traj = iterate_softmax(x0, T=1.0, n_steps=50)
            final_dist = convergence_distance(traj)
            max_final_distance = max(max_final_distance, final_dist)
            
            if final_dist > 1e-3:
                all_converged = False
    
    passed = all_converged
    
    return TheoremResult(
        name="Theorem 1: Global Stability",
        passed=passed,
        metric=float(max_final_distance),
        detail=f"d={test_dims}, 10 trials each | Max final distance: {max_final_distance:.6f} | All converged: {all_converged}",
    )


def check_theorem_2() -> TheoremResult:
    """
    Theorem 2: Lyapunov Function.
    
    V(x) = D_KL(u || x) strictly decreases along all trajectories.
    """
    test_dims = [2, 3, 5, 10]
    all_decrease = True
    min_V_drop = float('inf')
    
    for d in test_dims:
        for trial in range(10):
            x0 = random_simplex_point(d)
            traj = iterate_softmax(x0, T=1.0, n_steps=20)
            
            V0 = lyapunov_V(traj[0])
            V1 = lyapunov_V(traj[1])
            drop = V0 - V1
            min_V_drop = min(min_V_drop, drop)
            
            if not kl_decrease_check(traj):
                all_decrease = False
    
    passed = all_decrease and min_V_drop > 1e-8
    
    return TheoremResult(
        name="Theorem 2: Lyapunov Function",
        passed=passed,
        metric=float(min_V_drop),
        detail=f"d={test_dims}, 10 trials each | Min V drop: {min_V_drop:.8f} | All decrease: {all_decrease}",
    )


def check_theorem_3() -> TheoremResult:
    """
    Theorem 3: Exponential Contraction Rate.
    
    Near uniform, ||S(x) - u|| ≈ ρ · ||x - u|| with ρ = 1/d.
    """
    test_dims = [2, 3, 5, 10, 20]
    rate_errors = []
    
    for d in test_dims:
        # Start very close to uniform
        u = uniform_dist(d)
        delta = np.random.randn(d) * 0.001
        delta -= delta.mean()  # project to simplex tangent space
        x0 = u + delta
        x0 = np.clip(x0, 1e-6, 1.0)
        x0 = x0 / x0.sum()
        
        # Track distance over iterations
        traj = iterate_softmax(x0, T=1.0, n_steps=20)
        distances = np.array([np.linalg.norm(x - u) for x in traj])
        
        # Fit log(distance) vs iteration for first 10 steps
        n_fit = min(10, len(distances))
        steps = np.arange(n_fit)
        log_dist = np.log(distances[:n_fit] + 1e-12)
        
        # Linear fit: log(dist) = a + slope * k
        slope = np.polyfit(steps, log_dist, 1)[0]
        
        # Theoretical rate: log(ρ) where ρ = 1/d
        expected_log_rate = np.log(1.0 / d)
        
        rate_error = abs(slope - expected_log_rate)
        rate_errors.append((d, slope, expected_log_rate, rate_error))
    
    # Check that all fitted rates are close to theoretical
    max_error = max(err for _, _, _, err in rate_errors)
    all_close = max_error < 0.5  # allow 0.5 tolerance
    
    passed = all_close
    
    detail_parts = [f"d={d}: fitted={s:.4f}, theory={t:.4f}, err={e:.4f}" for d, s, t, e in rate_errors]
    detail = f"Max error: {max_error:.4f} | " + " | ".join(detail_parts)
    
    return TheoremResult(
        name="Theorem 3: Exponential Contraction",
        passed=passed,
        metric=float(max_error),
        detail=detail,
    )


# =============================================================================
# Section 5: Main Runner
# =============================================================================

def main() -> int:
    print("=" * 70)
    print(" Softmax Lyapunov Stability — Empirical Verification")
    print("=" * 70)
    
    print("All verification uses analytical softmax iterations — no training.\n")
    
    manual_seed(1729)
    
    results = []
    
    print("--- Theorem 1: Global Stability ---")
    r1 = check_theorem_1()
    results.append(r1)
    print(f"  {'✓' if r1.passed else '✗'}  {r1.detail}")
    print()
    
    print("--- Theorem 2: Lyapunov Function ---")
    r2 = check_theorem_2()
    results.append(r2)
    print(f"  {'✓' if r2.passed else '✗'}  {r2.detail}")
    print()
    
    print("--- Theorem 3: Exponential Contraction ---")
    r3 = check_theorem_3()
    results.append(r3)
    print(f"  {'✓' if r3.passed else '✗'}  {r3.detail}")
    print()
    
    n_pass = sum(1 for r in results if r.passed)
    print("=" * 70)
    print(f"SUMMARY: {n_pass}/{len(results)} theorems verified")
    for r in results:
        flag = "✓ PASS" if r.passed else "✗ FAIL"
        print(f"   {flag}  {r.name}")
        print(f"          {r.detail}")
    print("=" * 70)
    
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
