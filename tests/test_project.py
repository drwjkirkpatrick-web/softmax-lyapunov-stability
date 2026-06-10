"""
test_project.py
===============

pytest suite for the Softmax Lyapunov Stability proof project.

Run with:
    source ~/heartlib/.venv/bin/activate
    python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "empirical"))
from verify import (
    softmax,
    uniform_dist,
    random_simplex_point,
    kl_divergence,
    entropy,
    lyapunov_V,
    iterate_softmax,
    convergence_distance,
    kl_decrease_check,
    check_theorem_1,
    check_theorem_2,
    check_theorem_3,
    manual_seed,
)


@pytest.fixture(scope="module", autouse=True)
def seed():
    manual_seed(1729)


class TestSoftmapBasics:
    """Unit tests for softmax dynamics primitives."""

    def test_softmax_is_probability(self):
        x = np.array([1.0, 2.0, 3.0])
        s = softmax(x)
        assert abs(s.sum() - 1.0) < 1e-10
        assert np.all(s >= 0)

    def test_uniform_from_uniform_logits(self):
        x = np.zeros(5)
        s = softmax(x)
        expected = np.ones(5) / 5
        assert np.allclose(s, expected)

    def test_invariance_to_shift(self):
        x = np.array([1.0, 2.0, 3.0])
        s1 = softmax(x)
        s2 = softmax(x + 100.0)
        assert np.allclose(s1, s2)

    def test_temperature_effect(self):
        x = np.array([0.0, 1.0, 2.0])
        s_hot = softmax(x, T=0.1)   # low T = sharp
        s_cool = softmax(x, T=10.0)  # high T = flat
        assert s_hot.max() > s_cool.max()  # hotter is more peaked

    def test_entropy_bounds(self):
        d = 5
        u = uniform_dist(d)
        assert entropy(u) > 0
        assert entropy(u) <= np.log(d) + 1e-10  # allow fp tolerance

    def test_kl_nonnegative(self):
        d = 4
        p = random_simplex_point(d)
        q = random_simplex_point(d)
        assert kl_divergence(p, q) >= 0

    def test_lyapunov_at_uniform(self):
        d = 5
        u = uniform_dist(d)
        assert lyapunov_V(u) < 1e-10

    def test_lyapunov_positive_elsewhere(self):
        d = 5
        x = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
        assert lyapunov_V(x) > 1e-6


class TestConvergence:
    """Tests for trajectory convergence properties."""

    def test_convergence_to_uniform(self):
        d = 5
        x0 = random_simplex_point(d)
        traj = iterate_softmax(x0, T=1.0, n_steps=50)
        final_dist = convergence_distance(traj)
        assert final_dist < 1e-3

    def test_kl_decreases(self):
        d = 5
        x0 = random_simplex_point(d)
        traj = iterate_softmax(x0, T=1.0, n_steps=20)
        assert kl_decrease_check(traj)

    def test_entropy_increases(self):
        d = 5
        x0 = random_simplex_point(d)
        traj = iterate_softmax(x0, T=1.0, n_steps=20)
        entropies = [entropy(x) for x in traj]
        for i in range(len(entropies) - 1):
            assert entropies[i + 1] >= entropies[i] - 1e-8


class TestTheorem1:
    def test_pass(self):
        r = check_theorem_1()
        assert r.passed, f"Theorem 1 failed: {r.detail}"


class TestTheorem2:
    def test_pass(self):
        r = check_theorem_2()
        assert r.passed, f"Theorem 2 failed: {r.detail}"


class TestTheorem3:
    def test_pass(self):
        r = check_theorem_3()
        assert r.passed, f"Theorem 3 failed: {r.detail}"
