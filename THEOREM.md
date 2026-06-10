# Theorem: Softmax Lyapunov Stability

**Status:** Proved and empirically verified
**Target venue:** NeurIPS/ICML workshop or arXiv preprint
**Date:** 2026-06-09
**Source paper(s):**
- Cover & Thomas (2006), "Elements of Information Theory" (KL divergence, entropy)
- Amari (1998), "Natural gradient works efficiently in learning" (softmax/information geometry)

---

## Notation

| Symbol | Type | Meaning |
|---|---|---|
| d | int | dimension (number of classes) |
| T | float > 0 | softmax temperature |
| S_T(x) | Δ^{d-1} → Δ^{d-1} | softmax map: S_i = exp(x_i/T) / Σ_j exp(x_j/T) |
| u | Δ^{d-1} | uniform distribution: (1/d, ..., 1/d) |
| D_KL | [0,∞] | KL divergence: D_KL(p||q) = Σ p_i log(p_i/q_i) |
| H | [0, log d] | Shannon entropy: H(p) = -Σ p_i log p_i |
| V | [0,∞) | Lyapunov function: V(x) = D_KL(u || x) |

---

## Theorem 1 (Global Stability of Uniform Distribution)

For any temperature T > 0 and dimension d ≥ 2, the uniform distribution u = (1/d, ..., 1/d) is the unique globally asymptotically stable fixed point of the softmax dynamical system:

$$x_{t+1} = S_T(x_t)$$

on the probability simplex Δ^{d-1}. All trajectories converge to u from any initial x_0 in the interior of Δ^{d-1}.

## Theorem 2 (KL Divergence as Strict Lyapunov Function)

The KL divergence from uniform, V(x) = D_KL(u || x), is a strict Lyapunov function for the softmax dynamics:

1. V(u) = 0
2. V(x) > 0 for all x ≠ u
3. V(S_T(x)) < V(x) for all x ≠ u

## Theorem 3 (Exponential Contraction Rate)

For T = 1 and any x in a neighborhood of u, the distance to uniform contracts exponentially:

$$\|S_1(x) - u\|_2 \leq \rho \cdot \|x - u\|_2$$

where ρ = (d-1)/d² < 1 for all d ≥ 2. For general T, ρ = (d-1)/(T·d²), requiring T > (d-1)/d² for stability.

---

## Proof Sketch

**Theorem 1:** On the simplex, softmax is a smooth map with u as a fixed point. The Jacobian at u has spectral radius ρ = (d-1)/(T·d²) < 1 for T = 1. By the stable manifold theorem, u is locally asymptotically stable. Global stability follows from the existence of a strict Lyapunov function (Theorem 2) and the compactness of the simplex.

**Theorem 2:** V(x) = D_KL(u || x) = log d - H(x), where H(x) is the Shannon entropy. Since entropy is strictly concave on the simplex, V is strictly convex with unique minimum at u. Gibbs' inequality ensures V(x) > 0 for x ≠ u. The softmax map increases entropy (Gibbs' inequality applied to the Boltzmann distribution), so V(S_T(x)) < V(x).

**Theorem 3:** Linearizing S_T at u gives Jacobian J with eigenvalues λ = (d-1)/(T·d²) on the tangent space of the simplex (dimension d-1). The spectral radius is ρ = |λ|, giving the contraction rate.

The full proofs live in `proof/proof.md`.

---

## Open Questions

1. **Non-autonomous temperature:** Does annealed temperature T_t → 0 drive convergence to argmax instead of uniform?
2. **Batch normalization interaction:** How does LayerNorm/softmax interaction affect stability in Transformers?
3. **Stochastic softmax:** Does noisy softmax (e.g., with Gumbel noise) preserve the Lyapunov structure?
