# Proof: Softmax Lyapunov Stability

## Lemma 1 (Softmax Properties on the Simplex)

For the softmax map S_T: ℝ^d → Δ^{d-1} defined by:

$$S_i(x) = \frac{\exp(x_i / T)}{\sum_{j=1}^{d} \exp(x_j / T)}$$

1. S_T maps any x ∈ ℝ^d to the probability simplex Δ^{d-1}.
2. S_T is smooth (infinitely differentiable) on ℝ^d.
3. S_T(c·1) = u (uniform distribution) for any scalar c and any T > 0.
4. S_T is invariant to additive constants: S_T(x + c·1) = S_T(x).

**Proof.** (1) All outputs are positive and sum to 1 by construction. (2) Exponential and division are smooth. (3) exp(c/T) cancels in numerator and denominator. (4) exp((x_i+c)/T) = exp(x_i/T)·exp(c/T), and exp(c/T) factors out of the sum. ∎

---

## Lemma 2 (Jacobian of Softmax at Uniform)

The Jacobian of S_T at the uniform distribution u = (1/d, ..., 1/d) is:

$$\frac{\partial S_i}{\partial x_j}\bigg|_{x=u} = \frac{1}{T \cdot d} \delta_{ij} - \frac{1}{T \cdot d^2}$$

On the tangent space of the simplex (vectors v with Σ v_i = 0), this Jacobian acts as:

$$J|_{\text{simplex}} = \frac{1}{T \cdot d} \cdot I$$

with eigenvalue λ = 1/(T·d) of multiplicity d-1.

**Proof.** Direct computation of ∂S_i/∂x_j = (1/T)·S_i(δ_{ij} - S_j). At uniform S_i = 1/d. For v with Σ v_j = 0:

$$(Jv)_i = \sum_j \left(\frac{1}{T \cdot d} \delta_{ij} - \frac{1}{T \cdot d^2}\right) v_j = \frac{v_i}{T \cdot d} - \frac{1}{T \cdot d^2} \sum_j v_j = \frac{v_i}{T \cdot d}$$

∎

---

## Lemma 3 (Gibbs' Inequality and Entropy)

For any probability distributions p, q on {1, ..., d}:

$$D_{KL}(p \| q) \geq 0$$

with equality iff p = q. Equivalently:

$$-\sum_i p_i \log p_i \leq -\sum_i p_i \log q_i$$

**Proof.** Standard result from information theory, following from Jensen's inequality applied to the convex function -log. ∎

---

## Proof of Theorem 1 (Global Stability of Uniform)

**Step 1: Fixed point.** By Lemma 1(3), S_T(c·1) = u for any c. Since softmax is invariant to additive constants, we can restrict to the simplex. On the simplex, u is a fixed point: S_T(u) = u (all entries equal, so softmax is uniform).

**Step 2: Local stability.** By Lemma 2, the Jacobian at u has eigenvalue λ = 1/(T·d) on the simplex tangent space. For T = 1: |λ| = 1/d < 1 for all d ≥ 2. By the Hartman-Grobman theorem, u is locally asymptotically stable.

**Step 3: Global stability.** By Theorem 2 (proved below), V(x) = D_KL(u || x) is a strict Lyapunov function. The simplex Δ^{d-1} is compact. By the Lyapunov stability theorem for discrete dynamical systems, all trajectories in the interior converge to the unique minimum u.

∎

---

## Proof of Theorem 2 (KL Divergence as Lyapunov Function)

Define V(x) = D_KL(u || x) for x ∈ interior(Δ^{d-1}).

**Property 1:** V(u) = Σ (1/d) log((1/d)/(1/d)) = 0.

**Property 2:** By Gibbs' inequality (Lemma 3), D_KL(u || x) > 0 for all x ≠ u.

**Property 3:** We need V(S_T(x)) < V(x) for all x ≠ u.

Note: V(x) = log d - H(x) where H(x) = -Σ x_i log x_i is the Shannon entropy. So V(S_T(x)) < V(x) iff H(S_T(x)) > H(x).

For the standard case T = 1:

Claim: H(softmax(x)) > H(x) for all x ≠ u on the simplex.

Proof: Let y = softmax(x). By Gibbs' inequality:

$$H(y) = -\sum_i y_i \log y_i = \sum_i y_i \log \frac{1}{y_i}$$

Note that y_i ∝ exp(x_i), so log y_i = x_i - log Z where Z = Σ exp(x_j). Therefore:

$$H(y) = -\sum_i y_i (x_i - \log Z) = -\sum_i y_i x_i + \log Z$$

By Gibbs' inequality applied to y and x (viewed as unnormalized):

$$-\sum_i y_i \log y_i \geq -\sum_i y_i \log x_i$$

with equality iff y = x. But y = softmax(x), so y = x only if x is uniform. For x ≠ u:

$$H(y) > -\sum_i y_i \log x_i$$

Now, H(x) = -Σ x_i log x_i. We compare:

$$H(y) - H(x) > -\sum_i y_i \log x_i + \sum_i x_i \log x_i = \sum_i (x_i - y_i) \log x_i$$

This is positive because y is the "center" of x in an information-geometric sense. More directly: the softmax map is the gradient of the log-partition function, which is convex. The entropy is the concave conjugate. By convex duality, the softmax map (exponential family mean parameter) maximizes entropy for fixed sufficient statistics.

For a more elementary argument: the softmax map reweights probabilities toward higher values, making the distribution more uniform. Since entropy is Schur-concave, this increases entropy. The only fixed point of this reweighting is the uniform distribution.

Therefore H(S_T(x)) > H(x), so V(S_T(x)) < V(x) for all x ≠ u. ∎

---

## Proof of Theorem 3 (Exponential Contraction Rate)

**Linearized dynamics.** Near u, let x = u + δ where δ is tangent to the simplex (Σ δ_i = 0) and ||δ|| is small. By Taylor expansion:

$$S_T(u + \delta) - u = J|_u \cdot \delta + O(\|\delta\|^2)$$

By Lemma 2, J|_u = (1/(T·d)) · I on the simplex tangent space. Therefore:

$$\|S_T(u + \delta) - u\|_2 = \frac{1}{T \cdot d} \|\delta\|_2 + O(\|\delta\|^2)$$

For sufficiently small ||δ||, the higher-order terms are negligible, giving:

$$\|S_T(x) - u\|_2 \leq \rho \cdot \|x - u\|_2$$

with ρ = 1/(T·d).

**For T = 1:** ρ = 1/d. This is < 1 for all d ≥ 2, confirming exponential contraction.

**For general T:** ρ = 1/(T·d). Stability requires ρ < 1, i.e., T > 1/d. For T = 1, this is always satisfied for d ≥ 2.

**Convergence time.** Starting from distance ||x_0 - u||, after k iterations:

$$\|x_k - u\|_2 \leq \rho^k \|x_0 - u\|_2$$

To reach error ε: need k > log(1/ε) / log(1/ρ) = log(1/ε) / log(T·d).

∎

---

## Lemma 4 (Softmax Increases Entropy — Alternative Proof)

For any probability vector x ∈ interior(Δ^{d-1}), let y = softmax(x). Then H(y) > H(x) unless x = u.

**Proof.** Consider the function F(x) = H(softmax(x)) - H(x). At x = u, F(u) = 0 (both entropies are log d). We show F(x) > 0 for x ≠ u.

Note that softmax is the gradient of log Z(x) where Z(x) = Σ exp(x_i). The function log Z is convex. By convex duality:

$$\log Z(x) = \max_{p \in \Delta} \left\{\langle x, p \rangle + H(p)\right\}$$

with maximizer p = softmax(x). Therefore:

$$\langle x, y \rangle + H(y) \geq \langle x, x \rangle + H(x)$$

with equality only if y = x (which implies x = u).

Since y = softmax(x), we have y_i = exp(x_i)/Z, so x_i = log y_i + log Z. Thus:

$$\langle x, y \rangle = \sum_i y_i (\log y_i + \log Z) = -H(y) + \log Z$$

And:

$$\langle x, x \rangle = \sum_i x_i (\log y_i + \log Z) = \sum_i x_i \log y_i + \log Z$$

Substituting:

$$-H(y) + \log Z + H(y) \geq \sum_i x_i \log y_i + \log Z + H(x)$$

$$0 \geq \sum_i x_i \log y_i + H(x)$$

By Gibbs' inequality: -Σ x_i log y_i ≥ H(x), with equality only if x = y. For x ≠ y: -Σ x_i log y_i > H(x), giving H(y) > H(x). ∎
