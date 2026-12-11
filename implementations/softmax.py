"""Multiclass softmax regression with a projected Newton–CG solver.

X includes a leading column of ones. The bias row of W is not penalized.
No optimization or machine-learning library is used here.
"""

import time

import numpy as np


class SoftmaxNewtonCG:
    def __init__(self, X, y, n_classes, lam=1.0, armijo_c=1e-4, backtrack_rho=0.5):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=int)
        self.n_classes = int(n_classes)
        self.lam = float(lam)
        self.armijo_c = float(armijo_c)
        self.backtrack_rho = float(backtrack_rho)
        if self.X.ndim != 2 or self.X.shape[1] < 2:
            raise ValueError("X must be a two-dimensional augmented feature matrix")
        if (
            self.y.shape != (len(self.X),)
            or np.any(self.y < 0)
            or np.any(self.y >= n_classes)
        ):
            raise ValueError("y must contain class indices from 0 to n_classes-1")
        if (
            n_classes < 2
            or lam < 0
            or not 0 < armijo_c < 1
            or not 0 < backtrack_rho < 1
        ):
            raise ValueError("invalid solver parameter")
        if not np.allclose(self.X[:, 0], 1):
            raise ValueError("the first column of X must be the bias column of ones")
        self.counts = {"objective": 0, "gradient": 0, "hvp": 0}

    @staticmethod
    def project(A):
        """Project class columns onto the sum-to-zero subspace: A P."""
        return A - A.mean(axis=1, keepdims=True)

    @staticmethod
    def without_bias(A):
        B = A.copy()
        B[0, :] = 0
        return B

    def probabilities(self, W):
        scores = self.X @ W
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    def objective(self, W):
        self.counts["objective"] += 1
        scores = self.X @ W
        shift = scores.max(axis=1)
        log_partition = shift + np.log(np.exp(scores - shift[:, None]).sum(axis=1))
        penalty = self.without_bias(W)
        return float(
            np.sum(log_partition - scores[np.arange(len(self.y)), self.y])
            + 0.5 * self.lam * np.sum(penalty * penalty)
        )

    def gradient_and_probabilities(self, W):
        self.counts["gradient"] += 1
        Z = self.probabilities(W)
        residual = Z.copy()
        residual[np.arange(len(self.y)), self.y] -= 1
        gradient = self.X.T @ residual + self.lam * self.without_bias(W)
        return self.project(gradient), Z

    def hessian_vector_product(self, V, Z):
        """H[VP]P = sum_i x_i (J_i V^T x_i)^T + lambda C VP."""
        self.counts["hvp"] += 1
        V = self.project(V)
        A = self.X @ V
        JA = Z * (A - np.sum(Z * A, axis=1, keepdims=True))
        return self.project(self.X.T @ JA + self.lam * self.without_bias(V))

    @staticmethod
    def conjugate_gradient(hvp, b, max_iterations, relative_tolerance):
        x = np.zeros_like(b)
        r = b.copy()
        p = r.copy()
        rr = float(np.sum(r * r))
        initial = np.sqrt(rr)
        if initial == 0:
            return x, 0, True
        for iteration in range(1, max_iterations + 1):
            Hp = hvp(p)
            curvature = float(np.sum(p * Hp))
            if not np.isfinite(curvature) or curvature <= 0:
                return x, iteration, False
            step = rr / curvature
            x += step * p
            r -= step * Hp
            new_rr = float(np.sum(r * r))
            if np.sqrt(new_rr) <= relative_tolerance * initial:
                return x, iteration, True
            p = r + (new_rr / rr) * p
            rr = new_rr
        return x, max_iterations, False

    def optimize(
        self,
        W_initial=None,
        maximum_outer_iterations=40,
        maximum_cg_iterations=100,
        cg_relative_tolerance=1e-3,
        gradient_relative_tolerance=1e-6,
        verbose=False,
    ):
        shape = (self.X.shape[1], self.n_classes)
        W = (
            np.zeros(shape)
            if W_initial is None
            else self.project(np.asarray(W_initial, dtype=float))
        )
        if W.shape != shape:
            raise ValueError("W_initial has the wrong shape")
        if maximum_outer_iterations < 1 or maximum_cg_iterations < 1:
            raise ValueError("iteration limits must be positive")
        self.counts = {"objective": 0, "gradient": 0, "hvp": 0}
        history = []
        initial_gradient_norm = None
        total_cg_iterations = 0
        termination_reason = "maximum_outer_iterations"
        started = time.perf_counter()
        for outer in range(maximum_outer_iterations + 1):
            value = self.objective(W)
            gradient, Z = self.gradient_and_probabilities(W)
            norm = float(np.linalg.norm(gradient))
            history.append(
                {
                    "outer": outer,
                    "objective": value,
                    "gradient_norm": norm,
                    "hvp_count": self.counts["hvp"],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            if verbose:
                print(f"outer={outer:2d}  E={value:.6e}  ||g||={norm:.3e}")
            if initial_gradient_norm is None:
                initial_gradient_norm = max(1.0, norm)
            if norm <= gradient_relative_tolerance * initial_gradient_norm:
                termination_reason = "gradient_tolerance"
                break
            if outer == maximum_outer_iterations:
                break
            direction, cg_steps, _ = self.conjugate_gradient(
                lambda V: self.hessian_vector_product(V, Z),
                -gradient,
                maximum_cg_iterations,
                cg_relative_tolerance,
            )
            total_cg_iterations += cg_steps
            slope = float(np.sum(gradient * direction))
            # Singular or poorly resolved Newton systems can give a bad step.
            if not np.isfinite(slope) or slope >= 0:
                direction = -gradient
                slope = -norm * norm
            alpha = 1.0
            while alpha >= 1e-12:
                trial = self.project(W + alpha * direction)
                if self.objective(trial) <= value + self.armijo_c * alpha * slope:
                    W = trial
                    break
                alpha *= self.backtrack_rho
            else:
                termination_reason = "line_search_failed"
                break
        return W, {
            "history": history,
            "total_cg_iterations": total_cg_iterations,
            "counts": self.counts.copy(),
            "termination_reason": termination_reason,
        }
