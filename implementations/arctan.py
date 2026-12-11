"""Convex binary arctan activation objective with matrix-free Newton-CG.

Training loss is phi_star(u) - y*u, where phi_star is the finite
antiderivative of sigma(u) normalized by phi_star(0) = 0. Bernoulli
cross-entropy is used only as a test metric in the experiment script.
"""

import numpy as np

from sigmoid import Newton_CG_Logistic_Regression


class NewtonCGArctanRegression(Newton_CG_Logistic_Regression):
    @staticmethod
    def phi_star(u):
        """u/2 + [u*atan(u) - log(1+u²)/2]/pi; phi_star(0)=0."""
        u = np.asarray(u, dtype=float)
        magnitude = np.abs(u)
        return (
            np.maximum(u, 0.0)
            - (
                magnitude * np.arctan2(1.0, magnitude)
                + np.log(np.hypot(1.0, magnitude))
            )
            / np.pi
        )

    @staticmethod
    def probabilities_and_complements(u):
        u = np.asarray(u, dtype=float)
        small = np.arctan2(1.0, np.abs(u)) / np.pi
        p = np.where(u >= 0, 1.0 - small, small)
        q = np.where(u >= 0, small, 1.0 - small)
        return p, q

    @staticmethod
    def probability(u):
        return NewtonCGArctanRegression.probabilities_and_complements(u)[0]

    def objective(self, w):
        self.counts["objective"] += 1
        u = self.X @ w
        # Algebraically phi_star(u)-y*u. This form avoids cancellation for
        # correctly classified observations with large |u|.
        magnitude = np.abs(u)
        tail = (
            magnitude * np.arctan2(1.0, magnitude) + np.log(np.hypot(1.0, magnitude))
        ) / np.pi
        data_loss = np.maximum((1.0 - 2.0 * self.y) * u, 0.0) - tail
        penalty = self.without_bias(w)
        return float(data_loss.sum() + 0.5 * self.lam * (penalty @ penalty))

    def gradient_and_curvature(self, w):
        self.counts["gradient"] += 1
        u = self.X @ w
        probability = self.probability(u)
        curvature = (1.0 / np.hypot(1.0, u)) ** 2 / np.pi
        gradient = self.X.T @ (probability - self.y)
        gradient += self.lam * self.without_bias(w)
        return gradient, curvature


class Newton_CG_Atan_Classifier(NewtonCGArctanRegression):
    """Compatibility interface for the arctan implementation merged from PR #3."""

    activation = staticmethod(NewtonCGArctanRegression.probability)
    antiderivative = staticmethod(NewtonCGArctanRegression.phi_star)

    @staticmethod
    def activation_derivative(u):
        return (1.0 / np.hypot(1.0, u)) ** 2 / np.pi
