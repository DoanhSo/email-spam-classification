"""Primal L2-regularized Linear SVM (Hinge Loss), implemented in pure NumPy.

Maps external labels {0, 1} to internal targets {-1, +1}, optimises:
    0.5 * reg_lambda * ||w||_2^2 + mean(max(0, 1 - y_tilde * (X @ w + b)))
via deterministic full-batch subgradient descent, keeping the lowest-loss iterate.
Margin ties (decision_function == 0) prefer ham (0).
"""

from numbers import Integral, Real
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from .base import NotFittedError
from .decision_tree import binary_labels
from .logistic_regression import numeric_matrix


class LinearSVMClassifier:
    def __init__(
        self,
        *,
        lr: float = 0.2,
        epochs: int = 700,
        reg_lambda: float = 1e-3,
    ) -> None:
        if isinstance(lr, bool) or not isinstance(lr, Real) or not np.isfinite(float(lr)) or float(lr) <= 0:
            raise ValueError("lr must be a finite positive number")
        if isinstance(epochs, bool) or not isinstance(epochs, Integral) or int(epochs) < 1:
            raise ValueError("epochs must be an integer >= 1")
        if isinstance(reg_lambda, bool) or not isinstance(reg_lambda, Real) or not np.isfinite(float(reg_lambda)) or float(reg_lambda) <= 0:
            raise ValueError("reg_lambda must be a finite positive number")
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.reg_lambda = float(reg_lambda)

    def get_params(self) -> dict[str, float | int]:
        return {
            "lr": self.lr,
            "epochs": self.epochs,
            "reg_lambda": self.reg_lambda,
        }

    def _objective(
        self,
        X: NDArray[np.float64],
        y_signed: NDArray[np.float64],
        w: NDArray[np.float64],
        b: float,
    ) -> tuple[float, NDArray[np.float64]]:
        margins = y_signed * (X @ w + b)
        hinge = np.maximum(0.0, 1.0 - margins)
        loss = float(0.5 * self.reg_lambda * float(w @ w) + np.mean(hinge))
        return loss, margins

    def fit(self, X: Any, y: Any) -> "LinearSVMClassifier":
        matrix = numeric_matrix(X)
        labels = binary_labels(y, len(matrix), require_both=True)
        y_signed = np.where(labels == 1, 1.0, -1.0)
        n_samples, n_features = matrix.shape

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        best_loss, margins = self._objective(matrix, y_signed, w, b)
        best_w = w.copy()
        best_b = b
        history = [best_loss]

        for step_idx in range(1, self.epochs + 1):
            violated = margins < 1.0
            if np.any(violated):
                active_y = np.where(violated, y_signed, 0.0)
                grad_w = self.reg_lambda * w - (matrix.T @ active_y) / n_samples
                grad_b = -float(np.mean(active_y))
            else:
                grad_w = self.reg_lambda * w
                grad_b = 0.0

            eta = self.lr / np.sqrt(1.0 + step_idx / 40.0)
            w = w - eta * grad_w
            b = b - eta * grad_b
            loss, margins = self._objective(matrix, y_signed, w, b)
            history.append(loss)
            if loss < best_loss:
                best_loss = loss
                best_w = w.copy()
                best_b = float(b)

        self.weights_ = best_w
        self.bias_ = best_b
        self.n_features_in_ = n_features
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.loss_history_ = tuple(float(v) for v in history)
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "weights_"):
            raise NotFittedError("Fit the model before prediction")

    def decision_function(self, X: Any) -> NDArray[np.float64]:
        self._check_fitted()
        matrix = numeric_matrix(X, self.n_features_in_)
        return matrix @ self.weights_ + self.bias_

    def predict(self, X: Any) -> NDArray[np.int64]:
        return (self.decision_function(X) > 0.0).astype(np.int64)

    def explain(self, x_row: Any, feature_names: Sequence[str], n: int = 5, label: int = 1) -> list[tuple[str, float]]:
        """Present features ranked by signed hyperplane margin contribution x_j * w_j."""
        self._check_fitted()
        row = numeric_matrix([x_row], self.n_features_in_)[0]
        if len(feature_names) != row.size:
            raise ValueError("feature_names must match the number of features")
        contribution = row * self.weights_
        present = np.flatnonzero(row != 0)
        direction = -1.0 if label == 1 else 1.0
        order = present[np.argsort(direction * contribution[present], kind="stable")]
        return [(str(feature_names[i]), float(contribution[i])) for i in order[:n]]

    def to_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "format_version": 1,
            "model_type": "linear_svm",
            "parameters": self.get_params(),
            "n_features": self.n_features_in_,
            "weights": self.weights_.tolist(),
            "bias": self.bias_,
            "loss_history": list(self.loss_history_),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "LinearSVMClassifier":
        try:
            if state.get("format_version") != 1 or state.get("model_type") != "linear_svm":
                raise ValueError("Unsupported Linear SVM state")
            model = cls(**state["parameters"])
            weights = np.asarray(state["weights"], dtype=np.float64)
            bias = float(state["bias"])
            width = state["n_features"]
            history = tuple(float(v) for v in state.get("loss_history", []))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed Linear SVM state") from exc
        if (
            type(width) is not int
            or width < 1
            or weights.shape != (width,)
            or not np.isfinite(weights).all()
            or not np.isfinite(bias)
            or (history and not np.isfinite(history).all())
        ):
            raise ValueError("Malformed Linear SVM state")
        model.weights_ = weights
        model.bias_ = bias
        model.n_features_in_ = width
        model.classes_ = np.array([0, 1], dtype=np.int64)
        model.loss_history_ = history
        return model
