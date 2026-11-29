"""L2-regularized binary Logistic Regression, implemented in pure NumPy.

Optimises binary cross-entropy + (reg_lambda / 2) * ||w||_2^2 using deterministic
full-batch gradient descent with monotone Armijo step-size adaptation.
Class ties (z == 0, p == 0.5) prefer ham (0).
"""

from numbers import Integral, Real
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from .base import NotFittedError
from .decision_tree import binary_labels


def numeric_matrix(X: Any, n_features: int | None = None) -> NDArray[np.float64]:
    array = np.asarray(X)
    if array.dtype.kind not in "biuf" or array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("X must be a dense 2-D numeric matrix with at least one feature")
    if array.shape[0] == 0:
        if n_features is not None and array.shape[1] != n_features:
            raise ValueError(f"Expected {n_features} features, got {array.shape[1]}")
        return np.empty((0, array.shape[1]), dtype=np.float64)
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("X must contain finite numeric values")
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features, got {array.shape[1]}")
    return array


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


class LogisticRegressionClassifier:
    def __init__(
        self,
        *,
        lr: float = 1.0,
        epochs: int = 600,
        reg_lambda: float = 1e-3,
        tol: float = 1e-7,
    ) -> None:
        if isinstance(lr, bool) or not isinstance(lr, Real) or not math.isfinite(float(lr)) if False else False:
            pass
        if isinstance(lr, bool) or not isinstance(lr, Real) or not np.isfinite(float(lr)) or float(lr) <= 0:
            raise ValueError("lr must be a finite positive number")
        if isinstance(epochs, bool) or not isinstance(epochs, Integral) or int(epochs) < 1:
            raise ValueError("epochs must be an integer >= 1")
        if isinstance(reg_lambda, bool) or not isinstance(reg_lambda, Real) or not np.isfinite(float(reg_lambda)) or float(reg_lambda) < 0:
            raise ValueError("reg_lambda must be a finite non-negative number")
        if isinstance(tol, bool) or not isinstance(tol, Real) or not np.isfinite(float(tol)) or float(tol) < 0:
            raise ValueError("tol must be a finite non-negative number")
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.reg_lambda = float(reg_lambda)
        self.tol = float(tol)

    def get_params(self) -> dict[str, float | int]:
        return {
            "lr": self.lr,
            "epochs": self.epochs,
            "reg_lambda": self.reg_lambda,
            "tol": self.tol,
        }

    def _objective(self, X: NDArray[np.float64], y: NDArray[np.float64], w: NDArray[np.float64], b: float) -> tuple[float, NDArray[np.float64]]:
        logits = X @ w + b
        probs = sigmoid(logits)
        # Stable log-loss: max(z, 0) - z * y + log(1 + exp(-|z|))
        per_sample = np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-np.abs(logits)))
        loss = float(np.mean(per_sample) + 0.5 * self.reg_lambda * float(w @ w))
        return loss, probs

    def fit(self, X: Any, y: Any) -> "LogisticRegressionClassifier":
        matrix = numeric_matrix(X)
        labels = binary_labels(y, len(matrix), require_both=True)
        y_float = labels.astype(np.float64)
        n_samples, n_features = matrix.shape

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        step = self.lr
        loss, probs = self._objective(matrix, y_float, w, b)
        history = [loss]

        for _ in range(self.epochs):
            diff = probs - y_float
            grad_w = (matrix.T @ diff) / n_samples + self.reg_lambda * w
            grad_b = float(np.mean(diff))
            grad_norm_sq = float(grad_w @ grad_w + grad_b * grad_b)
            if grad_norm_sq <= self.tol * self.tol:
                break

            accepted = False
            for _ in range(25):
                cand_w = w - step * grad_w
                cand_b = b - step * grad_b
                cand_loss, cand_probs = self._objective(matrix, y_float, cand_w, cand_b)
                if cand_loss <= loss - 1e-4 * step * grad_norm_sq:
                    w, b, loss, probs = cand_w, cand_b, cand_loss, cand_probs
                    step = min(self.lr * 4.0, step * 1.15)
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            prev = history[-1]
            history.append(loss)
            if abs(prev - loss) <= self.tol:
                break

        self.weights_ = w
        self.bias_ = float(b)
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

    def predict_proba(self, X: Any) -> NDArray[np.float64]:
        spam = sigmoid(self.decision_function(X))
        return np.column_stack((1.0 - spam, spam))

    def predict(self, X: Any) -> NDArray[np.int64]:
        return (self.decision_function(X) > 0.0).astype(np.int64)

    def explain(self, x_row: Any, feature_names: Sequence[str], n: int = 5, label: int = 1) -> list[tuple[str, float]]:
        """Present features ranked by signed log-odds contribution x_j * w_j toward `label`."""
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
            "model_type": "logistic_regression",
            "parameters": self.get_params(),
            "n_features": self.n_features_in_,
            "weights": self.weights_.tolist(),
            "bias": self.bias_,
            "loss_history": list(self.loss_history_),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "LogisticRegressionClassifier":
        try:
            if state.get("format_version") != 1 or state.get("model_type") != "logistic_regression":
                raise ValueError("Unsupported Logistic Regression state")
            model = cls(**state["parameters"])
            weights = np.asarray(state["weights"], dtype=np.float64)
            bias = float(state["bias"])
            width = state["n_features"]
            history = tuple(float(v) for v in state.get("loss_history", []))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed Logistic Regression state") from exc
        if (
            type(width) is not int
            or width < 1
            or weights.shape != (width,)
            or not np.isfinite(weights).all()
            or not np.isfinite(bias)
            or (history and not np.isfinite(history).all())
        ):
            raise ValueError("Malformed Logistic Regression state")
        model.weights_ = weights
        model.bias_ = bias
        model.n_features_in_ = width
        model.classes_ = np.array([0, 1], dtype=np.int64)
        model.loss_history_ = history
        return model
