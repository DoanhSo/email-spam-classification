"""k-Nearest Neighbors classifier for text vectors, implemented in pure NumPy.

Supports vectorised cosine similarity (default, suited for sparse/binary bag-of-words)
and Euclidean distance, with distance-weighted or uniform voting.
Zero-norm queries (no vocabulary match) fall back safely to training class priors.
Class ties (p == 0.5) prefer ham (0).
"""

from numbers import Integral
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from .base import NotFittedError
from .decision_tree import binary_labels
from .logistic_regression import numeric_matrix


class KNNClassifier:
    def __init__(
        self,
        *,
        k: int = 5,
        metric: str = "cosine",
        weights: str = "distance",
    ) -> None:
        if isinstance(k, bool) or not isinstance(k, Integral) or int(k) < 1:
            raise ValueError("k must be an integer >= 1")
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric must be 'cosine' or 'euclidean'")
        if weights not in ("distance", "uniform"):
            raise ValueError("weights must be 'distance' or 'uniform'")
        self.k = int(k)
        self.metric = metric
        self.weights = weights

    def get_params(self) -> dict[str, int | str]:
        return {
            "k": self.k,
            "metric": self.metric,
            "weights": self.weights,
        }

    def fit(self, X: Any, y: Any) -> "KNNClassifier":
        matrix = numeric_matrix(X)
        if (matrix < 0).any() and self.metric == "cosine":
            # Cosine works on any real vector, keep general float32/64 storage.
            pass
        labels = binary_labels(y, len(matrix), require_both=True)
        self.X_train_ = matrix.astype(np.float32, copy=True)
        self.y_train_ = labels.astype(np.int64, copy=True)
        self.train_norms_ = np.linalg.norm(matrix, axis=1)
        self.train_sq_ = np.sum(matrix * matrix, axis=1)
        self.class_prior_ = float(np.mean(labels))
        self.n_features_in_ = matrix.shape[1]
        self.classes_ = np.array([0, 1], dtype=np.int64)
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "X_train_"):
            raise NotFittedError("Fit the model before prediction")

    def _query_neighbors(self, matrix: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]]:
        n_train = len(self.X_train_)
        k_eff = min(self.k, n_train)
        train_f64 = self.X_train_.astype(np.float64, copy=False)
        q_norms = np.linalg.norm(matrix, axis=1)
        zero_query = q_norms <= 1e-12

        if self.metric == "cosine":
            safe_q = np.where(zero_query, 1.0, q_norms)[:, None]
            safe_t = np.where(self.train_norms_ <= 1e-12, 1.0, self.train_norms_)[None, :]
            sim = (matrix @ train_f64.T) / (safe_q * safe_t)
            sim = np.clip(sim, -1.0, 1.0)
            sim[:, self.train_norms_ <= 1e-12] = 0.0
            sim[zero_query, :] = 0.0
            distances = 1.0 - sim
        else:
            q_sq = np.sum(matrix * matrix, axis=1)[:, None]
            sq_dist = q_sq + self.train_sq_[None, :] - 2.0 * (matrix @ train_f64.T)
            distances = np.sqrt(np.maximum(sq_dist, 0.0))

        # Deterministic tie-breaking: add tiny index offset only for ordering, or lexsort.
        n_queries = len(matrix)
        top_idx = np.empty((n_queries, k_eff), dtype=np.int64)
        top_dist = np.empty((n_queries, k_eff), dtype=np.float64)
        train_indices = np.arange(n_train, dtype=np.int64)
        for i in range(n_queries):
            row_d = distances[i]
            if k_eff < n_train:
                cand = np.argpartition(row_d, k_eff - 1)[: min(n_train, k_eff + 32)]
                # Exact tie-aware selection: include all tied boundary candidates if needed
                kth_val = np.partition(row_d, k_eff - 1)[k_eff - 1]
                cand = np.flatnonzero(row_d <= kth_val + 1e-15)
                order = cand[np.lexsort((train_indices[cand], row_d[cand]))][:k_eff]
            else:
                order = np.lexsort((train_indices, row_d))[:k_eff]
            top_idx[i] = order
            top_dist[i] = row_d[order]
        return top_idx, top_dist, zero_query

    def predict_proba(self, X: Any) -> NDArray[np.float64]:
        self._check_fitted()
        matrix = numeric_matrix(X, self.n_features_in_)
        if len(matrix) == 0:
            return np.empty((0, 2), dtype=np.float64)

        top_idx, top_dist, zero_query = self._query_neighbors(matrix)
        neighbor_y = self.y_train_[top_idx].astype(np.float64)
        spam_prob = np.empty(len(matrix), dtype=np.float64)

        for i in range(len(matrix)):
            if self.metric == "cosine" and zero_query[i]:
                spam_prob[i] = self.class_prior_
                continue
            d = top_dist[i]
            y_k = neighbor_y[i]
            if self.weights == "uniform":
                spam_prob[i] = float(np.mean(y_k))
            else:
                exact = d <= 1e-12
                if np.any(exact):
                    spam_prob[i] = float(np.mean(y_k[exact]))
                elif self.metric == "cosine":
                    w = np.maximum(1.0 - d, 0.0)
                    total_w = float(np.sum(w))
                    spam_prob[i] = float(w @ y_k / total_w) if total_w > 1e-12 else self.class_prior_
                else:
                    w = 1.0 / (d + 1e-9)
                    spam_prob[i] = float(w @ y_k / np.sum(w))

        return np.column_stack((1.0 - spam_prob, spam_prob))

    def predict(self, X: Any) -> NDArray[np.int64]:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(np.int64)

    def neighbor_details(self, x_row: Any) -> dict[str, float | int]:
        self._check_fitted()
        row = numeric_matrix([x_row], self.n_features_in_)
        top_idx, top_dist, zero_query = self._query_neighbors(row)
        y_k = self.y_train_[top_idx[0]]
        if self.metric == "cosine":
            mean_sim = 0.0 if zero_query[0] else float(np.mean(np.maximum(1.0 - top_dist[0], 0.0)))
        else:
            mean_sim = float(np.mean(1.0 / (1.0 + top_dist[0])))
        return {
            "k": int(len(y_k)),
            "spam_neighbors": int(np.sum(y_k == 1)),
            "mean_similarity": mean_sim,
        }

    def explain(self, x_row: Any, feature_names: Sequence[str], n: int = 5, label: int = 1) -> list[tuple[str, float]]:
        """Rank present words by weighted overlap with spam vs ham nearest neighbors."""
        self._check_fitted()
        row = numeric_matrix([x_row], self.n_features_in_)[0]
        if len(feature_names) != row.size:
            raise ValueError("feature_names must match the number of features")
        present = np.flatnonzero(row > 0)
        if not len(present):
            return []

        top_idx, top_dist, _ = self._query_neighbors(row[None, :])
        idx_k, d_k = top_idx[0], top_dist[0]
        neigh_X = self.X_train_[idx_k].astype(np.float64)
        neigh_sign = np.where(self.y_train_[idx_k] == 1, 1.0, -1.0)
        if self.metric == "cosine":
            w = np.maximum(1.0 - d_k, 1e-6)
        else:
            w = 1.0 / (1.0 + d_k)
        w = w / np.sum(w)

        # Positive score => word appears in nearby spam emails; negative => nearby ham emails.
        signed_overlap = row * ((w * neigh_sign) @ (neigh_X > 0))
        direction = -1.0 if label == 1 else 1.0
        order = present[np.argsort(direction * signed_overlap[present], kind="stable")]
        return [(str(feature_names[i]), float(signed_overlap[i])) for i in order[:n]]

    def to_dict(self, *, include_memory: bool = True) -> dict[str, Any]:
        self._check_fitted()
        payload: dict[str, Any] = {
            "format_version": 1,
            "model_type": "knn",
            "parameters": self.get_params(),
            "n_features": self.n_features_in_,
            "n_samples": int(len(self.X_train_)),
        }
        if include_memory:
            payload["X_train"] = self.X_train_.tolist()
            payload["y_train"] = self.y_train_.tolist()
        return payload

    @classmethod
    def from_dict(
        cls,
        state: dict[str, Any],
        *,
        X_train: NDArray[Any] | None = None,
        y_train: NDArray[Any] | None = None,
    ) -> "KNNClassifier":
        try:
            if state.get("format_version") != 1 or state.get("model_type") != "knn":
                raise ValueError("Unsupported k-NN state")
            model = cls(**state["parameters"])
            width = state["n_features"]
            n_samples = state["n_samples"]
            raw_X = state["X_train"] if X_train is None else X_train
            raw_y = state["y_train"] if y_train is None else y_train
            if type(width) is not int or width < 1 or type(n_samples) is not int or n_samples < 2:
                raise ValueError("Invalid k-NN dimensions")
            model.fit(raw_X, raw_y)
            if model.n_features_in_ != width or len(model.X_train_) != n_samples:
                raise ValueError("Loaded k-NN memory does not match header")
            return model
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed k-NN state") from exc
