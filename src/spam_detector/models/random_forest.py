"""Random Forest of CART Gini binary trees, implemented in pure NumPy.

Each estimator learns on a bootstrap sample with random feature subspaces at
every split node. Predictions average leaf spam probabilities across trees;
ties (p == 0.5) prefer ham (0).
"""

from dataclasses import asdict
from numbers import Integral
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from .base import NotFittedError
from .decision_tree import Node, binary_labels, binary_matrix, gini, validate_parameters


def _resolve_max_features(max_features: str | int | None, n_features: int) -> int:
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(max_features, bool) or not isinstance(max_features, Integral) or int(max_features) < 1:
        raise ValueError("max_features must be 'sqrt', 'log2', None, or an integer >= 1")
    return min(int(max_features), n_features)


class RandomForestClassifier:
    def __init__(
        self,
        *,
        n_estimators: int = 50,
        max_depth: int | None = 18,
        min_samples_split: int = 4,
        min_samples_leaf: int = 1,
        max_features: str | int | None = "sqrt",
        seed: int = 42,
    ) -> None:
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral) or int(n_estimators) < 1:
            raise ValueError("n_estimators must be an integer >= 1")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer")
        validate_parameters(max_depth, min_samples_split, min_samples_leaf)
        _resolve_max_features(max_features, 10)
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features if isinstance(max_features, str) or max_features is None else int(max_features)
        self.seed = int(seed)

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "seed": self.seed,
        }

    def _fit_single_tree(
        self,
        matrix: NDArray[np.uint8],
        labels: NDArray[np.int64],
        k_sub: int,
        rng: np.random.Generator,
        importances: NDArray[np.float64],
    ) -> tuple[Node, ...]:
        n_total = len(labels)
        nodes = [Node(n_total, int(labels.sum()), 0)]
        pending = [(0, np.arange(n_total))]
        n_features = matrix.shape[1]

        while pending:
            node_id, indices = pending.pop()
            node = nodes[node_id]
            if (
                node.spam_count in (0, node.n_samples)
                or node.n_samples < self.min_samples_split
                or (self.max_depth is not None and node.depth >= self.max_depth)
            ):
                continue

            if k_sub < n_features:
                candidate_cols = np.sort(rng.choice(n_features, size=k_sub, replace=False))
            else:
                candidate_cols = np.arange(n_features)

            sub_X = matrix[indices][:, candidate_cols]
            local_y = labels[indices]
            right_n = sub_X.sum(axis=0, dtype=np.int64)
            right_spam = sub_X[local_y == 1].sum(axis=0, dtype=np.int64)
            left_n = node.n_samples - right_n
            left_spam = node.spam_count - right_spam

            valid = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            valid_local = np.flatnonzero(valid)
            if not len(valid_local):
                continue

            p_left = left_spam[valid_local] / left_n[valid_local]
            p_right = right_spam[valid_local] / right_n[valid_local]
            impurity = (
                left_n[valid_local] * 2.0 * p_left * (1.0 - p_left)
                + right_n[valid_local] * 2.0 * p_right * (1.0 - p_right)
            ) / node.n_samples

            best_pos = int(np.argmin(impurity))
            gain = gini(node.spam_count, node.n_samples) - float(impurity[best_pos])
            if gain <= 1e-12:
                continue

            chosen_local = int(valid_local[best_pos])
            feature = int(candidate_cols[chosen_local])
            importances[feature] += (node.n_samples / n_total) * gain

            right_mask = sub_X[:, chosen_local] == 1
            left_id, right_id = len(nodes), len(nodes) + 1
            nodes.extend([
                Node(int(left_n[chosen_local]), int(left_spam[chosen_local]), node.depth + 1),
                Node(int(right_n[chosen_local]), int(right_spam[chosen_local]), node.depth + 1),
            ])
            nodes[node_id] = Node(
                node.n_samples, node.spam_count, node.depth, feature, left_id, right_id
            )
            pending.extend([(right_id, indices[right_mask]), (left_id, indices[~right_mask])])

        return tuple(nodes)

    def fit(self, X: Any, y: Any) -> "RandomForestClassifier":
        matrix = binary_matrix(X)
        labels = binary_labels(y, len(matrix), require_both=True)
        n_samples, n_features = matrix.shape
        k_sub = _resolve_max_features(self.max_features, n_features)

        master_rng = np.random.default_rng(self.seed)
        importances = np.zeros(n_features, dtype=np.float64)
        trees: list[tuple[Node, ...]] = []

        for _ in range(self.n_estimators):
            tree_seed = int(master_rng.integers(0, 2**31 - 1))
            tree_rng = np.random.default_rng(tree_seed)
            boot_idx = tree_rng.integers(0, n_samples, size=n_samples)
            trees.append(self._fit_single_tree(matrix[boot_idx], labels[boot_idx], k_sub, tree_rng, importances))

        total_imp = float(importances.sum())
        if total_imp > 0.0:
            importances /= total_imp

        self.trees_ = tuple(trees)
        self.feature_importances_ = importances
        self.n_features_in_ = n_features
        self.classes_ = np.array([0, 1], dtype=np.int64)
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "trees_"):
            raise NotFittedError("Fit the model before prediction")

    @staticmethod
    def _tree_spam_proba(tree: tuple[Node, ...], matrix: NDArray[np.uint8]) -> NDArray[np.float64]:
        out = np.empty(len(matrix), dtype=np.float64)
        pending = [(0, np.arange(len(matrix)))]
        while pending:
            node_id, rows = pending.pop()
            if not len(rows):
                continue
            node = tree[node_id]
            if node.feature is None:
                out[rows] = node.spam_count / node.n_samples
            else:
                mask = matrix[rows, node.feature] == 1
                pending.extend([(node.left, rows[~mask]), (node.right, rows[mask])])
        return out

    def predict_proba(self, X: Any) -> NDArray[np.float64]:
        self._check_fitted()
        matrix = binary_matrix(X, self.n_features_in_)
        if len(matrix) == 0:
            return np.empty((0, 2), dtype=np.float64)
        spam = np.mean([self._tree_spam_proba(tree, matrix) for tree in self.trees_], axis=0)
        return np.column_stack((1.0 - spam, spam))

    def predict(self, X: Any) -> NDArray[np.int64]:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(np.int64)

    def vote_details(self, x_row: Any) -> dict[str, int]:
        """Count how many individual trees predict spam on a single email vector."""
        self._check_fitted()
        row = binary_matrix([x_row], self.n_features_in_)
        tree_probs = [float(self._tree_spam_proba(tree, row)[0]) for tree in self.trees_]
        spam_votes = sum(p > 0.5 for p in tree_probs)
        return {"spam_trees": int(spam_votes), "n_estimators": len(self.trees_)}

    def explain(self, x_row: Any, feature_names: Sequence[str], n: int = 5, label: int = 1) -> list[tuple[str, float]]:
        """Rank present words by average spam-probability shift along all tree decision paths."""
        self._check_fitted()
        row = binary_matrix([x_row], self.n_features_in_)[0]
        if len(feature_names) != row.size:
            raise ValueError("feature_names must match the number of features")

        contributions = np.zeros(self.n_features_in_, dtype=np.float64)
        for tree in self.trees_:
            idx = 0
            while tree[idx].feature is not None:
                node = tree[idx]
                feat = node.feature
                next_idx = node.right if row[feat] == 1 else node.left
                child = tree[next_idx]
                delta = (child.spam_count / child.n_samples) - (node.spam_count / node.n_samples)
                contributions[feat] += delta
                idx = next_idx
        contributions /= len(self.trees_)

        present = np.flatnonzero(row > 0)
        if not len(present):
            return []
        # Fall back gently to global importance sign if a present word wasn't split on directly.
        direction = -1.0 if label == 1 else 1.0
        order = present[np.argsort(direction * contributions[present], kind="stable")]
        return [(str(feature_names[i]), float(contributions[i])) for i in order[:n]]

    def to_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "format_version": 1,
            "model_type": "random_forest",
            "parameters": self.get_params(),
            "n_features": self.n_features_in_,
            "feature_importances": self.feature_importances_.tolist(),
            "trees": [[asdict(node) for node in tree] for tree in self.trees_],
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "RandomForestClassifier":
        try:
            if state.get("format_version") != 1 or state.get("model_type") != "random_forest":
                raise ValueError("Unsupported Random Forest state")
            model = cls(**state["parameters"])
            width = state["n_features"]
            importances = np.asarray(state["feature_importances"], dtype=np.float64)
            raw_trees = state["trees"]
            if (
                type(width) is not int
                or width < 1
                or importances.shape != (width,)
                or not np.isfinite(importances).all()
                or (importances < 0).any()
                or not isinstance(raw_trees, list)
                or len(raw_trees) != model.n_estimators
            ):
                raise ValueError("Invalid Random Forest dimensions")
            trees: list[tuple[Node, ...]] = []
            for raw_nodes in raw_trees:
                nodes = tuple(Node(**item) for item in raw_nodes)
                if not nodes or nodes[0].depth != 0:
                    raise ValueError("Invalid tree root in forest")
                for node in nodes:
                    if (
                        node.n_samples < 1
                        or not 0 <= node.spam_count <= node.n_samples
                        or (node.feature is not None and not 0 <= node.feature < width)
                    ):
                        raise ValueError("Invalid node in forest")
                trees.append(nodes)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed Random Forest state") from exc
        model.trees_ = tuple(trees)
        model.feature_importances_ = importances
        model.n_features_in_ = width
        model.classes_ = np.array([0, 1], dtype=np.int64)
        return model
