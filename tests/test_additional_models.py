"""Unit tests for self-written Logistic Regression, Linear SVM, Random Forest, and k-NN."""

import numpy as np
import pytest

from spam_detector.models import (
    KNNClassifier,
    LinearSVMClassifier,
    LogisticRegressionClassifier,
    RandomForestClassifier,
)
from spam_detector.models.base import NotFittedError

# Toy binary email-word dataset: columns = ["free", "money", "prize", "meeting", "report", "schedule"]
X_TOY = np.array([
    [1, 1, 1, 0, 0, 0],  # spam
    [1, 1, 0, 0, 0, 0],  # spam
    [1, 0, 1, 0, 0, 0],  # spam
    [0, 1, 1, 0, 0, 0],  # spam
    [0, 0, 0, 1, 1, 1],  # ham
    [0, 0, 0, 1, 1, 0],  # ham
    [0, 0, 0, 1, 0, 1],  # ham
    [0, 0, 0, 0, 1, 1],  # ham
], dtype=np.uint8)
Y_TOY = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
NAMES = ["free", "money", "prize", "meeting", "report", "schedule"]


@pytest.mark.parametrize("cls", [
    LogisticRegressionClassifier,
    LinearSVMClassifier,
    RandomForestClassifier,
    KNNClassifier,
])
def test_unfitted_and_invalid_inputs_rejected(cls):
    model = cls()
    with pytest.raises(NotFittedError):
        model.predict(X_TOY)
    with pytest.raises(ValueError):
        model.fit(np.ones((4, 2), dtype=np.uint8), [1, 1, 1, 1])  # single class
    fitted = cls().fit(X_TOY, Y_TOY)
    with pytest.raises(ValueError):
        fitted.predict(np.ones((2, 3), dtype=np.uint8))  # wrong feature count


def test_logistic_regression_convergence_serialization_and_explain():
    model = LogisticRegressionClassifier(lr=1.0, epochs=400, reg_lambda=1e-3).fit(X_TOY, Y_TOY)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert np.all(np.diff(model.loss_history_) <= 1e-12)
    preds = model.predict(X_TOY)
    proba = model.predict_proba(X_TOY)
    assert np.array_equal(preds, Y_TOY)
    assert proba.shape == (8, 2) and np.allclose(proba.sum(axis=1), 1.0)

    # Exact zero logit + zero bias tie prefers ham (0)
    zero_tie = LogisticRegressionClassifier.from_dict({
        "format_version": 1, "model_type": "logistic_regression",
        "parameters": model.get_params(), "n_features": 2,
        "weights": [1.0, -1.0], "bias": 0.0, "loss_history": [0.693],
    })
    assert zero_tie.predict([[1, 1]])[0] == 0

    restored = LogisticRegressionClassifier.from_dict(model.to_dict())
    assert np.allclose(restored.predict_proba(X_TOY), proba)
    top_spam = model.explain(X_TOY[0], NAMES, n=3, label=1)
    assert len(top_spam) == 3 and all(w in ("free", "money", "prize") and c > 0 for w, c in top_spam)


def test_linear_svm_margins_serialization_and_explain():
    model = LinearSVMClassifier(lr=0.25, epochs=500, reg_lambda=1e-3).fit(X_TOY, Y_TOY)
    assert min(model.loss_history_) < model.loss_history_[0]
    margins = model.decision_function(X_TOY)
    preds = model.predict(X_TOY)
    assert np.array_equal(preds, Y_TOY)
    assert np.all(margins[:4] > 0) and np.all(margins[4:] < 0)

    restored = LinearSVMClassifier.from_dict(model.to_dict())
    assert np.allclose(restored.decision_function(X_TOY), margins)
    top_ham = model.explain(X_TOY[4], NAMES, n=3, label=0)
    assert len(top_ham) == 3 and all(w in ("meeting", "report", "schedule") and c < 0 for w, c in top_ham)


def test_random_forest_determinism_votes_and_serialization():
    rf1 = RandomForestClassifier(n_estimators=25, max_depth=6, min_samples_split=2, seed=7).fit(X_TOY, Y_TOY)
    rf2 = RandomForestClassifier(n_estimators=25, max_depth=6, min_samples_split=2, seed=7).fit(X_TOY, Y_TOY)
    assert np.allclose(rf1.predict_proba(X_TOY), rf2.predict_proba(X_TOY))
    assert np.array_equal(rf1.predict(X_TOY), Y_TOY)
    assert np.isclose(rf1.feature_importances_.sum(), 1.0)

    votes = rf1.vote_details(X_TOY[0])
    assert votes["n_estimators"] == 25 and votes["spam_trees"] > 12
    explained = rf1.explain(X_TOY[0], NAMES, n=3, label=1)
    assert explained and explained[0][0] in ("free", "money", "prize")

    restored = RandomForestClassifier.from_dict(rf1.to_dict())
    assert np.allclose(restored.predict_proba(X_TOY), rf1.predict_proba(X_TOY))


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_knn_metrics_zero_vector_fallback_and_serialization(metric):
    knn = KNNClassifier(k=3, metric=metric, weights="distance").fit(X_TOY, Y_TOY)
    proba = knn.predict_proba(X_TOY)
    assert proba.shape == (8, 2) and np.allclose(proba.sum(axis=1), 1.0)
    assert np.array_equal(knn.predict(X_TOY), Y_TOY)

    # Zero vector (OOV email) must not produce NaN; cosine falls back to class prior (0.5 -> ham)
    oov = np.zeros((1, 6), dtype=np.uint8)
    oov_proba = knn.predict_proba(oov)
    assert np.isfinite(oov_proba).all()
    if metric == "cosine":
        assert np.allclose(oov_proba, [[0.5, 0.5]])
        assert knn.predict(oov)[0] == 0

    details = knn.neighbor_details(X_TOY[0])
    assert details["k"] == 3 and details["spam_neighbors"] == 3
    explained = knn.explain(X_TOY[0], NAMES, n=2, label=1)
    assert len(explained) == 2 and all(c > 0 for _, c in explained)

    restored = KNNClassifier.from_dict(knn.to_dict())
    assert np.allclose(restored.predict_proba(X_TOY), proba)
