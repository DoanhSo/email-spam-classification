"""Checksummed release bundles and text predictor for LR, Linear SVM, Random Forest, and k-NN."""

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .data import sha256, write_json
from .features import BinaryTextFeatures
from .models import (
    KNNClassifier,
    LinearSVMClassifier,
    LogisticRegressionClassifier,
    RandomForestClassifier,
)
from .preprocessing import PREPROCESSING_VERSION, preprocess

ADAPTER_CLASSES = {
    "lr": LogisticRegressionClassifier,
    "svm": LinearSVMClassifier,
    "rf": RandomForestClassifier,
    "knn": KNNClassifier,
}


def save_model_release(
    release_dir: str | Path,
    adapter: str,
    model: Any,
    features: BinaryTextFeatures,
    metadata: dict[str, Any] | None = None,
) -> None:
    if adapter not in ADAPTER_CLASSES or not isinstance(model, ADAPTER_CLASSES[adapter]):
        raise ValueError(f"Unsupported adapter/model pair: {adapter}")
    root = Path(release_dir)
    root.mkdir(parents=True, exist_ok=True)
    names = features.get_feature_names()
    if getattr(model, "n_features_in_", None) != len(names):
        raise ValueError("Model and feature vocabulary sizes differ")

    if adapter == "knn":
        np.savez_compressed(root / "memory.npz", X_train=model.X_train_, y_train=model.y_train_)
        state = model.to_dict(include_memory=False)
        tracked_files = ("model.json", "memory.npz", "features.json")
    else:
        state = model.to_dict()
        tracked_files = ("model.json", "features.json")

    write_json(
        root / "model.json",
        {"bundle_version": 1, "adapter": adapter, "feature_names": names, "model": state},
    )
    features.save(root / "features.json")
    write_json(
        root / "release.json",
        {
            "format_version": 1,
            "preprocessing_version": PREPROCESSING_VERSION,
            "model": f"self_written_{adapter}",
            "adapter": adapter,
            "metadata": metadata or {},
            "checksums": {name: sha256(root / name) for name in tracked_files},
        },
    )


class ModelTextPredictor:
    def __init__(self, release_dir: str | Path, expected_adapter: str | None = None):
        root = Path(release_dir)
        manifest = json.loads((root / "release.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or manifest.get("preprocessing_version") != PREPROCESSING_VERSION:
            raise ValueError("Unsupported release/preprocessing version")
        adapter = manifest.get("adapter")
        if adapter not in ADAPTER_CLASSES or (expected_adapter and adapter != expected_adapter):
            raise ValueError("Unexpected release adapter")

        checksums = manifest.get("checksums", {})
        required = ("model.json", "memory.npz", "features.json") if adapter == "knn" else ("model.json", "features.json")
        for name in required:
            if name not in checksums or sha256(root / name) != checksums[name]:
                raise ValueError(f"Release checksum mismatch: {name}")

        bundle = json.loads((root / "model.json").read_text(encoding="utf-8"))
        if bundle.get("bundle_version") != 1 or bundle.get("adapter") != adapter:
            raise ValueError("Invalid model bundle")

        cls = ADAPTER_CLASSES[adapter]
        if adapter == "knn":
            with np.load(root / "memory.npz") as archive:
                self.model = cls.from_dict(bundle["model"], X_train=archive["X_train"], y_train=archive["y_train"])
        else:
            self.model = cls.from_dict(bundle["model"])

        self.adapter = adapter
        self.features = BinaryTextFeatures.load(root / "features.json")
        self.feature_names = self.features.get_feature_names()
        if bundle.get("feature_names") != self.feature_names:
            raise ValueError("Release model and feature order do not match")
        self.manifest = manifest

    def predict_texts(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        if isinstance(texts, str) or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Supply a sequence of nonempty email strings")
        X = self.features.transform(texts)
        if self.adapter == "svm":
            scores = self.model.decision_function(X)
            labels = (scores > 0.0).astype(int)
            score_kind = "margin"
        else:
            scores = self.model.predict_proba(X)[:, 1]
            labels = (scores > 0.5).astype(int)
            score_kind = "probability_uncalibrated"

        vocabulary = set(self.feature_names)
        results = []
        for text, row, label, score in zip(texts, X, labels, scores):
            tokens = set(preprocess(text).split())
            matched = len(tokens & vocabulary)
            label_int = int(label)
            n_present = max(1, int(np.count_nonzero(row)))
            all_contribs = self.model.explain(row, self.feature_names, n=n_present, label=label_int)
            entry: dict[str, Any] = {
                "label": label_int,
                "class_name": "spam" if label_int else "ham",
                "score_kind": score_kind,
                "score_value": float(score),
                "matched_features": matched,
                "unique_tokens": len(tokens),
                "top_words": [
                    {"word": w, "contribution": c}
                    for w, c in all_contribs[:8]
                ],
                "word_contributions": {w: c for w, c in all_contribs},
                "warning": "No vocabulary word matches; prediction uses learned default" if not matched else None,
            }
            if self.adapter == "rf":
                entry["vote_details"] = self.model.vote_details(row)
            elif self.adapter == "knn":
                entry["neighbor_details"] = self.model.neighbor_details(row)
            results.append(entry)
        return results
