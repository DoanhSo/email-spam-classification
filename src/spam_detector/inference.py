"""Text prediction using an immutable, checksummed Decision Tree release."""

import json
from pathlib import Path
from typing import Sequence

from .artifacts import load_tree_bundle
from .data import sha256
from .features import BinaryTextFeatures
from .preprocessing import PREPROCESSING_VERSION, preprocess


class TextPredictor:
    def __init__(self, release_dir: str | Path):
        root = Path(release_dir)
        manifest = json.loads((root / "release.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or manifest.get("preprocessing_version") != PREPROCESSING_VERSION:
            raise ValueError("Unsupported release/preprocessing version")
        for name in ("tree.json", "features.json"):
            if sha256(root / name) != manifest["checksums"][name]:
                raise ValueError(f"Release checksum mismatch: {name}")
        self.bundle = load_tree_bundle(root / "tree.json")
        self.features = BinaryTextFeatures.load(root / "features.json")
        if self.bundle.feature_names != tuple(self.features.get_feature_names()):
            raise ValueError("Release model and feature order do not match")
        self.manifest = manifest

    def predict_texts(self, texts: Sequence[str]) -> list[dict]:
        if isinstance(texts, str) or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Supply a sequence of nonempty email strings")
        X = self.features.transform(texts)
        labels, probabilities = self.bundle.model.predict(X), self.bundle.model.predict_proba(X)
        vocabulary = set(self.features.get_feature_names())
        results = []
        for text, row, label, prob in zip(texts, X, labels, probabilities):
            tokens = set(preprocess(text).split())
            matched = sorted(tokens & vocabulary)
            word_contribs: dict[str, float] = {w: 0.0 for w in matched}
            # Follow the fitted tree and capture exact spam-rate shift at each split node.
            index, conditions = 0, []
            while self.bundle.model.nodes_[index].feature is not None:
                node = self.bundle.model.nodes_[index]
                present = bool(row[node.feature])
                word_name = self.bundle.feature_names[node.feature]
                next_index = node.right if present else node.left
                child = self.bundle.model.nodes_[next_index]
                delta = (child.spam_count / child.n_samples) - (node.spam_count / node.n_samples)
                conditions.append({
                    "word": word_name,
                    "present": present,
                    "delta": float(delta),
                })
                if present:
                    word_contribs[word_name] = float(delta)
                index = next_index
            leaf = self.bundle.model.nodes_[index]
            results.append({
                "label": int(label), "class_name": "spam" if label else "ham",
                "spam_fraction": float(prob[1]), "score_kind": "uncalibrated_leaf_fraction",
                "matched_features": len(matched), "unique_tokens": len(tokens),
                "selected_feature_coverage": len(matched) / len(tokens) if tokens else 0.0,
                "warning": "No selected vocabulary matches; prediction uses learned absence branches" if not matched else None,
                "path": conditions, "leaf_training_samples": leaf.n_samples,
                "word_contributions": word_contribs,
            })
        return results


def load_predictor(release_dir: str | Path) -> TextPredictor:
    return TextPredictor(release_dir)
