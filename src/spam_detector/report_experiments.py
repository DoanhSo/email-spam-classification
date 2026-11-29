"""Python experiments for the report: 6 NumPy models trained on Weka's 70/30 split, tested on test and SpamAssassin."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .artifacts import save_tree_bundle
from .data import clean_csv, sha256, write_json
from .features import BinaryTextFeatures
from .model_releases import save_model_release
from .models import (
    DecisionTreeClassifier,
    KNNClassifier,
    LinearSVMClassifier,
    LogisticRegressionClassifier,
    MultinomialNaiveBayes,
    RandomForestClassifier,
)
from .nb_release import save_nb_release
from .preprocessing import PREPROCESSING_VERSION
from .tree_workflow import classification_metrics
from .weka_io import read_text_arff

TREE_PARAMETERS = {"max_depth": 15, "min_samples_split": 10, "min_samples_leaf": 1}
LR_PARAMETERS = {"lr": 1.0, "epochs": 600, "reg_lambda": 1e-3, "tol": 1e-7}
SVM_PARAMETERS = {"lr": 0.2, "epochs": 700, "reg_lambda": 1e-3}
RF_PARAMETERS = {
    "n_estimators": 50,
    "max_depth": 18,
    "min_samples_split": 4,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "seed": 42,
}
KNN_PARAMETERS = {"k": 5, "metric": "cosine", "weights": "distance"}

MODEL_TITLES = {
    "nb": "Naive Bayes",
    "tree": "Cây quyết định",
    "lr": "Logistic Regression",
    "svm": "Linear SVM",
    "rf": "Random Forest",
    "knn": "k-NN (k=5)",
}


def _save_tree_release(root: Path, model: DecisionTreeClassifier, features: BinaryTextFeatures, metadata: dict) -> None:
    save_tree_bundle(root / "tree.json", model, features.get_feature_names(), metadata)
    features.save(root / "features.json")
    write_json(root / "release.json", {
        "format_version": 1, "preprocessing_version": PREPROCESSING_VERSION, "selected": metadata,
        "checksums": {name: sha256(root / name) for name in ("tree.json", "features.json")},
    })


def _write_release_metrics(release_dir: Path, model_results: dict) -> None:
    write_json(release_dir / "metrics.test.json", {"split": "test", "metrics": model_results["test"]})
    write_json(release_dir / "metrics.external_test.json", {"split": "external", "metrics": model_results["external"]})


def _confusion_figure(path: Path, metrics: dict, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, axis = plt.subplots(figsize=(4.2, 3.6), layout="constrained")
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["ham", "spam"], yticklabels=["ham", "spam"],
             xlabel="Lớp dự đoán", ylabel="Lớp thực tế", title=title)
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max() / 2 else "black")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _top_words_figure(path: Path, model: MultinomialNaiveBayes, names: list[str], n: int = 20) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_eff = min(n, len(names))
    half = max(1, n_eff // 2)
    log_odds = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    spam, ham = np.argsort(-log_odds)[:half], np.argsort(log_odds)[:half]
    order = np.concatenate([ham[::-1], spam[::-1]])
    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    axis.barh([names[i] for i in order], log_odds[order], color=["#4c72b0" if log_odds[i] < 0 else "#c44e52" for i in order])
    axis.set(xlabel="log P(w|spam) − log P(w|ham)", title="Các từ đặc trưng nhất của mỗi lớp (Naive Bayes)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _loss_curves_figure(path: Path, lr_model: LogisticRegressionClassifier, svm_model: LinearSVMClassifier) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
    axes[0].plot(lr_model.loss_history_, color="#2b5c8f", linewidth=1.8)
    axes[0].set(title="Logistic Regression (Cross-Entropy + L2)", xlabel="Bước lặp", ylabel="Hàm mất mát")
    axes[0].grid(alpha=0.3)

    axes[1].plot(svm_model.loss_history_, color="#b84a39", linewidth=1.5)
    axes[1].set(title="Linear SVM (Hinge Loss + L2)", xlabel="Bước lặp", ylabel="Hàm mục tiêu")
    axes[1].grid(alpha=0.3)

    fig.savefig(path, dpi=160)
    plt.close(fig)


def _comparison_figure(path: Path, results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["nb", "tree", "lr", "svm", "rf", "knn"]
    labels = [MODEL_TITLES[k] for k in order]
    metric_specs = [
        ("accuracy", "Accuracy", "#4c72b0"),
        ("precision_spam", "Precision (spam)", "#55a868"),
        ("recall_spam", "Recall (spam)", "#dd8452"),
        ("f1_spam", "F-Measure (spam)", "#c44e52"),
    ]
    x = np.arange(len(order))
    width = 0.19
    fig, axis = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    for idx, (key, label, color) in enumerate(metric_specs):
        values = [results[m]["test"][key] for m in order]
        offset = (idx - 1.5) * width
        bars = axis.bar(x + offset, values, width=width, label=label, color=color)
        for bar, val in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.2f}",
                      ha="center", va="bottom", fontsize=7)
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=12)
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel("Giá trị độ đo")
    axis.set_title("So sánh 6 mô hình tự cài đặt bằng Python trên tập kiểm thử Enron (30%)")
    axis.legend(ncol=4, loc="upper center", frameon=False, fontsize=8.5)
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_report_experiments(train_arff, test_arff, external_csv, output_dir, artifacts_dir, k: int = 1000) -> dict:
    train, test = read_text_arff(train_arff), read_text_arff(test_arff)
    external, _ = clean_csv(external_csv, "spamassassin")
    splits = {"test": test, "external": external}
    texts, labels = [r["text"] for r in train], np.array([r["label"] for r in train])
    features = BinaryTextFeatures(k=k, min_df=2).fit(texts, labels)
    X_train = features.transform(texts)
    X_splits = {split: features.transform([r["text"] for r in rows]) for split, rows in splits.items()}
    y_splits = {split: [r["label"] for r in rows] for split, rows in splits.items()}

    builders = {
        "nb": lambda: MultinomialNaiveBayes(alpha=1.0),
        "tree": lambda: DecisionTreeClassifier(**TREE_PARAMETERS),
        "lr": lambda: LogisticRegressionClassifier(**LR_PARAMETERS),
        "svm": lambda: LinearSVMClassifier(**SVM_PARAMETERS),
        "rf": lambda: RandomForestClassifier(**RF_PARAMETERS),
        "knn": lambda: KNNClassifier(**KNN_PARAMETERS),
    }

    models = {}
    timings = {}
    for name, build in builders.items():
        t0 = perf_counter()
        models[name] = build().fit(X_train, labels)
        timings[name] = {"fit_seconds": round(perf_counter() - t0, 4)}

    output, artifacts = Path(output_dir), Path(artifacts_dir)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    results: dict = {}
    for name, model in models.items():
        results[name] = {}
        for split, X_eval in X_splits.items():
            t0 = perf_counter()
            prediction = model.predict(X_eval)
            timings[name][f"predict_{split}_seconds"] = round(perf_counter() - t0, 4)
            metrics = classification_metrics(y_splits[split], prediction)
            results[name][split] = metrics
            _confusion_figure(output / "figures" / f"confusion_{name}_{split}.png", metrics,
                              f"{MODEL_TITLES[name]} – {split}")

    _top_words_figure(output / "figures" / "top_words_nb.png", models["nb"], features.get_feature_names())
    _loss_curves_figure(output / "figures" / "loss_curves_lr_svm.png", models["lr"], models["svm"])
    _comparison_figure(output / "figures" / "compare_6models_python.png", results)

    metadata = {
        "train_rows": len(train),
        "test_rows": len(test),
        "external_rows": len(external),
        "k": len(features.get_feature_names()),
        "train_sha256": sha256(train_arff),
        "test_sha256": sha256(test_arff),
    }
    nb_dir = artifacts / "nb-weka7030-v1"
    tree_dir = artifacts / "tree-weka7030-v1"
    save_nb_release(nb_dir, models["nb"], features, {**metadata, "alpha": 1.0})
    _write_release_metrics(nb_dir, results["nb"])
    _save_tree_release(tree_dir, models["tree"], features,
                       {**metadata, "model": "self_written_binary_tree", "parameters": TREE_PARAMETERS})
    _write_release_metrics(tree_dir, results["tree"])

    extra_specs = {
        "lr": LR_PARAMETERS,
        "svm": SVM_PARAMETERS,
        "rf": RF_PARAMETERS,
        "knn": KNN_PARAMETERS,
    }
    for adapter, params in extra_specs.items():
        rel_dir = artifacts / f"{adapter}-weka7030-v1"
        save_model_release(rel_dir, adapter, models[adapter], features, {**metadata, "parameters": params})
        _write_release_metrics(rel_dir, results[adapter])

    write_json(output / "results.json", results)
    write_json(output / "timings.json", timings)
    return json.loads(json.dumps(results))
