"""Reproducible Weka 3.8.7 benchmark & 10x10 CV Paired T-Test runner for all 6 models."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import arff
import numpy as np
from scipy import stats

from .data import write_json

DEFAULT_WEKA_JAR = Path(r"C:\Program Files\Weka-3-8-7\weka.jar")

WEKA_CLASSIFIER_SPECS = {
    "nb": "weka.classifiers.bayes.NaiveBayesMultinomial",
    "j48": "weka.classifiers.trees.J48 -- -C 0.25 -M 2",
    "logistic": "weka.classifiers.functions.Logistic -- -R 1.0 -M 100",
    "smo": (
        "weka.classifiers.functions.SMO -- -C 1.0 -L 0.001 -P 1.0E-12 -N 0 -V -1 -W 1 "
        '-K "weka.classifiers.functions.supportVector.PolyKernel -E 1.0 -C 250007"'
    ),
    "rf": "weka.classifiers.trees.RandomForest -- -P 100 -I 100 -num-slots 1 -K 0 -M 1.0 -V 0.001 -S 1",
    "ibk": (
        "weka.classifiers.lazy.IBk -- -K 5 -W 0 -I "
        '-A "weka.core.neighboursearch.LinearNNSearch -A \\"weka.core.EuclideanDistance -R first-last\\""'
    ),
}

WEKA_TITLES = {
    "nb": "Naive Bayes Multinomial",
    "j48": "J48 (C4.5)",
    "logistic": "Logistic Regression",
    "smo": "SMO (Linear SVM)",
    "rf": "Random Forest",
    "ibk": "IBk (k-NN, k=5)",
}

JAVA_HELPER_SOURCE = r"""
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import javax.swing.DefaultListModel;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.meta.FilteredClassifier;
import weka.core.Utils;
import weka.experiment.ClassifierSplitEvaluator;
import weka.experiment.CrossValidationResultProducer;
import weka.experiment.Experiment;
import weka.experiment.InstancesResultListener;
import weka.experiment.PairedCorrectedTTester;

public class WekaHelper {
    public static void main(String[] args) throws Exception {
        String mode = args[0];
        if ("eval".equals(mode)) {
            String configPath = args[1];
            String evalKind = args[2];
            String trainPath = args[3];
            String extraPath = args[4];
            String outPath = args[5];

            String spec = Files.readString(Path.of(configPath), StandardCharsets.UTF_8).trim();
            String[] split = Utils.splitOptions(spec);
            List<String> opts = new ArrayList<>();
            if ("train".equals(evalKind)) {
                opts.addAll(List.of("-t", trainPath, "-no-cv", "-o"));
            } else if ("cv".equals(evalKind)) {
                opts.addAll(List.of("-t", trainPath, "-x", "10", "-s", "1", "-o"));
            } else if ("test".equals(evalKind)) {
                opts.addAll(List.of("-t", trainPath, "-T", extraPath, "-o"));
            } else {
                throw new IllegalArgumentException("Unknown evalKind: " + evalKind);
            }
            opts.addAll(Arrays.asList(Arrays.copyOfRange(split, 1, split.length)));

            ByteArrayOutputStream buffer = new ByteArrayOutputStream();
            PrintStream oldOut = System.out;
            try (PrintStream ps = new PrintStream(buffer, true, StandardCharsets.UTF_8)) {
                System.setOut(ps);
                AbstractClassifier.runClassifier(new FilteredClassifier(), opts.toArray(new String[0]));
            } finally {
                System.setOut(oldOut);
            }
            String rendered = buffer.toString(StandardCharsets.UTF_8);
            if (!rendered.contains("Correctly Classified Instances")) {
                throw new IllegalStateException("Weka evaluation produced no summary output");
            }
            Files.writeString(Path.of(outPath), rendered, StandardCharsets.UTF_8);
        } else if ("exp".equals(mode)) {
            String configPath = args[1];
            String trainPath = args[2];
            String outArff = args[3];

            String spec = Files.readString(Path.of(configPath), StandardCharsets.UTF_8).trim();
            String[] split = Utils.splitOptions(spec);
            FilteredClassifier fc = new FilteredClassifier();
            fc.setOptions(Arrays.copyOfRange(split, 1, split.length));

            ClassifierSplitEvaluator cse = new ClassifierSplitEvaluator();
            cse.setClassifier(fc);
            // 0-based class index: 0 = ham, 1 = spam (matches GUI classForIRStatistics = 1 / CLI -C 2)
            cse.setClassForIRStatistics(1);

            CrossValidationResultProducer cvrp = new CrossValidationResultProducer();
            cvrp.setNumFolds(10);
            cvrp.setSplitEvaluator(cse);

            InstancesResultListener irl = new InstancesResultListener();
            File outFile = new File(outArff);
            irl.setOutputFile(outFile);

            Experiment exp = new Experiment();
            exp.setResultListener(irl);
            exp.setResultProducer(cvrp);
            exp.setRunLower(1);
            exp.setRunUpper(10);
            DefaultListModel<File> ds = new DefaultListModel<>();
            ds.addElement(new File(trainPath));
            exp.setDatasets(ds);
            exp.setUsePropertyIterator(false);

            exp.initialize();
            exp.runExperiment();
            exp.postProcess();
            if (!outFile.isFile() || outFile.length() < 1024) {
                throw new IllegalStateException("Experiment failed to write valid ARFF: " + outArff);
            }
        } else if ("ttest".equals(mode)) {
            String expArff = args[1];
            String colOneBased = args[2];
            String outTxt = args[3];

            String[] tArgs = new String[] {
                "-t", expArff,
                "-G", "4,5,6",
                "-D", "1",
                "-R", "2",
                "-S", "0.05",
                "-c", colOneBased,
                "-V",
                "-result-matrix",
                "weka.experiment.ResultMatrixPlainText -mean-prec 2 -stddev-prec 2 -col-name-width 0 "
                    + "-row-name-width 25 -mean-width 0 -stddev-width 0 -sig-width 0 -count-width 5 "
                    + "-show-stddev -print-col-names -print-row-names -enum-col-names"
            };
            ByteArrayOutputStream buffer = new ByteArrayOutputStream();
            PrintStream oldOut = System.out;
            try (PrintStream ps = new PrintStream(buffer, true, StandardCharsets.UTF_8)) {
                System.setOut(ps);
                PairedCorrectedTTester.main(tArgs);
            } finally {
                System.setOut(oldOut);
            }
            Files.writeString(Path.of(outTxt), buffer.toString(StandardCharsets.UTF_8), StandardCharsets.UTF_8);
        }
    }
}
"""


def build_filtered_config(base_nb_config: str, classifier_tail: str) -> str:
    marker = "-W weka.classifiers.bayes.NaiveBayesMultinomial"
    if marker not in base_nb_config:
        raise ValueError("Expected NaiveBayesMultinomial marker in base Weka config")
    return base_nb_config.strip().replace(marker, f"-W {classifier_tail}")


def parse_weka_eval_text(text: str) -> dict[str, Any]:
    """Extract evaluation summary, spam class metrics, and confusion matrix from Weka GUI or CLI output."""
    headers = (
        "=== Summary ===",
        "=== Error on test data ===",
        "=== Stratified cross-validation ===",
        "=== Error on training data ===",
    )
    idx = max(text.rfind(h) for h in headers)
    if idx < 0:
        raise ValueError("No Weka evaluation summary block found")
    tail = text[idx:]

    def _float(pattern: str) -> float:
        m = re.search(pattern, tail)
        if not m:
            raise ValueError(f"Missing Weka field matching {pattern}")
        return float(m.group(1))

    m_corr = re.search(r"Correctly Classified Instances\s+(\d+)\s+([0-9.]+)\s*%", tail)
    m_inc = re.search(r"Incorrectly Classified Instances\s+(\d+)\s+([0-9.]+)\s*%", tail)
    m_tot = re.search(r"Total Number of Instances\s+(\d+)", tail)
    if not (m_corr and m_inc and m_tot):
        raise ValueError("Incomplete Weka summary counts")

    spam_line = re.search(
        r"^\s*([0-9.?]+)\s+([0-9.?]+)\s+([0-9.?]+)\s+([0-9.?]+)\s+([0-9.?]+)\s+([0-9.?-]+)\s+([0-9.?]+)\s+([0-9.?]+)\s+spam\s*$",
        tail,
        flags=re.MULTILINE,
    )
    if not spam_line:
        raise ValueError("Missing spam row in Detailed Accuracy By Class")

    cm = re.search(
        r"^\s*(\d+)\s+(\d+)\s*\|\s*a\s*=\s*ham\s*$\s*^\s*(\d+)\s+(\d+)\s*\|\s*b\s*=\s*spam",
        tail,
        flags=re.MULTILINE,
    )
    if not cm:
        raise ValueError("Missing Weka confusion matrix")

    def _num(val: str) -> float:
        return float("nan") if val == "?" else float(val)

    return {
        "n_samples": int(m_tot.group(1)),
        "correct": int(m_corr.group(1)),
        "accuracy_pct": float(m_corr.group(2)),
        "incorrect": int(m_inc.group(1)),
        "incorrect_pct": float(m_inc.group(2)),
        "kappa": _float(r"Kappa statistic\s+([0-9.-]+)"),
        "mae": _float(r"Mean absolute error\s+([0-9.]+)"),
        "rmse": _float(r"Root mean squared error\s+([0-9.]+)"),
        "rae_pct": _float(r"Relative absolute error\s+([0-9.]+)\s*%"),
        "rrse_pct": _float(r"Root relative squared error\s+([0-9.]+)\s*%"),
        "tp_rate_spam": _num(spam_line.group(1)),
        "fp_rate_spam": _num(spam_line.group(2)),
        "precision_spam": _num(spam_line.group(3)),
        "recall_spam": _num(spam_line.group(4)),
        "f_measure_spam": _num(spam_line.group(5)),
        "mcc_spam": _num(spam_line.group(6)),
        "roc_area_spam": _num(spam_line.group(7)),
        "prc_area_spam": _num(spam_line.group(8)),
        "tn": int(cm.group(1)),
        "fp": int(cm.group(2)),
        "fn": int(cm.group(3)),
        "tp": int(cm.group(4)),
    }


def corrected_paired_ttest(base_scores: np.ndarray, other_scores: np.ndarray, test_train_ratio: float = 1.0 / 9.0) -> dict[str, Any]:
    """Nadeau & Bengio (2003) variance-corrected paired t-test matching Weka's PairedCorrectedTTester."""
    base = np.asarray(base_scores, dtype=np.float64)
    other = np.asarray(other_scores, dtype=np.float64)
    if base.shape != other.shape or base.ndim != 1 or len(base) < 2:
        raise ValueError("Paired score vectors must be 1-D with identical length >= 2")
    diffs = other - base
    k = len(diffs)
    mean_diff = float(np.mean(diffs))
    var_diff = float(np.var(diffs, ddof=1))
    if var_diff <= 1e-18:
        t_stat, p_val = 0.0, 1.0
    else:
        denom = math.sqrt((1.0 / k + test_train_ratio) * var_diff)
        t_stat = mean_diff / denom
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
    sig = "none"
    if p_val < 0.05:
        sig = "v" if mean_diff > 0 else "*"
    return {
        "base_mean": float(np.mean(base)),
        "base_std": float(np.std(base, ddof=1)),
        "other_mean": float(np.mean(other)),
        "other_std": float(np.std(other, ddof=1)),
        "mean_diff": mean_diff,
        "t_stat": float(t_stat),
        "p_two_sided": p_val,
        "weka_symbol": sig,
    }


def merge_experiment_arffs(arff_paths: list[Path], output_path: Path) -> dict[str, int]:
    """Merge per-classifier Weka InstancesResultListener ARFF files into one multi-scheme ARFF."""
    loaded = [arff.loads(p.read_text(encoding="utf-8")) for p in arff_paths]
    base = loaded[0]
    attr_names = [name for name, _ in base["attributes"]]
    merged_rows = []
    scheme_opts: list[str] = []
    version_ids: list[str] = []
    opt_idx = attr_names.index("Key_Scheme_options")
    ver_idx = attr_names.index("Key_Scheme_version_ID")

    for doc in loaded:
        if [n for n, _ in doc["attributes"]] != attr_names:
            raise ValueError("Incompatible experiment ARFF schemas")
        for row in doc["data"]:
            opt_val = str(row[opt_idx])
            ver_val = str(row[ver_idx])
            if opt_val not in scheme_opts:
                scheme_opts.append(opt_val)
            if ver_val not in version_ids:
                version_ids.append(ver_val)
            merged_rows.append(row)

    new_attrs = list(base["attributes"])
    new_attrs[opt_idx] = ("Key_Scheme_options", scheme_opts)
    new_attrs[ver_idx] = ("Key_Scheme_version_ID", version_ids)
    merged_doc = {
        "relation": base["relation"],
        "attributes": new_attrs,
        "data": merged_rows,
    }
    output_path.write_text(arff.dumps(merged_doc), encoding="utf-8")
    return {name: i + 1 for i, name in enumerate(attr_names)}


def _plot_weka_comparison(path: Path, summary: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["nb", "j48", "logistic", "smo", "rf", "ibk"]
    labels = [WEKA_TITLES[m] for m in order]
    metric_specs = [
        ("accuracy_pct", "Accuracy", "#4c72b0", 0.01),
        ("precision_spam", "Precision (spam)", "#55a868", 1.0),
        ("recall_spam", "Recall (spam)", "#dd8452", 1.0),
        ("f_measure_spam", "F-Measure (spam)", "#c44e52", 1.0),
    ]
    x = np.arange(len(order))
    width = 0.19
    fig, axis = plt.subplots(figsize=(9.4, 4.5), layout="constrained")
    for idx, (key, label, color, scale) in enumerate(metric_specs):
        values = [summary["models"][m]["test"][key] * scale for m in order]
        offset = (idx - 1.5) * width
        bars = axis.bar(x + offset, values, width=width, label=label, color=color)
        for bar, val in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.2f}",
                      ha="center", va="bottom", fontsize=7)
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=12)
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel("Giá trị độ đo")
    axis.set_title("So sánh 6 mô hình trên Weka 3.8.7 (Supplied test set – 1498 email)")
    axis.legend(ncol=4, loc="upper center", frameon=False, fontsize=8.5)
    axis.grid(axis="y", alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _compile_java_helper(work_dir: Path, weka_jar: Path) -> Path:
    src = work_dir / "WekaHelper.java"
    src.write_text(JAVA_HELPER_SOURCE, encoding="utf-8")
    subprocess.run(
        ["javac", "-encoding", "UTF-8", "-cp", str(weka_jar), str(src)],
        check=True,
        capture_output=True,
        text=True,
    )
    return work_dir


def _run_java_helper(class_dir: Path, weka_jar: Path, args: list[str], cwd: Path) -> None:
    classpath = f"{class_dir};{weka_jar}"
    cmd = [
        "java",
        "--add-opens", "java.base/java.lang=ALL-UNNAMED",
        "--add-opens", "java.base/java.io=ALL-UNNAMED",
        "-Xmx2g",
        "-cp", classpath,
        "WekaHelper",
        *args,
    ]
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WekaHelper failed ({args[:3]}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")


def run_weka_six_model_benchmark(
    weka_dir: str | Path,
    report_results_dir: str | Path,
    weka_jar: str | Path = DEFAULT_WEKA_JAR,
    new_models: tuple[str, ...] = ("logistic", "smo", "rf", "ibk"),
) -> dict[str, Any]:
    weka_root = Path(weka_dir).resolve()
    results_dir = weka_root / "results"
    data_dir = weka_root / "data"
    train_arff = data_dir / "train.arff"
    test_arff = data_dir / "test.arff"
    jar_path = Path(weka_jar).resolve()
    if not jar_path.is_file():
        raise FileNotFoundError(f"weka.jar not found at {jar_path}")

    base_nb_cfg = (results_dir / "config_nb.txt").read_text(encoding="utf-8").strip()
    for m in new_models:
        cfg_text = build_filtered_config(base_nb_cfg, WEKA_CLASSIFIER_SPECS[m])
        (results_dir / f"config_{m}.txt").write_text(cfg_text, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        class_dir = _compile_java_helper(tmp_dir, jar_path)

        # 1) Run Use training set, 10-fold CV, and Supplied test set (reusing valid completed outputs)
        eval_jobs = []
        for m in new_models:
            cfg = str(results_dir / f"config_{m}.txt")
            specs = (
                ("train", train_arff, results_dir / f"{m}_training.txt"),
                ("cv", train_arff, results_dir / f"{m}_cv.txt"),
                ("test", test_arff, results_dir / f"{m}_test.txt"),
            )
            for kind, extra, out_file in specs:
                if not out_file.is_file() or out_file.stat().st_size < 500:
                    eval_jobs.append(["eval", cfg, kind, str(train_arff), str(extra), str(out_file)])

        if eval_jobs:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_run_java_helper, class_dir, jar_path, job_args, tmp_dir) for job_args in eval_jobs]
                for fut in as_completed(futs):
                    fut.result()

        # 2) Run 10x10 CV Experimenter for each of the 4 new models in parallel
        def _run_exp_one(model_key: str) -> None:
            out_arff = results_dir / f"experiment_{model_key}.arff"
            if out_arff.is_file() and out_arff.stat().st_size > 50_000:
                return
            model_cwd = tmp_dir / f"exp_{model_key}"
            model_cwd.mkdir(parents=True, exist_ok=True)
            cfg = str(results_dir / f"config_{model_key}.txt")
            _run_java_helper(class_dir, jar_path, ["exp", cfg, str(train_arff), str(out_arff)], model_cwd)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_run_exp_one, m) for m in new_models]
            for fut in as_completed(futs):
                fut.result()

        # 3) Merge all 6 experiment_*.arff files & run Weka PairedCorrectedTTester
        all_order = ["nb", "j48", "logistic", "smo", "rf", "ibk"]
        merged_arff = results_dir / "experiment_6models.arff"
        col_map = merge_experiment_arffs([results_dir / f"experiment_{m}.arff" for m in all_order], merged_arff)

        metric_cols = {
            "fmeasure": "F_measure",
            "accuracy": "Percent_correct",
            "precision": "IR_precision",
            "recall": "IR_recall",
            "roc": "Area_under_ROC",
        }
        for short_name, attr_name in metric_cols.items():
            _run_java_helper(
                class_dir,
                jar_path,
                ["ttest", str(merged_arff), str(col_map[attr_name]), str(results_dir / f"exp_6models_{short_name}.txt")],
                tmp_dir,
            )

    # 4) Parse all 6 models' Explorer evaluations + 10x10 CV paired t-tests
    models_summary: dict[str, Any] = {}
    for m in ["nb", "j48", "logistic", "smo", "rf", "ibk"]:
        models_summary[m] = {
            "title": WEKA_TITLES[m],
            "training": parse_weka_eval_text((results_dir / f"{m}_training.txt").read_text(encoding="utf-8")),
            "cv10": parse_weka_eval_text((results_dir / f"{m}_cv.txt").read_text(encoding="utf-8")),
            "test": parse_weka_eval_text((results_dir / f"{m}_test.txt").read_text(encoding="utf-8")),
        }

    per_model_exp = {}
    for m in ["nb", "j48", "logistic", "smo", "rf", "ibk"]:
        doc = arff.loads((results_dir / f"experiment_{m}.arff").read_text(encoding="utf-8"))
        names = [n for n, _ in doc["attributes"]]
        r_idx, f_idx = names.index("Key_Run"), names.index("Key_Fold")
        rows_sorted = sorted(doc["data"], key=lambda r: (int(r[r_idx]), int(r[f_idx])))
        per_model_exp[m] = {
            attr: np.array([float(r[names.index(attr)]) for r in rows_sorted], dtype=np.float64)
            for attr in ("F_measure", "Percent_correct", "IR_precision", "IR_recall", "Area_under_ROC")
        }

    hypothesis_tests: dict[str, Any] = {}
    for attr in ("F_measure", "Percent_correct", "IR_precision", "IR_recall", "Area_under_ROC"):
        base_vec = per_model_exp["nb"][attr]
        hypothesis_tests[attr] = {
            "nb": {"mean": float(np.mean(base_vec)), "std": float(np.std(base_vec, ddof=1))},
            "comparisons": {
                other: corrected_paired_ttest(base_vec, per_model_exp[other][attr])
                for other in ("j48", "logistic", "smo", "rf", "ibk")
            },
        }

    report_out = Path(report_results_dir).resolve()
    full_summary = {"models": models_summary, "hypothesis_10x10_cv": hypothesis_tests}
    write_json(report_out / "weka_6models.json", full_summary)
    _plot_weka_comparison(report_out / "figures" / "compare_6models_weka.png", full_summary)
    return full_summary
