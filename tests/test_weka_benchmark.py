from pathlib import Path

import arff
import numpy as np
import pytest

from spam_detector.weka_benchmark import (
    build_filtered_config,
    corrected_paired_ttest,
    parse_weka_eval_text,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parse_existing_weka_nb_and_j48_outputs():
    nb_test = parse_weka_eval_text((ROOT / "reports/weka/results/nb_test.txt").read_text(encoding="utf-8"))
    assert nb_test["n_samples"] == 1498
    assert nb_test["correct"] == 1394
    assert nb_test["accuracy_pct"] == pytest.approx(93.0574)
    assert (nb_test["tn"], nb_test["fp"], nb_test["fn"], nb_test["tp"]) == (1009, 60, 44, 385)
    assert nb_test["f_measure_spam"] == pytest.approx(0.881)

    j48_test = parse_weka_eval_text((ROOT / "reports/weka/results/j48_test.txt").read_text(encoding="utf-8"))
    assert j48_test["correct"] == 1376
    assert (j48_test["tn"], j48_test["fp"], j48_test["fn"], j48_test["tp"]) == (979, 90, 32, 397)


def test_corrected_paired_ttest_matches_recorded_nb_vs_j48():
    nb_doc = arff.loads((ROOT / "reports/weka/results/experiment_nb.arff").read_text(encoding="utf-8"))
    j48_doc = arff.loads((ROOT / "reports/weka/results/experiment_j48.arff").read_text(encoding="utf-8"))
    names = [n for n, _ in nb_doc["attributes"]]
    r_i, f_i = names.index("Key_Run"), names.index("Key_Fold")
    nb_rows = sorted(nb_doc["data"], key=lambda r: (int(r[r_i]), int(r[f_i])))
    j48_rows = sorted(j48_doc["data"], key=lambda r: (int(r[r_i]), int(r[f_i])))

    fm_idx = names.index("F_measure")
    pr_idx = names.index("IR_precision")
    fm = corrected_paired_ttest(
        np.array([float(r[fm_idx]) for r in nb_rows]),
        np.array([float(r[fm_idx]) for r in j48_rows]),
    )
    pr = corrected_paired_ttest(
        np.array([float(r[pr_idx]) for r in nb_rows]),
        np.array([float(r[pr_idx]) for r in j48_rows]),
    )
    assert fm["p_two_sided"] == pytest.approx(0.072, abs=0.002)
    assert fm["weka_symbol"] == "none"
    assert pr["p_two_sided"] == pytest.approx(0.037, abs=0.002)
    assert pr["weka_symbol"] == "*"


def test_build_filtered_config_replaces_classifier():
    base = (ROOT / "reports/weka/results/config_nb.txt").read_text(encoding="utf-8")
    out = build_filtered_config(base, "weka.classifiers.trees.RandomForest -- -I 100")
    assert "NaiveBayesMultinomial" not in out
    assert out.endswith("-W weka.classifiers.trees.RandomForest -- -I 100")
