import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("bs4")
from spam_detector.inference import TextPredictor
from spam_detector.model_releases import ModelTextPredictor
from spam_detector.web_service import MODEL_IDS, PredictionService, load_web_config, registry_fingerprint

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_web_config(ROOT / "configs/web.yaml", ROOT)


def test_service_matches_existing_predictors_across_six_models(config):
    service = PredictionService(config)
    assert service.ready_ids == list(MODEL_IDS)
    assert not service.ensemble_available()

    subject, body = "Budget", "Please review the attached Enron report."
    combined = f"Subject: {subject}\n{body}"
    expected_tree = TextPredictor(ROOT / "artifacts/tree-weka7030-v1").predict_texts([combined])[0]
    result = service.predict(subject, body, model_id="tree")
    assert result["results"][0]["label"] == expected_tree["label"]
    assert result["results"][0]["score_value"] == expected_tree["spam_fraction"]
    assert result["results"][0]["path"] == expected_tree["path"]
    assert "body" not in result and "subject" not in result

    for adapter in ("lr", "svm", "rf", "knn"):
        expected = ModelTextPredictor(ROOT / f"artifacts/{adapter}-weka7030-v1", expected_adapter=adapter).predict_texts([combined])[0]
        row = service.predict(subject, body, model_id=adapter)["results"][0]
        assert row["label"] == expected["label"]
        assert row["score_kind"] == expected["score_kind"]
        assert row["score_value"] == pytest.approx(expected["score_value"])
        assert isinstance(row["word_contributions"], dict) and row["word_contributions"]


@pytest.mark.parametrize("body", ["", " \n\t", None, 1])
def test_empty_or_invalid_body(config, body):
    with pytest.raises(ValueError):
        PredictionService(config).predict("", body)


def test_combined_length_and_subject_rules(config):
    config["max_characters"] = 20
    service = PredictionService(config)
    assert service.prepare_email("", "Subject: a\nbody") == "Subject: a\nbody"
    assert service.prepare_email(" a ", "body") == "Subject: a\nbody"
    with pytest.raises(ValueError, match="giới hạn"):
        service.predict("long subject", "01234567890123456789")


def test_model_missing_load_error_and_ensemble_gate(config):
    for key in MODEL_IDS:
        config["models"][key]["release"] = str(ROOT / "missing-release")
    config["models"]["lr"]["release"] = None
    service = PredictionService(config)
    assert service.statuses["tree"]["status"] == "load_error"
    assert service.statuses["nb"]["status"] == "load_error"
    assert service.statuses["lr"]["status"] == "not_configured"
    for mode in ("single", "compare", "ensemble", "invalid"):
        with pytest.raises(ValueError):
            service.predict("", "hello email", mode)


def test_compare_returns_all_six_ready_models_and_oov_warning(config):
    result = PredictionService(config).predict("", "zzzzzzqqqqqq", mode="compare")
    assert [row["model_id"] for row in result["results"]] == list(MODEL_IDS)
    assert all(row["warning"] and row["matched_features"] == 0 for row in result["results"])


def test_runtime_error_and_malformed_prediction_are_contained(config):
    class Broken:
        def predict_texts(self, texts):
            raise RuntimeError("private email content")
    result = PredictionService(config, loader=lambda spec: Broken()).predict("", "hello")
    assert not result["results"] and len(result["errors"]) == 1
    assert "private" not in json.dumps(result)
    class BadScore:
        def predict_texts(self, texts):
            return [{"label": 1, "spam_fraction": float("nan")}]
    assert PredictionService(config, loader=lambda spec: BadScore()).predict("", "hello")["errors"]


def test_ensemble_tie_missing_release_and_partial_failure(config):
    for spec in config["models"].values():
        spec["release"] = config["models"]["tree"]["release"]
    class Fake:
        def __init__(self, adapter): self.adapter = adapter
        def predict_texts(self, texts):
            return [{"label": int(self.adapter in ("tree", "nb", "rf")), "spam_fraction": 0.75,
                     "score_kind": "margin" if self.adapter == "svm" else "probability_uncalibrated",
                     "score_value": -1.0 if self.adapter == "svm" else 0.75}]
    service = PredictionService(config, loader=lambda spec: Fake(spec["adapter"]))
    w = 1.0 / len(service.ready_ids)
    config["ensemble"] = {"weight_source": "validation_f1",
                          "weights": {key: w for key in service.ready_ids},
                          "release_fingerprints": {key: status["fingerprint"] for key, status in service.statuses.items()}}
    assert service.ensemble_available()
    result = service.predict("", "example", "ensemble")
    assert result["ensemble"]["score_value"] == pytest.approx(0.5)
    assert result["ensemble"]["label"] == 1
    original = service.predictors["nb"]
    service.predictors["nb"] = None
    broken = service.predict("", "example", "ensemble")
    assert broken["ensemble"] is None and len(broken["errors"]) == 1
    service.predictors["nb"] = original
    config["ensemble"]["release_fingerprints"]["nb"] = "wrong"
    assert not service.ensemble_available()
    with pytest.raises(ValueError): service.predict("", "example", "ensemble")


def test_cache_fingerprint_changes_for_changed_artifact_bytes(config, tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    config["models"]["lr"]["release"] = str(root)
    before = registry_fingerprint(config)
    (root / "model.json").write_text("changed")
    assert registry_fingerprint(config) != before


def test_invalid_config_and_session_isolation(config, tmp_path):
    path = tmp_path / "web.yaml"
    path.write_text("max_characters: true")
    with pytest.raises(ValueError): load_web_config(path, ROOT)
    first, second = PredictionService(config), PredictionService(copy.deepcopy(config))
    output = first.predict("", "Enron report")
    assert not hasattr(first, "last_input") and not hasattr(second, "last_input")
    assert second.predict("", "Enron report")["results"][0]["label"] == output["results"][0]["label"]


def _nb_service(tmp_path):
    from nb_fixture import make_nb_config
    return PredictionService(load_web_config(make_nb_config(tmp_path), ROOT))


def test_nb_service_matches_predictor(tmp_path):
    from spam_detector.nb_release import NBTextPredictor

    service = _nb_service(tmp_path)
    assert service.ready_ids == ["tree", "nb"]
    expected = NBTextPredictor(tmp_path / "nb-release").predict_texts(["Subject: Offer\nwin free money"])[0]
    row = service.predict("Offer", "win free money", model_id="nb")["results"][0]
    assert row["label"] == expected["label"] == 1
    assert row["score_kind"] == "probability_uncalibrated"
    assert row["score_value"] == expected["score_value"]
    assert row["top_words"] == expected["top_words"]


def test_nb_unpredictable_when_no_vocabulary(tmp_path):
    with pytest.raises(ValueError, match="Không dự đoán được"):
        _nb_service(tmp_path).predict("", "zzzz qqqq", model_id="nb")
