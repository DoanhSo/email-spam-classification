from pathlib import Path
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

from ui_components import highlight_email_html


def app():
    return AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=20).run()


def submit(at, body):
    at.text_area(key="body").set_value(body)
    return at.button(key="FormSubmitter:email_form-Kiểm tra email").click().run()


def test_highlight_email_html_escapes_xss_and_marks_special_tokens():
    raw = 'Hello <script>alert("xss")</script> claim $500 at https://spam.example/x free money!'
    contribs = {"specialmoney": 0.8, "specialurl": 1.2, "free": 1.5, "hello": -0.4}
    rendered, stats = highlight_email_html(raw, contribs)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert 'class="tok-spam"' in rendered and 'class="tok-ham"' in rendered
    assert stats["spam_hits"] == 3 and stats["ham_hits"] == 1


def test_initial_app_has_all_six_models_ready_and_clean_state():
    at = app()
    assert not at.exception
    assert "prediction" not in at.session_state
    sidebar_text = " ".join(t.value for t in at.sidebar.text)
    assert sidebar_text.count("Sẵn sàng") == 6
    assert len(at.radio(key="mode").options) == 2
    assert len(at.tabs) == 2


def test_unconfigured_models_clearly_marked(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from nb_fixture import make_nb_config

    monkeypatch.setenv("SPAM_WEB_CONFIG", str(make_nb_config(tmp_path)))
    at = app()
    assert not at.exception
    assert "Chưa bàn giao" in " ".join(t.value for t in at.sidebar.text)


def test_submit_explain_and_clear():
    at = app()
    submit(at, "Please review the Enron report.")
    assert not at.exception
    assert at.session_state["prediction"]["results"][0]["label"] == 0
    assert not at.get("doc_string")
    assert any("ham" in t.value for t in at.success)
    assert at.session_state["prediction"]["results"][0]["model_id"] == "nb"
    assert any("Xác suất spam" in t.value for t in at.markdown)
    at.button(key="clear").click().run()
    assert at.text_area(key="body").value == ""
    assert "prediction" not in at.session_state


def test_new_invalid_submit_clears_old_result():
    at = app()
    submit(at, "Enron meeting")
    assert "prediction" in at.session_state
    submit(at, " ")
    assert not at.exception
    assert "prediction" not in at.session_state
    assert any("Vui lòng nhập" in e.value for e in at.error)


def test_one_click_examples_and_instant_mode_and_model_switching():
    at = app()
    # 1-click example populates AND runs prediction immediately
    at.button(key="example_work").click().run()
    assert not at.exception
    assert at.text_input(key="subject").value == "Project meeting"
    assert "prediction" in at.session_state
    first_req = at.session_state["prediction"]["request_id"]

    # Typing unsent draft does NOT overwrite last analyzed result until submitted
    at.text_area(key="body").set_value("New unsent body").run()
    assert at.session_state["prediction"]["request_id"] == first_req

    # Switching to Compare mode automatically re-runs across all 6 models
    at.radio(key="mode").set_value("So sánh mô hình sẵn sàng").run()
    assert not at.exception
    assert at.session_state["prediction"]["mode"] == "compare"
    assert [row["model_id"] for row in at.session_state["prediction"]["results"]] == [
        "tree", "nb", "lr", "svm", "rf", "knn"
    ]

    # Switching back to Single mode and picking SVM updates immediately
    at.radio(key="mode").set_value("Một mô hình").run()
    at.selectbox(key="selected_model").set_value("svm").run()
    assert not at.exception
    assert at.session_state["prediction"]["results"][0]["model_id"] == "svm"

    # 1-click OOV example on Naive Bayes surfaces clear "Không dự đoán được" error
    at.selectbox(key="selected_model").set_value("nb").run()
    at.button(key="example_oov").click().run()
    assert not at.exception
    assert "prediction" not in at.session_state
    assert any("Không dự đoán được" in e.value for e in at.error)


def test_bad_config_is_actionable(monkeypatch, tmp_path):
    monkeypatch.setenv("SPAM_WEB_CONFIG", str(tmp_path / "missing.yaml"))
    at = app()
    assert not at.exception
    assert any("Không đọc được cấu hình" in e.value for e in at.error)


def test_nb_default_shows_contributing_words(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from nb_fixture import make_nb_config

    monkeypatch.setenv("SPAM_WEB_CONFIG", str(make_nb_config(tmp_path)))
    at = app()
    submit(at, "win free money now")
    assert not at.exception
    assert at.session_state["prediction"]["results"][0]["model_id"] == "nb"
    assert any("Từ đóng góp" in str(t.value) for t in at.markdown)
