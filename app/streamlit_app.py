"""Interactive 2-Tab white-box email spam inspector for 6 self-written NumPy models."""

import hashlib
import os
from pathlib import Path
import sys

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from spam_detector.web_service import PredictionService, load_web_config, registry_fingerprint
from ui_components import (
    MODEL_PROFILES,
    highlight_email_html,
    inject_custom_css,
    load_benchmark_records,
    render_diverging_contributions,
    render_threshold_gauge,
)

ROOT = APP_DIR.parent
MODES = {
    "Một mô hình": "single",
    "So sánh mô hình sẵn sàng": "compare",
}
EXAMPLES = {
    "work": (
        "Project meeting",
        "Hi team,\nPlease review the attached budget report and schedule notes before our Monday meeting.\nThanks.",
    ),
    "enron": (
        "Enron meeting report",
        "Please review the attached Enron gas report, contract volumes, and meter readings before the meeting. Thanks.",
    ),
    "offer": (
        "A special offer",
        "Congratulations! Claim your free $5,000 cash prize today. Click here and visit https://example-promo.com now!",
    ),
    "pharma": (
        "Discount online pharmacy",
        "Cheap prescription meds and pills available online! Order viagra and cialis at low prices with fast delivery.",
    ),
    "oov": (
        "",
        "zzzzzz qqqqqq xxxxxx",
    ),
}
SCORE_NAMES = {
    "leaf_fraction": "Tỷ lệ spam tại lá",
    "margin": "Margin (biên quyết định)",
    "probability_uncalibrated": "Xác suất chưa hiệu chuẩn",
    "vote_score": "Điểm bỏ phiếu",
}

st.set_page_config(page_title="Kiểm tra email spam · 6 Mô hình", page_icon=None, layout="wide")


@st.cache_resource(scope="session", show_spinner=False)
def load_service(config: dict, fingerprint: str) -> PredictionService:
    return PredictionService(config)


def reset_result() -> None:
    st.session_state.pop("prediction", None)
    st.session_state.pop("prediction_error", None)


def _current_mode_and_model(service: PredictionService, config: dict) -> tuple[str, str | None]:
    modes = dict(MODES)
    if service.ensemble_available():
        modes["Ensemble (6 mô hình)"] = "ensemble"
    mode_label = st.session_state.get("mode", "Một mô hình")
    mode = modes.get(mode_label, "single")
    ready = service.ready_ids
    fallback = config["default_model"] if config["default_model"] in ready else (ready[0] if ready else None)
    selected = st.session_state.get("selected_model", fallback)
    if selected not in ready:
        selected = fallback
    return mode, selected


def _execute_prediction(service: PredictionService, config: dict, *, quiet_if_empty: bool) -> None:
    subject = st.session_state.get("subject", "")
    body = st.session_state.get("body", "")
    if quiet_if_empty and (not isinstance(body, str) or not body.strip()):
        reset_result()
        return
    reset_result()
    mode, selected = _current_mode_and_model(service, config)
    try:
        st.session_state["prediction"] = service.predict(subject, body, mode, selected)
    except ValueError as exc:
        st.session_state["prediction_error"] = str(exc)
    except Exception:
        st.session_state["prediction_error"] = "Không thể xử lý lần kiểm tra này. Vui lòng thử lại."


def apply_example(name: str, service: PredictionService, config: dict) -> None:
    st.session_state["subject"], st.session_state["body"] = EXAMPLES[name]
    _execute_prediction(service, config, quiet_if_empty=False)


def apply_uploaded_email(raw_text: str, service: PredictionService, config: dict) -> None:
    lines = raw_text.splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        st.session_state["subject"] = lines[0].split(":", 1)[1].strip()
        st.session_state["body"] = "\n".join(lines[1:]).lstrip("\n")
    else:
        st.session_state["subject"] = ""
        st.session_state["body"] = raw_text
    _execute_prediction(service, config, quiet_if_empty=False)


def clear_email() -> None:
    st.session_state["subject"], st.session_state["body"] = "", ""
    reset_result()


def _render_single_model_xray(row: dict, combined_text: str) -> None:
    mid = row["model_id"]
    profile = MODEL_PROFILES.get(mid, {})
    target_text = "Spam (thư rác)" if row["label"] else "Thư thường (ham)"

    if row["warning"]:
        st.info(row["warning"])

    # 1) Decision gauge
    render_threshold_gauge(row)

    # 2) Inline email token X-Ray
    contribs: dict[str, float] = row.get("word_contributions") or {}
    highlighted_html, hit_stats = highlight_email_html(combined_text, contribs)
    st.markdown(
        f"""
        <div class="xray-container">
            <div style="font-size:0.86rem; font-weight:700; color:#0f172a; margin-bottom:0.35rem;">
                Soi trực tiếp từ vựng đóng góp trên bức thư ({row['model_name']})
            </div>
            <div class="xray-legend">
                <span><mark class="tok-spam">+Spam</mark>: <strong>{hit_stats['spam_hits']}</strong> vị trí</span>
                <span><mark class="tok-ham">−Thư thường</mark>: <strong>{hit_stats['ham_hits']}</strong> vị trí</span>
                <span>Khớp <strong>{row['matched_features']}</strong> từ từ điển / <strong>{row['unique_tokens']}</strong> token duy nhất</span>
                <span style="margin-left:auto; color:#64748b;">Di chuột lên từ được tô để xem điểm số</span>
            </div>
            <div class="xray-body">{highlighted_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3) Algorithm-specific mathematical explanation
    with st.expander(f"Vì sao {row['model_name']} đưa ra dự đoán này?", expanded=True):
        st.caption(f"Cơ chế: {profile.get('family', '')} · `{profile.get('short_formula', '')}`")
        if mid == "nb":
            st.write(
                f"Xác suất spam (chưa hiệu chuẩn): **{row['score_value']:.1%}** · "
                f"Từ đóng góp mạnh nhất vào kết luận **{target_text}**:"
            )
            ranked = sorted(
                [{"word": w, "contribution": c} for w, c in contribs.items()],
                key=lambda item: (-item["contribution"] if row["label"] else item["contribution"]),
            )[:8]
            render_diverging_contributions(ranked or row["top_words"], profile.get("contrib_unit", "Log-odds"))
        elif mid == "tree":
            st.write(
                f"Tỷ lệ spam tại lá: **{row['score_value']:.1%}** · "
                f"Nút lá chứa **{row['leaf_training_samples']}** email huấn luyện."
            )
            st.caption("Chuỗi kiểm tra từng từ từ nút gốc xuống nút lá quyết định:")
            st.table([
                {
                    "Bước": i,
                    "Từ kiểm tra": f"\"{item['word']}\"",
                    "Trạng thái trong thư": "Có xuất hiện" if item["present"] else "Không xuất hiện",
                    "Độ dịch P(spam)": f"{item.get('delta', 0.0):+.1%}" if "delta" in item else "—",
                }
                for i, item in enumerate(row["path"], start=1)
            ])
        elif mid == "lr":
            st.write(
                f"Xác suất spam sigmoid σ(z): **{row['score_value']:.1%}** · "
                f"Từ mang trọng số tuyến tính đẩy mạnh nhất về **{target_text}**:"
            )
            render_diverging_contributions(row["top_words"], profile.get("contrib_unit", "Trọng số"))
        elif mid == "svm":
            st.write(
                f"Khoảng cách đại số tới siêu phẳng (Margin): **{row['score_value']:+.3f}** · "
                f"Từ đẩy mạnh nhất về phía biên **{target_text}**:"
            )
            render_diverging_contributions(row["top_words"], profile.get("contrib_unit", "Đóng góp biên"))
        elif mid == "rf":
            votes = row.get("vote_details") or {}
            if "spam_trees" in votes:
                spam_t, total_t = votes["spam_trees"], votes["n_estimators"]
                ham_t = total_t - spam_t
                st.write(
                    f"Xác suất spam trung bình: **{row['score_value']:.1%}** · "
                    f"Biểu quyết rừng cây: **{spam_t}/{total_t} cây chọn Spam** ({ham_t} cây chọn Thư thường)."
                )
            else:
                st.write(f"Xác suất spam trung bình của rừng cây: **{row['score_value']:.1%}**")
            render_diverging_contributions(row["top_words"], profile.get("contrib_unit", "Độ dịch P(spam)"))
        elif mid == "knn":
            nd = row.get("neighbor_details") or {}
            if "spam_neighbors" in nd:
                st.write(
                    f"Tỷ lệ láng giềng Spam (có trọng số Cosine): **{row['score_value']:.1%}** · "
                    f"**{nd['spam_neighbors']}/{nd['k']}** email huấn luyện gần nhất là Spam "
                    f"(độ tương đồng Cosine TB: **{nd['mean_similarity']:.3f}**)."
                )
            else:
                st.write(f"Tỷ lệ láng giềng Spam: **{row['score_value']:.1%}**")
            render_diverging_contributions(row["top_words"], profile.get("contrib_unit", "Trùng khớp láng giềng"))


def render_result(result: dict, combined_text: str) -> None:
    st.subheader("Kết quả phân tích & Giải thích tường minh")
    for error in result["errors"]:
        st.error(error["message"])
    rows = result["results"]
    if not rows:
        return

    if result["ensemble"]:
        final = result["ensemble"]
        if final["label"]:
            st.warning("Ensemble dự đoán: Spam")
        else:
            st.success("Ensemble dự đoán: Thư thường (ham)")
        st.caption(f"Điểm bỏ phiếu: {final['score_value']:.3f} · Không phải xác suất đã hiệu chuẩn.")

    if len(rows) == 1:
        row = rows[0]
        is_spam = bool(row["label"])
        if is_spam:
            st.warning("Mô hình dự đoán: Spam (thư rác)")
        else:
            st.success("Mô hình dự đoán: Thư thường (ham)")
        score_fmt = f"{row['score_value']:+.3f}" if row["score_kind"] == "margin" else f"{row['score_value']:.1%}"
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">{SCORE_NAMES[row['score_kind']]}</div>
                    <div class="kpi-value">{score_fmt}</div>
                    <div class="kpi-sub">{row['model_name']}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Độ phủ từ vựng</div>
                    <div class="kpi-value">{row['matched_features']} / {row['unique_tokens']}</div>
                    <div class="kpi-sub">từ khớp / token duy nhất</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Thời gian suy luận</div>
                    <div class="kpi-value">{row['elapsed_ms']:.1f} ms</div>
                    <div class="kpi-sub">Mã phiên: {result['request_id']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_single_model_xray(row, combined_text)
        return

    # Multi-model comparison view
    spam_count = sum(1 for r in rows if r["label"] == 1)
    total = len(rows)
    ham_count = total - spam_count
    if spam_count == total:
        card_cls, badge_cls, badge_txt = "verdict-spam", "badge-spam", "Đồng thuận tuyệt đối"
        headline = f"Cả {total}/{total} mô hình dự đoán: SPAM (Thư rác)"
    elif spam_count == 0:
        card_cls, badge_cls, badge_txt = "verdict-ham", "badge-ham", "Đồng thuận tuyệt đối"
        headline = f"Cả {total}/{total} mô hình dự đoán: THƯ THƯỜNG (Ham)"
    else:
        card_cls, badge_cls, badge_txt = "verdict-split", "badge-split", "Các mô hình phân hóa"
        headline = f"Kết quả đối sánh: {spam_count}/{total} Spam · {ham_count}/{total} Thư thường"
        st.info("Các mô hình cho kết quả khác nhau. Chọn từng mô hình bên dưới để đối chiếu nguyên nhân.")

    spam_pct = spam_count / total * 100.0
    st.markdown(
        f"""
        <div class="verdict-card {card_cls}">
            <span class="verdict-badge {badge_cls}">{badge_txt}</span>
            <div class="verdict-heading">{headline}</div>
            <div style="height:8px; background:#d1fae5; border-radius:999px; overflow:hidden; margin:0.5rem 0;">
                <div style="width:{spam_pct:.1f}%; height:100%; background:#dc2626;"></div>
            </div>
            <p class="verdict-meta">Mã kiểm tra: {result['request_id']} · Độ dài: {result['characters']:,} ký tự · Điểm số mỗi mô hình có thang đo riêng.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.table([
        {
            "Mô hình": row["model_name"],
            "Họ thuật toán": MODEL_PROFILES.get(row["model_id"], {}).get("family", ""),
            "Kết luận": "⚠ Spam" if row["label"] else "✓ Thư thường",
            "Loại điểm": SCORE_NAMES[row["score_kind"]],
            "Điểm": f"{row['score_value']:+.3f}" if row["score_kind"] == "margin" else f"{row['score_value']:.3f}",
            "Từ khớp": f"{row['matched_features']}/{row['unique_tokens']}",
            "Thời gian (ms)": f"{row['elapsed_ms']:.1f}",
        }
        for row in rows
    ])

    if result["mode"] == "ensemble" and result["ensemble"] is None:
        st.error("Không thể kết luận ensemble vì một mô hình chưa xử lý được email. Không thay đổi trọng số.")

    by_id = {row["model_id"]: row for row in rows}
    default_inspect = "nb" if "nb" in by_id else rows[0]["model_id"]
    current_inspect = st.session_state.get("inspect_compare_model", default_inspect)
    if current_inspect not in by_id:
        current_inspect = default_inspect

    chosen_id = st.radio(
        "Chọn mô hình để soi tô sáng từ vựng & giải thích chi tiết:",
        options=list(by_id.keys()),
        index=list(by_id.keys()).index(current_inspect),
        format_func=lambda k: f"{by_id[k]['model_name']} ({'Spam' if by_id[k]['label'] else 'Ham'})",
        horizontal=True,
        key="inspect_compare_model",
    )
    _render_single_model_xray(by_id[chosen_id], combined_text)


def render_benchmark_tab(config: dict, service: PredictionService) -> None:
    records = load_benchmark_records(config, service.statuses, ROOT)
    st.markdown(
        """
        <div class="kpi-grid" style="grid-template-columns: repeat(4, minmax(0, 1fr));">
            <div class="kpi-card">
                <div class="kpi-label">Dữ liệu Enron (khử trùng)</div>
                <div class="kpi-value">4.993 email</div>
                <div class="kpi-sub">3.531 Ham · 1.462 Spam</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Phân tách chuẩn Weka</div>
                <div class="kpi-value">70% / 30%</div>
                <div class="kpi-sub">3.495 Train · 1.498 Test</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Bộ từ vựng Python</div>
                <div class="kpi-value">1.000 từ χ²</div>
                <div class="kpi-sub">Chỉ học trên tập Train (0 rò rỉ)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Kiểm thử chéo nguồn</div>
                <div class="kpi-value">5.267 email</div>
                <div class="kpi-sub">Bộ SpamAssassin độc lập</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    view = st.radio(
        "Chọn góc nhìn thực nghiệm:",
        options=[
            "Python tự cài đặt (Enron Test & SpamAssassin)",
            "Weka 3.8.7 & Kiểm định giả thuyết 10×10 CV",
            "Hồ sơ công thức & Giới hạn 6 mô hình",
        ],
        horizontal=True,
        key="benchmark_view",
    )

    py_rows = [r for r in records["python"] if r["test"]]
    if view.startswith("Python"):
        if py_rows:
            ordered = sorted(py_rows, key=lambda r: r["test"]["f1_spam"], reverse=True)
            st.subheader("Kết quả 6 mô hình NumPy tự cài đặt trên Enron Test (1.498 email) & SpamAssassin (5.267 email)")
            st.table([
                {
                    "Mô hình": r["name"],
                    "Họ thuật toán": r["family"],
                    "Accuracy (Enron)": f"{r['test']['accuracy']:.2%}",
                    "Precision (Enron)": f"{r['test']['precision_spam']:.3f}",
                    "Recall (Enron)": f"{r['test']['recall_spam']:.3f}",
                    "F1 Spam (Enron)": f"{r['test']['f1_spam']:.3f}",
                    "FP / FN (Enron)": f"{r['test']['fp']} / {r['test']['fn']}",
                    "Accuracy (SpamAssassin)": f"{r['external']['accuracy']:.2%}" if r["external"] else "—",
                    "F1 Spam (SpamAssassin)": f"{r['external']['f1_spam']:.3f}" if r["external"] else "—",
                }
                for r in ordered
            ])
        fig_py = ROOT / "reports/bao-cao/results/figures/compare_6models_python.png"
        fig_loss = ROOT / "reports/bao-cao/results/figures/loss_curves_lr_svm.png"
        c1, c2 = st.columns([1.25, 1])
        if fig_py.is_file():
            c1.image(str(fig_py), caption="Biểu đồ đối sánh 6 mô hình tự cài đặt (Enron Test)")
        if fig_loss.is_file():
            c2.image(str(fig_loss), caption="Đường hội tụ hàm mất mát Logistic Regression & Linear SVM")

    elif view.startswith("Weka"):
        weka = records["weka"]
        if weka and "models" in weka:
            st.subheader("Kết quả 6 mô hình trên Weka 3.8.7 (FilteredClassifier: StringToWordVector → InfoGain 500)")
            order = ["rf", "logistic", "nb", "smo", "j48", "ibk"]
            hyp_f1 = weka.get("hypothesis_10x10_cv", {}).get("F_measure", {}).get("comparisons", {})
            sym_label = {"v": "v (Tốt hơn NB, p < 0,05)", "*": "* (Kém hơn NB, p < 0,05)", "none": "Không khác biệt (p ≥ 0,05)"}
            st.table([
                {
                    "Mô hình Weka": weka["models"][m]["title"],
                    "Training (3495)": f"{weka['models'][m]['training']['accuracy_pct']:.2f}%",
                    "10-fold CV": f"{weka['models'][m]['cv10']['accuracy_pct']:.2f}%",
                    "Supplied Test (1498)": f"{weka['models'][m]['test']['accuracy_pct']:.2f}%",
                    "Precision / Recall (Test)": f"{weka['models'][m]['test']['precision_spam']:.3f} / {weka['models'][m]['test']['recall_spam']:.3f}",
                    "F-Measure (Test)": f"{weka['models'][m]['test']['f_measure_spam']:.3f}",
                    "Kiểm định 10×10 CV (so với NB)": (
                        "Mô hình cơ sở (Base)" if m == "nb"
                        else f"{sym_label.get(hyp_f1[m]['weka_symbol'], '')} · p={hyp_f1[m]['p_two_sided']:.4g}"
                    ),
                }
                for m in order if m in weka["models"]
            ])
            fig_weka = ROOT / "reports/bao-cao/results/figures/compare_6models_weka.png"
            if fig_weka.is_file():
                st.image(str(fig_weka), caption="Đối sánh 6 mô hình trên Weka 3.8.7 (Supplied test set)")
        else:
            st.info("Chưa tìm thấy tệp tổng hợp Weka tại reports/bao-cao/results/weka_6models.json.")

    else:
        st.subheader("Hồ sơ kỹ thuật 6 mô hình & Lưu ý lệch miền dữ liệu")
        cols = st.columns(2)
        for idx, r in enumerate(records["python"]):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{r['name']}** · `{r['family']}`")
                    st.caption(f"Công thức: {r['formula']}")
                    st.caption(f"Đối ứng Weka: `{r['weka_equiv']}`")
                    if r["test"] and r["external"]:
                        st.write(
                            f"- **Test Enron:** F1 `{r['test']['f1_spam']:.2%}`, Precision `{r['test']['precision_spam']:.2%}`, Recall `{r['test']['recall_spam']:.2%}`\n"
                            f"- **SpamAssassin ngoài nguồn:** F1 `{r['external']['f1_spam']:.2%}`, Accuracy `{r['external']['accuracy']:.2%}`"
                        )
        st.warning(
            "Lưu ý học thuật: Các mô hình huấn luyện trên thư nội bộ công ty Enron nên học nhiều từ đặc thù "
            "(như enron, hpl, gas, meter) làm tín hiệu thư hợp lệ. Khi đưa sang nguồn email khác (SpamAssassin), "
            "hiệu quả giảm do lệch miền dữ liệu (domain shift). Không sử dụng bản demo để tự động chặn thư thật."
        )


def main() -> None:
    inject_custom_css()
    try:
        config_path = Path(os.environ.get("SPAM_WEB_CONFIG", str(ROOT / "configs/web.yaml")))
        config = load_web_config(config_path, ROOT)
        fingerprint = registry_fingerprint(config)
        service = load_service(config, fingerprint)
    except Exception:
        st.error("Không đọc được cấu hình web. Vui lòng kiểm tra configs/web.yaml và dependencies.")
        st.stop()

    if st.session_state.get("registry_version") != fingerprint:
        reset_result()
        st.session_state["registry_version"] = fingerprint

    ready = service.ready_ids
    total_models = len(service.statuses)

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-top">
                <span class="hero-eyebrow">KHAI PHÁ DỮ LIỆU · TRƯỜNG ĐẠI HỌC THỦY LỢI · NHÓM 12</span>
                <span class="hero-pill">● {len(ready)}/{total_models} mô hình sẵn sàng</span>
            </div>
            <div class="hero-title">Hệ thống Phát hiện & Giải thích Tường minh Email Spam</div>
            <p class="hero-sub">
                Đối sánh trực quan 6 mô hình tự cài đặt bằng NumPy (Naive Bayes, Decision Tree, Logistic Regression,
                Linear SVM, Random Forest, k-NN) · Tự động tô sáng từ đóng góp trực tiếp trên nội dung thư.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar controls & live registry status
    modes = dict(MODES)
    if service.ensemble_available():
        modes["Ensemble (6 mô hình)"] = "ensemble"

    with st.sidebar:
        st.subheader("Điều khiển phân tích")
        mode_label = st.radio(
            "Cách kiểm tra",
            list(modes),
            key="mode",
            on_change=_execute_prediction,
            kwargs={"service": service, "config": config, "quiet_if_empty": True},
        )
        mode = modes[mode_label]

        selected = config["default_model"] if config["default_model"] in ready else (ready[0] if ready else None)
        if mode == "single" and ready:
            current_sel = st.session_state.get("selected_model", selected)
            sel_idx = ready.index(current_sel) if current_sel in ready else ready.index(selected)
            selected = st.selectbox(
                "Mô hình phân tích",
                ready,
                index=sel_idx,
                format_func=lambda key: service.statuses[key]["name"],
                key="selected_model",
                on_change=_execute_prediction,
                kwargs={"service": service, "config": config, "quiet_if_empty": True},
            )
            prof = MODEL_PROFILES.get(selected, {})
            st.caption(f"**Họ:** {prof.get('family', '')}\n\n`{prof.get('short_formula', '')}`")
        elif not service.ensemble_available():
            st.caption("Chế độ **So sánh** chạy đồng thời tất cả mô hình sẵn sàng để đối chiếu sự đồng thuận.")

        st.divider()
        st.subheader("Trạng thái các mô hình")
        for mid, status in service.statuses.items():
            label = {
                "ready": "Sẵn sàng",
                "not_configured": "Chưa bàn giao",
                "load_error": "Không tải được release",
            }[status["status"]]
            st.text(f"{status['name']}\n{label}")
        st.divider()
        st.caption("Quyền riêng tư: Nội dung email chỉ xử lý trong bộ nhớ phiên hiện tại, không ghi ra tệp log.")

    if not ready:
        st.error("Chưa có mô hình sẵn sàng. Kiểm tra đường dẫn và checksum release trong cấu hình.")

    tab_inspect, tab_bench = st.tabs([
        "🔍 Kiểm tra & Giải thích tường minh",
        "📊 Thực nghiệm & Hồ sơ 6 mô hình",
    ])

    with tab_inspect:
        left, right = st.columns([1.05, 1.15], gap="large")
        with left:
            st.subheader("1. Chọn mẫu thử 1-Click hoặc Soạn email")
            st.caption("Bấm vào bất kỳ kịch bản mẫu nào để nạp thư và phân tích ngay lập tức:")
            r1a, r1b, r1c = st.columns(3)
            r1a.button(
                "📋 Công việc",
                on_click=apply_example,
                args=("work", service, config),
                key="example_work",
                width="stretch",
            )
            r1b.button(
                "⚡ Báo cáo Enron",
                on_click=apply_example,
                args=("enron", service, config),
                key="example_enron",
                width="stretch",
            )
            r1c.button(
                "🎁 Trúng thưởng",
                on_click=apply_example,
                args=("offer", service, config),
                key="example_offer",
                width="stretch",
            )
            r2a, r2b = st.columns(2)
            r2a.button(
                "💊 Quảng cáo thuốc (Spam)",
                on_click=apply_example,
                args=("pharma", service, config),
                key="example_pharma",
                width="stretch",
            )
            r2b.button(
                "❓ Ngoài từ điển (OOV)",
                on_click=apply_example,
                args=("oov", service, config),
                key="example_oov",
                width="stretch",
            )

            with st.expander("📎 Tải nội dung từ tệp (.txt / .eml)", expanded=False):
                uploaded = st.file_uploader(
                    "Chọn tệp văn bản tiếng Anh",
                    type=["txt", "eml"],
                    key="uploaded_email_file",
                )
                if uploaded is not None:
                    decoded = uploaded.getvalue().decode("utf-8", errors="replace")
                    st.button(
                        "Nạp tệp vào khung soạn & Kiểm tra ngay",
                        on_click=apply_uploaded_email,
                        args=(decoded, service, config),
                        key="apply_upload_btn",
                        width="stretch",
                    )

            with st.form("email_form"):
                subject = st.text_input(
                    "Subject (tiêu đề – không bắt buộc)",
                    key="subject",
                    placeholder="Ví dụ: Project budget meeting / Claim your free prize...",
                )
                body = st.text_area(
                    "Nội dung email tiếng Anh",
                    key="body",
                    height=220,
                    placeholder="Dán toàn bộ bức thư hoặc nhập nội dung email tiếng Anh tại đây…",
                )
                cur_chars = len(f"Subject: {subject.strip()}\n{body}" if subject.strip() else body) if body else 0
                st.caption(f"Độ dài hiện tại: **{cur_chars:,}** / {config['max_characters']:,} ký tự tối đa.")
                submitted = st.form_submit_button(
                    "Kiểm tra email",
                    type="primary",
                    disabled=not ready,
                    width="stretch",
                )

            st.button("Xóa nội dung", key="clear", on_click=clear_email, width="stretch")

            if submitted:
                reset_result()
                try:
                    with st.spinner("Đang phân tích và trích xuất giải thích…"):
                        st.session_state["prediction"] = service.predict(subject, body, mode, selected)
                except ValueError as exc:
                    st.session_state["prediction_error"] = str(exc)
                except Exception:
                    st.session_state["prediction_error"] = "Không thể xử lý lần kiểm tra này. Vui lòng thử lại."

            if "prediction" in st.session_state and body.strip():
                live_combined = f"Subject: {subject.strip()}\n{body}" if subject.strip() else body
                live_fp = hashlib.sha256(live_combined.encode()).hexdigest()
                if live_fp != st.session_state["prediction"]["input_fingerprint"]:
                    st.markdown(
                        '<div class="draft-notice">✏️ Nội dung trong ô nhập vừa thay đổi so với lần phân tích gần nhất. '
                        'Bấm <strong>Kiểm tra email</strong> để cập nhật kết quả.</div>',
                        unsafe_allow_html=True,
                    )

        with right:
            if "prediction_error" in st.session_state:
                st.error(st.session_state["prediction_error"])
            if "prediction" in st.session_state:
                pred_subj = st.session_state.get("subject", "")
                pred_body = st.session_state.get("body", "")
                rendered_text = f"Subject: {pred_subj.strip()}\n{pred_body}" if pred_subj.strip() else pred_body
                render_result(st.session_state["prediction"], rendered_text)
            elif "prediction_error" not in st.session_state:
                st.subheader("2. Quy trình giải thích 3 tầng")
                with st.container(border=True):
                    st.markdown("**Tầng 1 · Kết luận & Thước đo ngưỡng quyết định**")
                    st.caption("Hiển thị nhãn dự đoán, xác suất / điểm biên Margin so với ngưỡng, hoặc tỷ lệ đồng thuận của cả 6 mô hình.")
                    st.markdown("**Tầng 2 · Tô sáng từ vựng trực tiếp trên bức thư (Token X-Ray)**")
                    st.caption("Tô màu đỏ cam cho các từ đẩy về Spam và xanh ngọc cho các từ đẩy về Thư thường ngay trong câu văn gốc.")
                    st.markdown("**Tầng 3 · Cơ chế toán học riêng của từng mô hình**")
                    st.caption("Biểu đồ trọng số log-odds / siêu phẳng, chuỗi nút rẽ nhánh của Cây quyết định, 50 cây Random Forest và 5 láng giềng k-NN.")
                st.info("👈 Bấm một trong **5 nút Ví dụ mẫu** ở cột trái để trải nghiệm ngay chỉ với 1 cú nhấp chuột!")

    with tab_bench:
        render_benchmark_tab(config, service)

    st.divider()
    st.caption("Nhóm 12 – Lớp 65CNTT: Nguyễn Quốc Doanh · Nguyễn Thái Dương · Lê Hữu Hiệu · Thân Đức Minh")


main()
