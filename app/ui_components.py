"""Reusable crisp UI components, safe inline token highlighter, and visual explainers."""

import html
import json
from pathlib import Path
import re
from typing import Any

import streamlit as st

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "nb": {
        "family": "Xác suất (Generative)",
        "short_formula": "log P(c) + ∑ f_w · log P(w | c) (Laplace α = 1.0)",
        "threshold_note": "Ngưỡng quyết định: P(spam | email) > 50,0% → Spam",
        "contrib_unit": "Log-odds đóng góp",
        "weka_equiv": "bayes.NaiveBayesMultinomial",
    },
    "tree": {
        "family": "Quy nạp luật (CART Gini)",
        "short_formula": "Phân nhánh nhị phân cực tiểu hóa tạp chất Gini (sâu tối đa 15)",
        "threshold_note": "Ngưỡng quyết định: Tỷ lệ spam tại nút lá > 50,0% → Spam",
        "contrib_unit": "Độ dịch tỷ lệ spam qua nút",
        "weka_equiv": "trees.J48 (C4.5)",
    },
    "lr": {
        "family": "Phân biệt tuyến tính (L2)",
        "short_formula": "σ(wᵀx + b) tối ưu Binary Cross-Entropy + λ‖w‖²",
        "threshold_note": "Ngưỡng quyết định: Xác suất σ(z) > 50,0% (logit z > 0) → Spam",
        "contrib_unit": "Trọng số logit (x_j · w_j)",
        "weka_equiv": "functions.Logistic (R = 1.0)",
    },
    "svm": {
        "family": "Siêu phẳng lề cực đại",
        "short_formula": "Biên f(x) = wᵀx + b tối ưu Hinge Loss + λ‖w‖²",
        "threshold_note": "Ngưỡng quyết định: Điểm biên Margin > 0,000 → Spam (≤ 0 → Ham)",
        "contrib_unit": "Đóng góp biên (x_j · w_j)",
        "weka_equiv": "functions.SMO (PolyKernel E = 1)",
    },
    "rf": {
        "family": "Tổ hợp Rừng ngẫu nhiên",
        "short_formula": "Trung bình xác suất 50 cây CART Bootstrap + không gian con √D",
        "threshold_note": "Ngưỡng quyết định: Xác suất trung bình 50 cây > 50,0% → Spam",
        "contrib_unit": "Độ dịch P(spam) trung bình",
        "weka_equiv": "trees.RandomForest (100 cây)",
    },
    "knn": {
        "family": "Dựa trên mẫu nhớ (Lazy)",
        "short_formula": "Bỏ phiếu trọng số độ tương đồng Cosine trên k = 5 email gần nhất",
        "threshold_note": "Ngưỡng quyết định: Tỷ lệ láng giềng có trọng số > 50,0% → Spam",
        "contrib_unit": "Độ trùng khớp láng giềng",
        "weka_equiv": "lazy.IBk (k = 5, khoảng cách)",
    },
}

TOKEN_PATTERN = re.compile(
    r"(?i)(?:https?://|www\.)\S+"
    r"|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"
    r"|[$£€]\s*\d[\d,.]*"
    r"|\d+(?:[,.]\d+)*"
    r"|[a-z]{2,}"
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
            border: 1px solid #cbd5e1;
            border-left: 5px solid #0f766e;
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .hero-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-eyebrow {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #0f766e;
        }
        .hero-pill {
            background: #ccfbf1;
            color: #115e59;
            border: 1px solid #99f6e4;
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            margin: 0.25rem 0 0.2rem 0;
            line-height: 1.25;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #475569;
            margin: 0;
        }
        .verdict-card {
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .verdict-spam {
            background: #fef2f2;
            border: 1px solid #fecaca;
            border-left: 6px solid #dc2626;
        }
        .verdict-ham {
            background: #ecfdf5;
            border: 1px solid #a7f3d0;
            border-left: 6px solid #059669;
        }
        .verdict-split {
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-left: 6px solid #d97706;
        }
        .verdict-badge {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            margin-bottom: 0.35rem;
        }
        .badge-spam { background: #dc2626; color: #ffffff; }
        .badge-ham { background: #059669; color: #ffffff; }
        .badge-split { background: #d97706; color: #ffffff; }
        .verdict-heading {
            font-size: 1.28rem;
            font-weight: 800;
            color: #0f172a;
            margin: 0 0 0.2rem 0;
        }
        .verdict-meta {
            font-size: 0.84rem;
            color: #475569;
            font-variant-numeric: tabular-nums;
            margin: 0;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.6rem;
            margin-bottom: 0.9rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 0.15rem;
        }
        .kpi-value {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0f172a;
            font-variant-numeric: tabular-nums;
        }
        .kpi-sub {
            font-size: 0.75rem;
            color: #64748b;
            margin-top: 0.1rem;
        }
        .gauge-wrap {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.9rem;
        }
        .gauge-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            color: #334155;
            font-weight: 600;
            margin-bottom: 0.4rem;
            font-variant-numeric: tabular-nums;
        }
        .gauge-track {
            position: relative;
            height: 12px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
        }
        .gauge-midline {
            position: absolute;
            left: 50%;
            top: 0;
            bottom: 0;
            width: 2px;
            background: #0f172a;
            z-index: 3;
        }
        .xray-container {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.9rem;
        }
        .xray-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            font-size: 0.79rem;
            color: #475569;
            padding-bottom: 0.6rem;
            margin-bottom: 0.65rem;
            border-bottom: 1px solid #f1f5f9;
            font-variant-numeric: tabular-nums;
        }
        .xray-body {
            white-space: pre-wrap;
            word-break: break-word;
            font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 0.93rem;
            line-height: 1.8;
            color: #1e293b;
            max-height: 280px;
            overflow-y: auto;
        }
        mark.tok-spam {
            background: #fee2e2;
            color: #991b1b;
            border-bottom: 2px solid #ef4444;
            border-radius: 4px;
            padding: 1px 4px;
            font-weight: 600;
            cursor: help;
        }
        mark.tok-ham {
            background: #d1fae5;
            color: #065f46;
            border-bottom: 2px solid #10b981;
            border-radius: 4px;
            padding: 1px 4px;
            font-weight: 600;
            cursor: help;
        }
        span.tok-neutral {
            background: #f1f5f9;
            color: #334155;
            border-bottom: 1px dashed #94a3b8;
            border-radius: 4px;
            padding: 1px 4px;
            cursor: help;
        }
        .contrib-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .contrib-row {
            display: grid;
            grid-template-columns: 110px 1fr 78px;
            align-items: center;
            gap: 0.6rem;
            padding: 0.26rem 0;
            font-size: 0.84rem;
            border-bottom: 1px dashed #f1f5f9;
        }
        .contrib-row:last-child { border-bottom: none; }
        .contrib-word {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-weight: 600;
            color: #0f172a;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .contrib-bar-dual {
            display: grid;
            grid-template-columns: 1fr 1fr;
            height: 10px;
            background: #f8fafc;
            border-radius: 4px;
            overflow: hidden;
            border: 1px solid #e2e8f0;
        }
        .contrib-left { display: flex; justify-content: flex-end; }
        .contrib-right { display: flex; justify-content: flex-start; }
        .contrib-val {
            text-align: right;
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }
        .sidebar-pill {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.45rem 0.65rem;
            margin-bottom: 0.4rem;
            font-size: 0.82rem;
        }
        .draft-notice {
            background: #fffbeb;
            border: 1px solid #fde68a;
            color: #92400e;
            border-radius: 8px;
            padding: 0.5rem 0.8rem;
            font-size: 0.84rem;
            margin-top: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def canonical_token_for_span(raw_span: str) -> str:
    lower = raw_span.lower()
    if lower.startswith(("http://", "https://", "www.")):
        return "specialurl"
    if "@" in lower and "." in lower:
        return "specialemail"
    if lower[0] in "$£€":
        return "specialmoney"
    if lower[0].isdigit():
        return "specialnumber"
    return lower


def highlight_email_html(raw_text: str, word_contributions: dict[str, float]) -> tuple[str, dict[str, int]]:
    """Escape raw email text safely and wrap vocabulary-matched tokens with signed contribution marks."""
    pieces: list[str] = []
    cursor = 0
    stats = {"spam_hits": 0, "ham_hits": 0, "neutral_hits": 0}

    for match in TOKEN_PATTERN.finditer(raw_text):
        start, end = match.span()
        if start > cursor:
            pieces.append(html.escape(raw_text[cursor:start], quote=True))
        surface = match.group(0)
        escaped_surface = html.escape(surface, quote=True)
        canon = canonical_token_for_span(surface)

        if canon in word_contributions:
            val = float(word_contributions[canon])
            token_note = f"token '{canon}'" if canon != surface.lower() else f"từ '{canon}'"
            if val > 1e-6:
                stats["spam_hits"] += 1
                tip = html.escape(f"{token_note}: {val:+.3f} (đẩy về Spam)", quote=True)
                pieces.append(f'<mark class="tok-spam" title="{tip}">{escaped_surface}</mark>')
            elif val < -1e-6:
                stats["ham_hits"] += 1
                tip = html.escape(f"{token_note}: {val:+.3f} (đẩy về Thư thường)", quote=True)
                pieces.append(f'<mark class="tok-ham" title="{tip}">{escaped_surface}</mark>')
            else:
                stats["neutral_hits"] += 1
                tip = html.escape(f"{token_note}: có trong từ điển (đóng góp 0.000)", quote=True)
                pieces.append(f'<span class="tok-neutral" title="{tip}">{escaped_surface}</span>')
        else:
            pieces.append(escaped_surface)
        cursor = end

    if cursor < len(raw_text):
        pieces.append(html.escape(raw_text[cursor:], quote=True))

    return "".join(pieces), stats


def render_threshold_gauge(row: dict[str, Any]) -> None:
    kind = row["score_kind"]
    score = float(row["score_value"])
    profile = MODEL_PROFILES.get(row["model_id"], {})
    note = html.escape(profile.get("threshold_note", ""))

    if kind == "margin":
        # Clamp visual range to [-3.0, +3.0] around 0.000 decision boundary
        clamped = max(-3.0, min(3.0, score))
        pct = abs(clamped) / 3.0 * 50.0
        if score > 0:
            fill_style = f"left: 50%; width: {pct:.1f}%; background: #dc2626;"
        else:
            fill_style = f"left: {50.0 - pct:.1f}%; width: {pct:.1f}%; background: #059669;"
        st.markdown(
            f"""
            <div class="gauge-wrap">
                <div class="gauge-header">
                    <span>◀ Vùng Thư thường (Margin ≤ 0)</span>
                    <span>Margin hiện tại: <strong>{score:+.3f}</strong></span>
                    <span>Vùng Spam (Margin &gt; 0) ▶</span>
                </div>
                <div class="gauge-track">
                    <div style="position:absolute; top:0; bottom:0; {fill_style}"></div>
                    <div class="gauge-midline" title="Biên quyết định = 0.000"></div>
                </div>
                <div style="font-size:0.75rem; color:#64748b; margin-top:0.35rem;">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        pct = max(0.0, min(100.0, score * 100.0))
        color = "#dc2626" if score > 0.5 else "#059669"
        st.markdown(
            f"""
            <div class="gauge-wrap">
                <div class="gauge-header">
                    <span>0% (Thư thường)</span>
                    <span>Điểm Spam: <strong>{pct:.1f}%</strong> · Ngưỡng: 50,0%</span>
                    <span>100% (Spam)</span>
                </div>
                <div class="gauge-track">
                    <div style="height:100%; width:{pct:.1f}%; background:{color}; border-radius:999px;"></div>
                    <div class="gauge-midline" title="Ngưỡng quyết định 50%"></div>
                </div>
                <div style="font-size:0.75rem; color:#64748b; margin-top:0.35rem;">{note} · Điểm số chưa qua hiệu chuẩn xác suất.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_diverging_contributions(top_words: list[dict[str, Any]], unit_label: str) -> None:
    if not top_words:
        st.caption("Không có từ nào khớp bộ đặc trưng để xếp hạng mức đóng góp.")
        return
    max_abs = max(max(abs(float(item["contribution"])) for item in top_words), 1e-6)
    rows_html = []
    for item in top_words:
        word = html.escape(str(item["word"]))
        val = float(item["contribution"])
        ratio = min(100.0, abs(val) / max_abs * 100.0)
        if val >= 0:
            left_bar = ""
            right_bar = f'<div style="width:{ratio:.1f}%; height:100%; background:#ef4444;"></div>'
            val_color = "#b91c1c"
        else:
            left_bar = f'<div style="width:{ratio:.1f}%; height:100%; background:#10b981;"></div>'
            right_bar = ""
            val_color = "#047857"
        rows_html.append(
            f"""
            <div class="contrib-row">
                <div class="contrib-word" title="{word}">{word}</div>
                <div class="contrib-bar-dual">
                    <div class="contrib-left">{left_bar}</div>
                    <div class="contrib-right">{right_bar}</div>
                </div>
                <div class="contrib-val" style="color:{val_color};">{val:+.3f}</div>
            </div>
            """
        )
    st.markdown(
        f"""
        <div class="contrib-card">
            <div style="display:flex; justify-content:space-between; font-size:0.78rem; font-weight:600; color:#475569; margin-bottom:0.45rem;">
                <span>◀ Nghiêng về Thư thường (−)</span>
                <span>{html.escape(unit_label)}</span>
                <span>Nghiêng về Spam (+) ▶</span>
            </div>
            {''.join(rows_html)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_benchmark_records(config: dict[str, Any], statuses: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Read per-release metrics JSONs and Weka 6-model summary if available."""
    python_rows = []
    for model_id, spec in config["models"].items():
        if not spec["release"]:
            continue
        rel = Path(spec["release"])
        entry: dict[str, Any] = {
            "model_id": model_id,
            "name": statuses[model_id]["name"],
            "family": MODEL_PROFILES.get(model_id, {}).get("family", ""),
            "formula": MODEL_PROFILES.get(model_id, {}).get("short_formula", ""),
            "weka_equiv": MODEL_PROFILES.get(model_id, {}).get("weka_equiv", ""),
        }
        for key, fname in (("test", "metrics.test.json"), ("external", "metrics.external_test.json")):
            fpath = rel / fname
            if fpath.is_file():
                try:
                    entry[key] = json.loads(fpath.read_text(encoding="utf-8"))["metrics"]
                except (OSError, ValueError, KeyError):
                    entry[key] = None
            else:
                entry[key] = None
        python_rows.append(entry)

    weka_summary = None
    weka_path = project_root / "reports/bao-cao/results/weka_6models.json"
    if weka_path.is_file():
        try:
            weka_summary = json.loads(weka_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            weka_summary = None

    return {"python": python_rows, "weka": weka_summary}
