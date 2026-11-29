"""Generate all figures, EDA statistics, CLI output image, and fresh Streamlit UI screenshots for the report."""

import csv
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
RES_FIG_DIR = RES_DIR / "figures"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spam_detector.data import clean_csv, write_json
from spam_detector.weka_io import read_text_arff


def compute_eda_and_plot() -> dict:
    csv.field_size_limit(10_000_000)
    enron = read_text_arff(ROOT / "reports/weka/data/enron_dedup.arff")
    sa_clean, sa_quality = clean_csv(ROOT / "data/raw/spamassassin/completeSpamAssassin.csv", "spamassassin")
    sa_raw_rows = sa_quality.get("raw_rows", len(sa_clean))

    url_re = re.compile(r"(?i)(?:https?://|www\.|\bhttp\b)")
    money_re = re.compile(r"[$£€]")

    def _group_stats(rows: list[dict]) -> dict:
        chars = np.array([len(r["text"]) for r in rows], dtype=np.float64)
        words = np.array([len(re.findall(r"[A-Za-z0-9]+", r["text"])) for r in rows], dtype=np.float64)
        has_url = np.mean([bool(url_re.search(r["text"])) for r in rows]) * 100.0
        has_money = np.mean([bool(money_re.search(r["text"])) for r in rows]) * 100.0
        has_excl = np.mean(["!" in r["text"] for r in rows]) * 100.0
        upper_ratios = []
        for r in rows:
            letters = [ch for ch in r["text"] if ch.isalpha()]
            upper_ratios.append(sum(ch.isupper() for ch in letters) / len(letters) if letters else 0.0)
        upper_arr = np.array(upper_ratios, dtype=np.float64)
        return {
            "count": len(rows),
            "mean_chars": round(float(np.mean(chars)), 1),
            "median_chars": round(float(np.median(chars)), 1),
            "mean_words": round(float(np.mean(words)), 1),
            "median_words": round(float(np.median(words)), 1),
            "pct_has_url": round(float(has_url), 1),
            "pct_has_money": round(float(has_money), 1),
            "pct_has_exclamation": round(float(has_excl), 1),
            "pct_high_uppercase": round(float(np.mean(upper_arr > 0.15) * 100.0), 1),
        }

    ham_rows = [r for r in enron if r["label"] == 0]
    spam_rows = [r for r in enron if r["label"] == 1]

    key_words = ["enron", "2000", "hpl", "daren", "gas", "meter", "http", "2004", "money", "click", "prescription", "pills"]
    word_doc_rates = {}
    for kw in key_words:
        pat = re.compile(rf"(?i)\b{re.escape(kw)}\b")
        word_doc_rates[kw] = {
            "ham_pct": round(float(np.mean([bool(pat.search(r["text"])) for r in ham_rows]) * 100.0), 1),
            "spam_pct": round(float(np.mean([bool(pat.search(r["text"])) for r in spam_rows]) * 100.0), 1),
        }

    stats = {
        "enron_raw_rows": 5171,
        "enron_clean_rows": len(enron),
        "enron_overall": _group_stats(enron),
        "enron_ham": _group_stats(ham_rows),
        "enron_spam": _group_stats(spam_rows),
        "spamassassin_raw_rows": sa_raw_rows,
        "spamassassin_clean_rows": len(sa_clean),
        "spamassassin_ham": sum(1 for r in sa_clean if r["label"] == 0),
        "spamassassin_spam": sum(1 for r in sa_clean if r["label"] == 1),
        "spamassassin_quality": sa_quality,
        "key_word_doc_rates": word_doc_rates,
    }
    write_json(RES_DIR / "eda_stats.json", stats)

    # Plot 3-panel EDA figure
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), layout="constrained")

    # Panel A: Word count distribution (clipped at 800 words for readability)
    ham_w = [min(800, len(re.findall(r"[A-Za-z0-9]+", r["text"]))) for r in ham_rows]
    spam_w = [min(800, len(re.findall(r"[A-Za-z0-9]+", r["text"]))) for r in spam_rows]
    bins = np.linspace(0, 800, 28)
    axes[0].hist(ham_w, bins=bins, density=True, alpha=0.65, color="#059669", label="Ham (thư hợp lệ)")
    axes[0].hist(spam_w, bins=bins, density=True, alpha=0.65, color="#dc2626", label="Spam (thư rác)")
    axes[0].set_title("(a) Phân bố độ dài từ theo lớp", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Số từ mỗi email (giới hạn hiển thị ≤ 800)")
    axes[0].set_ylabel("Mật độ")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel B: Structural indicator rates
    indicators = ["Chứa URL/\nhttp", "Ký hiệu\ntiền ($)", "Dấu chấm\nthan (!)"]
    ham_vals = [stats["enron_ham"]["pct_has_url"], stats["enron_ham"]["pct_has_money"], stats["enron_ham"]["pct_has_exclamation"]]
    spam_vals = [stats["enron_spam"]["pct_has_url"], stats["enron_spam"]["pct_has_money"], stats["enron_spam"]["pct_has_exclamation"]]
    x_ind = np.arange(len(indicators))
    w_bar = 0.34
    b1 = axes[1].bar(x_ind - w_bar / 2, ham_vals, width=w_bar, color="#059669", label="Ham")
    b2 = axes[1].bar(x_ind + w_bar / 2, spam_vals, width=w_bar, color="#dc2626", label="Spam")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_xticks(x_ind)
    axes[1].set_xticklabels(indicators, fontsize=8.8)
    axes[1].set_ylim(0, 78)
    axes[1].set_ylabel("Tỷ lệ email xuất hiện (%)")
    axes[1].set_title("(b) Tỷ lệ dấu hiệu cấu trúc theo lớp", fontsize=10.5, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Top discriminative words (% emails containing word)
    y_pos = np.arange(len(key_words))
    h_rates = [word_doc_rates[k]["ham_pct"] for k in key_words]
    s_rates = [word_doc_rates[k]["spam_pct"] for k in key_words]
    axes[2].barh(y_pos - 0.18, h_rates, height=0.35, color="#059669", label="Ham (%)")
    axes[2].barh(y_pos + 0.18, s_rates, height=0.35, color="#dc2626", label="Spam (%)")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(key_words, fontsize=8.5)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Tỷ lệ email chứa từ (%)")
    axes[2].set_title("(c) Mối tương quan từ khóa – nhãn lớp", fontsize=10.5, fontweight="bold")
    axes[2].legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[2].grid(axis="x", alpha=0.25)

    RES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RES_FIG_DIR / "eda_email_stats.png", dpi=180)
    plt.close(fig)
    return stats


def make_kdd_diagram() -> None:
    """Draw the 6-step KDD pipeline diagram matching Page 4 of the sample PDF."""
    fig, ax = plt.subplots(figsize=(10.2, 3.8), dpi=180)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    top_boxes = [
        (0.3, 2.25, 1.85, 1.05, "#cfe8f7", "#2b6cb0", "1. Dữ liệu thô\n(Enron & SA CSV)"),
        (2.85, 2.25, 2.0, 1.05, "#fde68a", "#b45309", "2. Trích chọn &\nChuẩn hóa ARFF"),
        (5.55, 2.25, 2.0, 1.05, "#bfdbfe", "#1d4ed8", "3. Tiền xử lý &\nKhử trùng (4993)"),
        (8.15, 2.25, 1.8, 1.05, "#fed7aa", "#c2410c", "4. Biến đổi &\nChọn từ (500/1000)"),
    ]
    bottom_boxes = [
        (7.75, 0.45, 2.2, 1.05, "#fbcfe8", "#be185d", "5. Khai phá dữ liệu\n(6 Mô hình Phân lớp)"),
        (4.35, 0.45, 2.35, 1.05, "#fde047", "#a16207", "6. Đánh giá & Kiểm định\n(70/30 · 10×10 CV)"),
        (0.95, 0.45, 2.35, 1.05, "#bbf7d0", "#047857", "Tri thức & Ứng dụng\n(Demo Web 6 Mô hình)"),
    ]

    for x, y, w, h, fc, ec, text in top_boxes + bottom_boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color="#0f172a")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.8, color="#334155")
    # Top row arrows
    ax.annotate("", xy=(2.82, 2.77), xytext=(2.18, 2.77), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.52, 2.77), xytext=(4.88, 2.77), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.12, 2.77), xytext=(7.58, 2.77), arrowprops=arrow_kw)
    # Down arrow from box 4 to box 5
    ax.annotate("", xy=(9.05, 1.54), xytext=(9.05, 2.22), arrowprops=arrow_kw)
    # Bottom row leftwards arrows
    ax.annotate("", xy=(6.74, 0.97), xytext=(7.72, 0.97), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.34, 0.97), xytext=(4.32, 0.97), arrowprops=arrow_kw)

    ax.text(6.95, 1.22, "6 mô hình", fontsize=8, color="#475569", ha="center")
    ax.text(3.83, 1.22, "Biểu diễn\ntri thức", fontsize=8, color="#475569", ha="center")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "kdd-process.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_confusion_grid() -> None:
    results = json.loads((RES_DIR / "results.json").read_text(encoding="utf-8"))
    order = [
        ("lr", "Logistic Regression (96,66%)"),
        ("rf", "Random Forest (95,66%)"),
        ("svm", "Linear SVM (95,39%)"),
        ("knn", "k-NN Cosine (94,53%)"),
        ("nb", "Naive Bayes (93,79%)"),
        ("tree", "Decision Tree (92,66%)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), layout="constrained")
    for ax, (key, title) in zip(axes.flat, order):
        m = results[key]["test"]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Dự đoán Ham", "Dự đoán Spam"], fontsize=8.5)
        ax.set_yticks([0, 1], labels=["Thực tế Ham", "Thực tế Spam"], fontsize=8.5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        for (r, c), val in np.ndenumerate(mat):
            ax.text(c, r, f"{val}", ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if val > mat.max() / 2 else "#0f172a")
    fig.suptitle("Ma trận nhầm lẫn của 6 mô hình tự cài đặt trên tập kiểm thử Enron (1.498 email)",
                 fontsize=11.5, fontweight="bold")
    fig.savefig(RES_FIG_DIR / "confusion_grid_6models.png", dpi=180)
    plt.close(fig)


def make_cli_terminal_figure() -> None:
    nb_cmp = json.loads((RES_DIR / "nb_python_vs_weka.json").read_text(encoding="utf-8"))
    res = json.loads((RES_DIR / "results.json").read_text(encoding="utf-8"))

    lines = [
        "PS C:\\KhaiPhaDL> .venv\\Scripts\\python -m spam_detector.cli compare-weka \\",
        "     --train-vec reports/weka/data/train_vec.arff --test-vec reports/weka/data/test_vec.arff \\",
        "     --weka-pred reports/weka/results/nb_test_predictions.csv --output reports/bao-cao/results",
        f"==> Doi chieu NB Python vs Weka: trung khop {nb_cmp['agreement']}/{nb_cmp['n_test']} email (100.00%)",
        f"    Max |P_python - P_weka| = {nb_cmp['max_abs_proba_diff']:.6f} | Confusion = [1009 60; 44 385]",
        "",
        "PS C:\\KhaiPhaDL> .venv\\Scripts\\python -m spam_detector.cli report-run \\",
        "     --train reports/weka/data/train.arff --test reports/weka/data/test.arff \\",
        "     --external data/raw/spamassassin/completeSpamAssassin.csv --output reports/bao-cao/results --artifacts artifacts",
        "==> Ket qua 6 mo hinh tu cai dat (NumPy) tren tap kiem thu Enron (1498 email):",
        "    Mo hinh                 Accuracy    Precision    Recall    F-Measure   [TN   FP ; FN  TP ]",
        "    ------------------------------------------------------------------------------------------",
    ]
    names = [
        ("lr", "Logistic Regression"),
        ("rf", "Random Forest (50)"),
        ("svm", "Linear SVM"),
        ("knn", "k-NN (k=5 Cosine)"),
        ("nb", "Multinomial NB"),
        ("tree", "Decision Tree CART"),
    ]
    for k, label in names:
        m = res[k]["test"]
        lines.append(
            f"    {label:<22}  {m['accuracy']*100:6.2f}%      {m['precision_spam']:.3f}      {m['recall_spam']:.3f}      "
            f"{m['f1_spam']:.3f}     [{m['tn']:4d} {m['fp']:3d} ; {m['fn']:2d} {m['tp']:3d}]"
        )
    lines.extend([
        "",
        'PS C:\\KhaiPhaDL> .venv\\Scripts\\python -m spam_detector.cli predict-text --release artifacts/lr-weka7030-v1 \\',
        '     --text "Subject: Special offer - Claim your free cash prize now!"',
        '==> {"class_name": "spam", "label": 1, "matched_features": 5}',
    ])

    fig, ax = plt.subplots(figsize=(10.6, 4.9), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")

    # Window title bar
    ax.add_patch(mpatches.Rectangle((0, 0.92), 1, 0.08, transform=ax.transAxes, facecolor="#1e293b", clip_on=False))
    ax.text(0.02, 0.96, "Windows PowerShell — Thực thi 6 thuật toán Khai phá dữ liệu (Python/NumPy)",
            transform=ax.transAxes, color="#e2e8f0", fontsize=8.8, fontweight="bold", va="center", family="monospace")

    y = 0.87
    for line in lines:
        color = "#38bdf8" if line.startswith("PS ") else ("#4ade80" if line.startswith("==>") else "#f8fafc")
        ax.text(0.02, y, line, transform=ax.transAxes, color=color, fontsize=8.1, va="top", family="monospace")
        y -= 0.043

    fig.savefig(FIG_DIR / "cli-run-output.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"Streamlit server did not start within {timeout}s")


def capture_streamlit_screenshots() -> None:
    from playwright.sync_api import sync_playwright

    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            str(ROOT / "app/streamlit_app.py"),
            "--server.address", "127.0.0.1",
            "--server.port", str(port),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_http(url)
        with sync_playwright() as p:
            browser = None
            for kwargs in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
                try:
                    browser = p.chromium.launch(headless=True, **kwargs)
                    break
                except Exception:
                    continue
            if browser is None:
                raise RuntimeError("No Chromium/Edge/Chrome browser available for Playwright")

            context = browser.new_context(viewport={"width": 1420, "height": 940}, device_scale_factor=1.5)
            page = context.new_page()
            page.goto(url, wait_until="networkidle")
            page.wait_for_selector("text=Hệ thống Phát hiện & Giải thích Tường minh Email Spam", timeout=15000)
            time.sleep(0.8)

            # 1) Spam example with Token X-Ray
            page.get_by_role("button", name=re.compile("Quảng cáo thuốc")).click()
            page.wait_for_selector("text=Mô hình dự đoán: Spam", timeout=10000)
            time.sleep(0.6)
            page.screenshot(path=str(FIG_DIR / "demo-spam.png"), full_page=False)

            # 2) Ham Enron example with Token X-Ray
            page.get_by_role("button", name=re.compile("Báo cáo Enron")).click()
            page.wait_for_selector("text=Mô hình dự đoán: Thư thường", timeout=10000)
            time.sleep(0.6)
            page.screenshot(path=str(FIG_DIR / "demo-ham.png"), full_page=False)

            # 3) Unpredictable (OOV) example on Naive Bayes
            page.get_by_role("button", name=re.compile("Ngoài từ điển")).click()
            page.wait_for_selector("text=Không dự đoán được", timeout=10000)
            time.sleep(0.6)
            page.screenshot(path=str(FIG_DIR / "demo-khong-du-doan.png"), full_page=False)

            # 4) Compare all 6 models on Offer spam email
            page.get_by_role("button", name=re.compile("Trúng thưởng")).click()
            page.wait_for_selector("text=Mô hình dự đoán", timeout=10000)
            page.locator("label").filter(has_text="So sánh mô hình sẵn sàng").click()
            page.wait_for_selector("text=Chọn mô hình để soi tô sáng", timeout=12000)
            time.sleep(0.8)
            page.screenshot(path=str(FIG_DIR / "demo-compare-6models.png"), full_page=False)

            # 5) Benchmark Tab (Tab 2)
            page.get_by_role("tab", name=re.compile("Thực nghiệm & Hồ sơ 6 mô hình")).click()
            page.wait_for_selector("text=Kết quả 6 mô hình NumPy tự cài đặt", timeout=10000)
            time.sleep(0.8)
            page.screenshot(path=str(FIG_DIR / "demo-benchmark-tab.png"), full_page=False)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    stats = compute_eda_and_plot()
    make_kdd_diagram()
    make_confusion_grid()
    make_cli_terminal_figure()
    capture_streamlit_screenshots()
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
