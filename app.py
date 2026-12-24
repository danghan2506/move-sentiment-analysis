"""Demo Streamlit phân loại cảm xúc bình luận phim tiếng Anh.

Cho phép chọn mô hình (hồi quy logistic / Naive Bayes) và đặc trưng
(TF-IDF / Bag of Words), đồng thời so sánh kết quả của cả 4 tổ hợp.
"""

import math
from html import escape
from pathlib import Path
from typing import Any

import joblib
import streamlit as st

from preprocess import preprocess_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_FILES = {
    ("logreg", "tfidf"): "logreg_tfidf.joblib",
    ("logreg", "bow"): "logreg_bow.joblib",
    ("nb", "tfidf"): "nb_tfidf.joblib",
    ("nb", "bow"): "nb_bow.joblib",
}
MODEL_ORDER = tuple(MODEL_FILES)
MODEL_LABELS = {"logreg": "Hồi quy logistic", "nb": "Naive Bayes"}
MODEL_BADGES = {"logreg": "LR", "nb": "NB"}
FEATURE_BADGES = {"tfidf": "TF-IDF", "bow": "BoW"}
MODEL_OPTIONS = {"logreg": "Hồi quy logistic", "nb": "Naive Bayes"}
FEATURE_OPTIONS = {"tfidf": "TF-IDF", "bow": "Bag of Words"}
DEFAULT_MODEL = "logreg"
DEFAULT_FEATURE = "tfidf"
EXPLANATION_MAX_TERMS = 5
NEAR_THRESHOLD_POINTS = 10.0

LABELS = {0: "Tiêu cực", 1: "Tích cực"}
TONES = {0: "negative", 1: "positive"}
EXAMPLES = (
    "A wonderful film.",
    "This movie is not good at all.",
    "Not bad, I actually enjoyed it.",
    "The acting was terribly boring.",
)

HERO_HTML = """
<div class="hero">
  <div class="hero-top">
    <span class="hero-kicker"><span class="hero-kicker-dot" aria-hidden="true"></span>Demo NLP</span>
    <span class="hero-model">4 tổ hợp mô hình</span>
  </div>
  <h1>Bình luận phim,<br><span>cảm xúc thật.</span></h1>
  <p>Chọn mô hình (<strong>LR</strong> hoặc <strong>Naive Bayes</strong>) và đặc trưng (<strong>TF-IDF</strong> hoặc <strong>BoW</strong>) để xem dự đoán và so sánh 4 tổ hợp.</p>
</div>
"""

STYLES = """
<style>
:root {
  --ink: #182430;
  --muted: #667085;
  --paper: #f6f1e8;
  --card: #fffdf9;
  --line: #e7ddd0;
  --accent: #c96f2d;
  --accent-dark: #9e4f17;
  --positive: #15803d;
  --positive-soft: #edf8f1;
  --positive-line: #bfe0cb;
  --negative: #c0392b;
  --negative-soft: #fdf1ee;
  --negative-line: #f0c6be;
}

html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

.stApp {
  color-scheme: light;
  background:
    radial-gradient(900px 420px at 50% -8%, rgba(214, 139, 82, 0.16), transparent 65%),
    var(--paper);
  color: var(--ink);
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
  background: transparent;
}

[data-testid="stHeader"] {
  background: transparent;
  height: 0;
}

[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
  display: none !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
  max-width: 820px;
  padding: 2rem 1.25rem 2.25rem;
}

/* Hero */
.hero {
  position: relative;
  overflow: hidden;
  padding: clamp(1.5rem, 4vw, 2.5rem);
  border-radius: 26px;
  color: #fbf7ef;
  background:
    radial-gradient(760px 340px at 94% -18%, rgba(226, 134, 69, 0.42), transparent 64%),
    radial-gradient(520px 300px at -8% 112%, rgba(64, 142, 131, 0.26), transparent 64%),
    #16222e;
  box-shadow: 0 32px 70px -44px rgba(15, 24, 36, 0.8);
}

.hero::after {
  content: "”";
  position: absolute;
  top: -68px;
  right: 22px;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 19rem;
  line-height: 1;
  color: rgba(255, 244, 228, 0.07);
  pointer-events: none;
}

.hero-top {
  position: relative;
  z-index: 1;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem 1rem;
  margin-bottom: 1.15rem;
}

.hero-kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.17em;
  text-transform: uppercase;
  color: #f0c59e;
}

.hero-kicker-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #f0a25f;
  box-shadow: 0 0 0 4px rgba(240, 162, 95, 0.16);
}

.hero-model {
  padding: 0.34rem 0.7rem;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.06);
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: #e7ded2;
}

.hero h1 {
  position: relative;
  z-index: 1;
  margin: 0;
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
  font-size: clamp(2.15rem, 5.6vw, 3.2rem);
  font-weight: 700;
  line-height: 1.04;
  letter-spacing: -0.025em;
  color: #fffaf3;
}

.hero h1 span {
  font-style: italic;
  font-weight: 400;
  color: #f3b57c;
}

.hero p {
  position: relative;
  z-index: 1;
  max-width: 590px;
  margin: 0.95rem 0 0;
  font-size: 0.97rem;
  line-height: 1.65;
  color: #d8d2c8;
}

.hero p strong {
  font-weight: 600;
  color: #fffaf3;
}

/* Input card */
.st-key-input_card {
  margin-top: 1rem;
  padding: 1.25rem 1.35rem 1.3rem;
  border: 1px solid var(--line);
  border-radius: 22px;
  background: var(--card);
  box-shadow: 0 24px 55px -36px rgba(54, 37, 18, 0.42);
}

[data-testid="stWidgetLabel"] p {
  margin-bottom: 0.1rem;
  font-size: 0.9rem;
  font-weight: 650;
  color: #253243;
}

[data-testid="stTextArea"] [data-baseweb="textarea"] {
  border: 1px solid #e3d8c9;
  border-radius: 14px;
  background: #fbf7f1;
  color-scheme: light;
  transition: border-color 0.16s ease, box-shadow 0.16s ease, background 0.16s ease;
}

[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {
  border-color: var(--accent);
  background: #fffdf9;
  box-shadow: 0 0 0 3px rgba(201, 111, 45, 0.14);
}

[data-testid="stTextArea"] [data-baseweb="base-input"] {
  background: transparent !important;
  color: #1e2a38 !important;
  color-scheme: light;
}

[data-testid="stTextArea"] textarea {
  padding: 0.85rem 0.95rem;
  border: none;
  background: transparent !important;
  color: #1e2a38 !important;
  caret-color: #1e2a38 !important;
  font-size: 0.98rem;
  line-height: 1.6;
  -webkit-text-fill-color: #1e2a38 !important;
  color-scheme: light;
}

[data-testid="stTextArea"] textarea::placeholder {
  color: #776e63 !important;
  opacity: 1;
  -webkit-text-fill-color: #776e63 !important;
}

.examples-title,
.config-title {
  margin: 0.1rem 0 -0.15rem;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #74634e;
}

.config-title {
  margin-top: 0.35rem;
}

/* Bộ chọn mô hình / đặc trưng */
[data-testid="stButtonGroup"] [data-baseweb="button-group"] {
  display: flex;
  flex-wrap: nowrap;
  gap: 4px;
  width: 100%;
  padding: 4px;
  border: 1px solid #e3d8c9;
  border-radius: 12px;
  background: #f4eee5;
}

[data-testid="stButtonGroup"] [data-baseweb="button-group"] button {
  flex: 1 1 0;
  min-width: 0;
  min-height: 2.35rem;
  margin: 0 !important;
  padding: 0.4rem 0.5rem;
  border: 1px solid transparent !important;
  border-radius: 9px !important;
  background: transparent !important;
  color: #3d4857 !important;
  font-family: inherit;
  font-size: 0.83rem;
  font-weight: 600;
  line-height: 1.25;
  white-space: normal;
  box-shadow: none !important;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stButtonGroup"] [data-baseweb="button-group"] button p {
  color: inherit !important;
  font-size: inherit !important;
  font-weight: inherit !important;
  line-height: inherit !important;
}

[data-testid="stButtonGroup"] [data-baseweb="button-group"] button:not([kind="segmented_controlActive"]):hover {
  border-color: #d9c8b2 !important;
  background: #fffaf3 !important;
  color: #8f4615 !important;
}

[data-testid="stButtonGroup"] [data-baseweb="button-group"] button[kind="segmented_controlActive"] {
  border-color: #182430 !important;
  background: #182430 !important;
  color: #fffaf3 !important;
  box-shadow: 0 8px 16px -10px rgba(24, 36, 48, 0.75) !important;
}

[data-testid="stButtonGroup"] [data-baseweb="button-group"] button[kind="segmented_controlActive"] p {
  color: #fffaf3 !important;
}

[data-testid="stButtonGroup"] [data-baseweb="button-group"] button:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.stButton button {
  font-family: inherit;
  transition: transform 0.15s ease, background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease, color 0.15s ease;
}

.stButton button p {
  font-size: inherit;
  font-weight: inherit;
  line-height: inherit;
}

.stButton button[kind="secondary"] {
  min-height: 2.65rem;
  padding: 0.5rem 0.85rem;
  border: 1px solid #e7dccd;
  border-radius: 12px;
  background: #faf6f0;
  color: #3d4857;
  font-size: 0.84rem;
  font-weight: 500;
  line-height: 1.35;
  white-space: normal;
  box-shadow: none;
}

.stButton button[kind="secondary"]:hover {
  border-color: #d4a273;
  background: #fff8ef;
  color: #8f4615;
}

.stButton button[kind="secondary"]:active {
  background: #f8ecdd;
  color: #7b3a0f;
}

.stButton button[kind="primary"] {
  min-height: 3rem;
  margin-top: 0.1rem;
  border: 1px solid #182430;
  border-radius: 13px;
  background: #182430;
  color: #fffaf3;
  font-size: 0.97rem;
  font-weight: 650;
  letter-spacing: 0.01em;
  box-shadow: 0 14px 26px -16px rgba(24, 36, 48, 0.72);
}

.stButton button[kind="primary"]:hover {
  border-color: #26394c;
  background: #26394c;
  color: #ffffff;
  transform: translateY(-1px);
  box-shadow: 0 18px 30px -16px rgba(24, 36, 48, 0.74);
}

.stButton button[kind="primary"]:active {
  background: #111b25;
  transform: translateY(0);
}

.stButton button:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

/* Cảnh báo luôn dùng tông vàng ấm, dễ đọc trên nền sáng */
[data-testid="stAlertContainer"] {
  padding: 0.85rem 1rem !important;
  border: 1px solid #f0d6a8 !important;
  border-radius: 14px !important;
  background: #fff7e8 !important;
  color: #7a4900 !important;
  box-shadow: none !important;
}

[data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"],
[data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] p {
  color: #7a4900 !important;
  font-size: 0.92rem !important;
  line-height: 1.5 !important;
}

[data-testid="stAlertContainer"] svg {
  color: #b45309 !important;
  fill: #b45309 !important;
}

/* Thẻ kết quả */
.result-card {
  --tone: var(--positive);
  --tone-soft: var(--positive-soft);
  --tone-line: var(--positive-line);
  margin-top: 1rem;
  padding: 1.3rem 1.4rem 1.2rem;
  border: 1px solid var(--tone-line);
  border-radius: 22px;
  background: linear-gradient(135deg, #fffdf9 0%, var(--tone-soft) 100%);
  box-shadow: 0 24px 50px -36px rgba(54, 37, 18, 0.38);
  animation: result-in 0.28s ease-out both;
}

.result-card.negative {
  --tone: var(--negative);
  --tone-soft: var(--negative-soft);
  --tone-line: var(--negative-line);
}

@keyframes result-in {
  from { opacity: 0; transform: translateY(7px); }
  to { opacity: 1; transform: translateY(0); }
}

.result-main {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1.25rem;
}

.result-copy,
.result-score {
  display: flex;
  flex-direction: column;
}

.result-overline {
  margin-bottom: 0.35rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #6f665a;
}

.result-label {
  display: inline-flex;
  align-items: center;
  gap: 0.6rem;
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
  font-size: clamp(1.9rem, 4.6vw, 2.45rem);
  font-weight: 700;
  line-height: 1.05;
  letter-spacing: -0.015em;
  color: var(--tone);
}

.result-dot {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--tone);
  box-shadow: 0 0 0 5px var(--tone-soft), 0 0 0 6px var(--tone-line);
  flex: 0 0 auto;
}

.result-score {
  align-items: flex-end;
  text-align: right;
}

.result-prob {
  font-size: clamp(1.55rem, 4vw, 2rem);
  font-weight: 750;
  line-height: 1;
  letter-spacing: -0.02em;
  color: var(--tone);
  font-variant-numeric: tabular-nums;
}

.result-caption {
  margin-top: 0.35rem;
  font-size: 0.78rem;
  line-height: 1.35;
  color: #5f6564;
}

.result-meter {
  height: 8px;
  margin-top: 1rem;
  overflow: hidden;
  border-radius: 999px;
  background: var(--tone-line);
}

.result-meter span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--tone);
  animation: meter-in 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}

@keyframes meter-in {
  from { width: 0; }
}

.result-foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.65rem;
  margin-top: 0.95rem;
  padding-top: 0.85rem;
  border-top: 1px dashed var(--tone-line);
}

.processed-label {
  font-size: 0.74rem;
  font-weight: 650;
  letter-spacing: 0.02em;
  color: #6d665d;
}

.processed-text {
  padding: 0.22rem 0.52rem;
  border: 1px solid #e4dacd;
  border-radius: 7px;
  background: rgba(255, 253, 249, 0.78);
  color: #364152;
  font-family: "Cascadia Code", Consolas, "SFMono-Regular", Menlo, monospace;
  font-size: 0.8rem;
  overflow-wrap: anywhere;
}

/* Bảng so sánh 4 tổ hợp */
.compare-card {
  margin-top: 0.85rem;
  padding: 1.05rem 1.1rem 0.95rem;
  border: 1px solid var(--line);
  border-radius: 20px;
  background: var(--card);
  box-shadow: 0 22px 48px -38px rgba(54, 37, 18, 0.34);
}

.compare-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.25rem 0.8rem;
  margin-bottom: 0.55rem;
}

.compare-title {
  font-size: 0.95rem;
  font-weight: 700;
  letter-spacing: -0.005em;
  color: #253243;
}

.compare-sub {
  font-size: 0.76rem;
  line-height: 1.4;
  color: #6d665d;
}

.compare-table {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.compare-row {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(0, 0.72fr) minmax(0, 1.02fr) minmax(0, 0.72fr);
  align-items: center;
  gap: 0.55rem;
  padding: 0.55rem 0.6rem;
  border-radius: 10px;
  font-size: 0.84rem;
  color: #364152;
}

.compare-header {
  padding: 0.15rem 0.6rem 0.4rem;
  border-bottom: 1px solid #e9dfd2;
  border-radius: 0;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #74634e;
}

.compare-row.selected {
  background: #f8f0e4;
  box-shadow: inset 0 0 0 1px #eadbc6;
}

.compare-model {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.3rem;
  font-weight: 600;
  color: #253243;
}

.mini-badge,
.feature-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0.12rem 0.38rem;
  border-radius: 6px;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  line-height: 1.35;
  white-space: nowrap;
}

.mini-badge {
  border: 1px solid #dbe3ec;
  background: #eef2f6;
  color: #3b4a5c;
}

.feature-badge {
  border: 1px solid #e4d6c4;
  background: #f3ede4;
  color: #6a5137;
}

.selected-tag {
  padding: 0.1rem 0.4rem;
  border-radius: 999px;
  background: #182430;
  color: #fffaf3;
  font-size: 0.62rem;
  font-weight: 650;
  letter-spacing: 0.02em;
  white-space: nowrap;
}

.feature-cell,
.verdict-cell {
  display: flex;
  min-width: 0;
}

.verdict-badge {
  --tone: var(--positive);
  --tone-soft: var(--positive-soft);
  --tone-line: var(--positive-line);
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.2rem 0.5rem;
  border: 1px solid var(--tone-line);
  border-radius: 999px;
  background: var(--tone-soft);
  color: var(--tone);
  font-size: 0.78rem;
  font-weight: 650;
  line-height: 1.35;
  white-space: nowrap;
}

.verdict-badge.negative {
  --tone: var(--negative);
  --tone-soft: var(--negative-soft);
  --tone-line: var(--negative-line);
}

.verdict-dot {
  flex: 0 0 auto;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--tone);
}

.compare-prob {
  text-align: right;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.compare-prob.positive {
  color: var(--positive);
}

.compare-prob.negative {
  color: var(--negative);
}

.compare-prob-head {
  text-align: right;
}

/* Giải thích dự đoán */
.explain-card {
  margin-top: 0.85rem;
  padding: 1.05rem 1.1rem 0.95rem;
  border: 1px solid var(--line);
  border-radius: 20px;
  background: var(--card);
  box-shadow: 0 22px 48px -38px rgba(54, 37, 18, 0.34);
}

.explain-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.25rem 0.8rem;
  margin-bottom: 0.7rem;
}

.explain-title {
  font-size: 0.95rem;
  font-weight: 700;
  letter-spacing: -0.005em;
  color: #253243;
}

.explain-sub {
  font-size: 0.76rem;
  line-height: 1.4;
  color: #6d665d;
}

.explain-math {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  padding: 0.75rem 0.8rem;
  border: 1px solid #ece2d5;
  border-radius: 14px;
  background: #faf6ef;
}

.math-line {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.35rem 0.65rem;
}

.math-label {
  flex: 0 0 auto;
  min-width: 4.4rem;
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #74634e;
}

.math-values {
  display: flex;
  flex: 1 1 16rem;
  flex-direction: column;
  gap: 0.3rem;
  min-width: 0;
}

.explain-card code.math-code {
  display: block;
  padding: 0 !important;
  border: none !important;
  border-radius: 0 !important;
  background: transparent !important;
  color: #2c3948 !important;
  font-family: "Cascadia Code", Consolas, "SFMono-Regular", Menlo, monospace !important;
  font-size: 0.78rem !important;
  line-height: 1.55;
  white-space: normal !important;
  overflow-wrap: anywhere;
}

.prob-chips {
  display: flex;
  flex: 1 1 16rem;
  flex-wrap: wrap;
  gap: 0.4rem;
  min-width: 0;
}

.prob-chip {
  --tone: var(--positive);
  --tone-soft: var(--positive-soft);
  --tone-line: var(--positive-line);
  display: inline-flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.25rem 0.45rem;
  padding: 0.32rem 0.58rem;
  border: 1px solid var(--tone-line);
  border-radius: 10px;
  background: var(--tone-soft);
  color: var(--tone);
  font-size: 0.76rem;
  line-height: 1.35;
}

.prob-chip.negative {
  --tone: var(--negative);
  --tone-soft: var(--negative-soft);
  --tone-line: var(--negative-line);
}

.prob-chip-name {
  font-weight: 500;
}

.prob-chip strong {
  font-size: 0.86rem;
  font-weight: 750;
  font-variant-numeric: tabular-nums;
}

.explain-verdict {
  margin: 0.1rem 0 0;
  padding-top: 0.55rem;
  border-top: 1px dashed #e4d8c8;
  font-size: 0.86rem;
  line-height: 1.55;
  color: #364152;
}

.explain-verdict strong {
  font-weight: 750;
}

.explain-verdict .verdict-positive {
  color: var(--positive);
}

.explain-verdict .verdict-negative {
  color: var(--negative);
}

.explain-caution {
  margin: 0;
  padding: 0.48rem 0.65rem;
  border: 1px solid #f0d6a8;
  border-radius: 10px;
  background: #fff7e8;
  color: #7a4900;
  font-size: 0.78rem;
  line-height: 1.5;
}

.contrib-table {
  display: flex;
  flex-direction: column;
  gap: 0.22rem;
  margin-top: 0.8rem;
}

.contrib-row {
  display: grid;
  grid-template-columns: minmax(0, 1.5fr) minmax(0, 0.7fr) minmax(0, 0.78fr) minmax(0, 0.85fr);
  grid-template-areas: "term x w contrib";
  align-items: center;
  gap: 0.55rem;
  padding: 0.5rem 0.6rem;
  border-radius: 10px;
  font-size: 0.84rem;
  color: #364152;
}

.contrib-header {
  padding: 0.15rem 0.6rem 0.4rem;
  border-bottom: 1px solid #e9dfd2;
  border-radius: 0;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #74634e;
}

.contrib-header > span:not(:first-child) {
  text-align: right;
}

.contrib-term {
  grid-area: term;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.3rem;
  min-width: 0;
  font-weight: 650;
  color: #253243;
  overflow-wrap: anywhere;
}

.term-text {
  font-family: "Cascadia Code", Consolas, "SFMono-Regular", Menlo, monospace;
  font-size: 0.8rem;
  font-weight: 600;
  color: #253243;
}

.term-kind {
  padding: 0.1rem 0.36rem;
  border: 1px solid #e7dccd;
  border-radius: 0.375rem;
  background: #f7f2ea;
  color: #6d665d;
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  white-space: nowrap;
}

.term-kind.bigram {
  border-color: #d8e4dd;
  background: #eff6f2;
  color: #3f6252;
}

.contrib-meta {
  display: contents;
}

.contrib-x {
  grid-area: x;
}

.contrib-w {
  grid-area: w;
}

.contrib-x,
.contrib-w {
  text-align: right;
  color: #5c6775;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.contrib-value {
  grid-area: contrib;
  text-align: right;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.contrib-value.positive {
  color: var(--positive);
}

.contrib-value.negative {
  color: var(--negative);
}

.contrib-row.base-row,
.contrib-row.other-row {
  grid-template-columns: minmax(0, 1fr) auto;
  grid-template-areas: "term contrib";
  background: #faf6ef;
}

.contrib-row.other-row .contrib-term {
  font-weight: 500;
  color: #5c6775;
}

.contrib-row.total-row {
  grid-template-columns: minmax(0, 1fr) auto;
  grid-template-areas: "term contrib";
  margin-top: 0.12rem;
  background: #f3ebdf;
  color: #253243;
  font-weight: 700;
}

.contrib-row.base-row .contrib-term,
.contrib-row.total-row .contrib-term {
  color: #253243;
  font-weight: 700;
}

.explain-note {
  margin: 0.7rem 0 0;
  font-size: 0.74rem;
  line-height: 1.55;
  color: #6d665d;
}

.footer-note {
  margin-top: 0.4rem;
  text-align: center;
  font-size: 0.76rem;
  letter-spacing: 0.02em;
  color: #73695c;
}

@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"],
  .block-container {
    padding: 1rem 0.9rem 1.5rem;
  }

  .hero {
    border-radius: 20px;
  }

  .hero::after {
    top: -36px;
    right: -8px;
    font-size: 13rem;
  }

  .st-key-input_card {
    padding: 1.1rem 1rem 1.15rem;
    border-radius: 19px;
  }

  .result-card {
    padding: 1.15rem 1.1rem 1.05rem;
    border-radius: 19px;
  }

  .result-main {
    flex-direction: column;
    align-items: flex-start;
    gap: 0.85rem;
  }

  .result-score {
    align-items: flex-start;
    text-align: left;
  }

  .compare-card {
    padding: 0.95rem 0.9rem 0.85rem;
    border-radius: 17px;
  }

  .compare-header {
    display: none;
  }

  .compare-row {
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas:
      "model prob"
      "feature verdict";
    gap: 0.4rem 0.6rem;
    padding: 0.6rem 0.65rem;
  }

  .compare-model {
    grid-area: model;
    align-self: center;
  }

  .compare-prob {
    grid-area: prob;
    align-self: center;
    font-size: 0.9rem;
  }

  .feature-cell {
    grid-area: feature;
    align-self: center;
  }

  .verdict-cell {
    grid-area: verdict;
    align-self: center;
    justify-content: flex-end;
  }

  .explain-card {
    padding: 0.95rem 0.9rem 0.85rem;
    border-radius: 17px;
  }

  .explain-math {
    padding: 0.7rem 0.7rem 0.65rem;
  }

  .contrib-header {
    display: none;
  }

  .contrib-table {
    gap: 0;
    margin-top: 0.65rem;
  }

  .contrib-row.term-row {
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas:
      "term contrib"
      "meta meta";
    gap: 0.22rem 0.6rem;
    padding: 0.58rem 0.2rem;
    border-radius: 0;
    border-bottom: 1px dashed #ece3d7;
  }

  .contrib-row.term-row .contrib-term {
    align-self: center;
  }

  .contrib-row.term-row .contrib-meta {
    grid-area: meta;
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.15rem 0.85rem;
  }

  .contrib-row.term-row .contrib-x,
  .contrib-row.term-row .contrib-w {
    text-align: left;
    font-size: 0.78rem;
  }

  .contrib-row.term-row .contrib-x::before {
    content: "x = ";
    color: #8a8176;
  }

  .contrib-row.term-row .contrib-w::before {
    content: "w = ";
    color: #8a8176;
  }

  .contrib-row.base-row,
  .contrib-row.other-row,
  .contrib-row.total-row {
    padding: 0.55rem 0.4rem;
  }

  .contrib-row.total-row {
    margin-top: 0.35rem;
  }
}

@media (prefers-reduced-motion: reduce) {
  .result-card,
  .result-meter span,
  .stButton button {
    animation: none !important;
    transition: none !important;
  }
}
</style>
"""


def inject_styles() -> None:
    """Chèn CSS tùy chỉnh cho giao diện."""
    st.markdown(STYLES, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang tải 4 mô hình…")
def load_models() -> dict[tuple[str, str], Any]:
    """Nạp 4 pipeline đã huấn luyện sẵn và giữ chúng trong bộ nhớ đệm."""
    return {
        key: joblib.load(MODEL_DIR / filename)
        for key, filename in MODEL_FILES.items()
    }


def fill_example(example: str) -> None:
    """Điền câu ví dụ vào ô nhập trước khi giao diện được vẽ lại."""
    st.session_state["comment_text"] = example


def format_percent(value: float) -> str:
    """Định dạng xác suất 0–1 thành phần trăm kiểu Việt Nam (dấu phẩy)."""
    percent = min(max(value, 0.0), 1.0) * 100.0
    return f"{percent:.2f}".replace(".", ",") + "%"


def format_signed(value: float, digits: int = 4) -> str:
    """Định dạng số có dấu, dùng dấu phẩy thập phân kiểu Việt Nam."""
    rounded = round(value, digits)
    if abs(rounded) < 0.5 * (10 ** -digits):
        rounded = 0.0
    return f"{rounded:+.{digits}f}".replace(".", ",")


def format_feature_value(value: float, feature_key: str) -> str:
    """Định dạng giá trị đặc trưng: số đếm gọn cho BoW, 4 chữ số cho TF-IDF."""
    if feature_key == "bow" and abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4f}".replace(".", ",")


def sigmoid(score: float) -> float:
    """Hàm sigmoid ổn định số học cho mọi giá trị điểm."""
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp_score = math.exp(score)
    return exp_score / (1.0 + exp_score)


def build_explanation(
    processed: str,
    model: Any,
    feature_key: str,
    max_terms_per_side: int = EXPLANATION_MAX_TERMS,
) -> dict[str, Any]:
    """Tính điểm, xác suất và đóng góp của từng đặc trưng cho một pipeline."""
    vec = model.named_steps["vec"]
    clf = model.named_steps["clf"]
    vector = vec.transform([processed])

    if hasattr(clf, "coef_"):
        kind = "logreg"
        weights = clf.coef_[0]
        base = float(clf.intercept_[0])
        base_label = "hệ số chặn"
    elif hasattr(clf, "feature_log_prob_"):
        kind = "nb"
        classes = [int(label) for label in model.classes_]
        positive_index = classes.index(1)
        negative_index = classes.index(0)
        weights = (
            clf.feature_log_prob_[positive_index]
            - clf.feature_log_prob_[negative_index]
        )
        base = float(
            clf.class_log_prior_[positive_index]
            - clf.class_log_prior_[negative_index]
        )
        base_label = "chênh lệch log prior"
    else:
        raise ValueError("Không hỗ trợ giải thích cho loại mô hình này.")

    dense = vector.toarray()[0] if hasattr(vector, "toarray") else vector[0]
    feature_names = vec.get_feature_names_out()
    positive_terms: list[dict[str, Any]] = []
    negative_terms: list[dict[str, Any]] = []
    sum_positive = 0.0
    sum_negative = 0.0

    for index in vector.nonzero()[1]:
        feature_value = float(dense[index])
        weight = float(weights[index])
        contribution = feature_value * weight
        if abs(contribution) <= 1e-12:
            continue

        term = {
            "term": str(feature_names[index]),
            "feature_value": feature_value,
            "weight": weight,
            "contribution": contribution,
        }
        if contribution > 0:
            positive_terms.append(term)
            sum_positive += contribution
        else:
            negative_terms.append(term)
            sum_negative += contribution

    positive_terms.sort(key=lambda item: item["contribution"], reverse=True)
    negative_terms.sort(key=lambda item: item["contribution"])
    sum_contributions = sum_positive + sum_negative

    return {
        "kind": kind,
        "feature_key": feature_key,
        "base": base,
        "base_label": base_label,
        "sum_contributions": sum_contributions,
        "sum_positive": sum_positive,
        "sum_negative": sum_negative,
        "score": sum_contributions + base,
        "positive_terms": positive_terms[:max_terms_per_side],
        "negative_terms": negative_terms[:max_terms_per_side],
        "positive_total": len(positive_terms),
        "negative_total": len(negative_terms),
    }


def predict_all_models(
    processed: str,
    models: dict[tuple[str, str], Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Dự đoán bằng cả 4 tổ hợp trên cùng văn bản đã tiền xử lý."""
    results: dict[tuple[str, str], dict[str, Any]] = {}

    for key in MODEL_ORDER:
        model = models[key]
        prediction = int(model.predict([processed])[0])
        probabilities = model.predict_proba([processed])[0]
        probability_by_class = {
            int(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }

        if prediction not in LABELS or prediction not in probability_by_class:
            raise ValueError("Mô hình trả về nhãn không hợp lệ.")

        results[key] = {
            "label": LABELS[prediction],
            "tone": TONES[prediction],
            "confidence": probability_by_class[prediction],
        }

    return results


def render_result(
    label: str,
    tone: str,
    confidence: float,
    processed_text: str,
    combo_label: str,
) -> None:
    """Hiển thị kết quả của tổ hợp đang chọn, kèm văn bản sau tiền xử lý."""
    percent = min(max(confidence, 0.0), 1.0) * 100.0
    percent_text = format_percent(confidence)
    safe_processed = escape(processed_text)
    safe_combo = escape(combo_label)

    card_html = f"""
<div class="result-card {tone}" role="status" aria-live="polite">
  <div class="result-main">
    <div class="result-copy">
      <span class="result-overline">Kết quả dự đoán · {safe_combo}</span>
      <span class="result-label"><span class="result-dot" aria-hidden="true"></span>{label}</span>
    </div>
    <div class="result-score">
      <span class="result-prob">{percent_text}</span>
      <span class="result-caption">xác suất của nhãn được dự đoán</span>
    </div>
  </div>
  <div class="result-meter" role="progressbar" aria-label="Xác suất của nhãn được dự đoán" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent:.2f}">
    <span style="width: {percent:.2f}%"></span>
  </div>
  <div class="result-foot">
    <span class="processed-label">Văn bản sau tiền xử lý</span>
    <code class="processed-text">{safe_processed}</code>
  </div>
</div>
"""
    st.markdown(card_html, unsafe_allow_html=True)


def render_comparison(
    results: dict[tuple[str, str], dict[str, Any]],
    selected_key: tuple[str, str],
) -> None:
    """Hiển thị bảng so sánh kết quả của cả 4 tổ hợp, làm nổi tổ hợp đang chọn."""
    rows = []

    for key in MODEL_ORDER:
        model_key, feature_key = key
        result = results[key]
        tone = result["tone"]
        is_selected = key == selected_key
        row_class = "compare-row selected" if is_selected else "compare-row"
        selected_tag = '<span class="selected-tag">Đang chọn</span>' if is_selected else ""

        rows.append(
            f'<div class="{row_class}" role="row">'
            f'<span class="compare-model" role="cell">{MODEL_LABELS[model_key]} '
            f'<span class="mini-badge">{MODEL_BADGES[model_key]}</span>{selected_tag}</span>'
            f'<span class="feature-cell" role="cell">'
            f'<span class="feature-badge">{FEATURE_BADGES[feature_key]}</span></span>'
            f'<span class="verdict-cell" role="cell"><span class="verdict-badge {tone}">'
            f'<span class="verdict-dot" aria-hidden="true"></span>{result["label"]}</span></span>'
            f'<span class="compare-prob {tone}" role="cell">{format_percent(result["confidence"])}</span>'
            "</div>"
        )

    comparison_html = f"""
<div class="compare-card" role="region" aria-label="So sánh 4 tổ hợp mô hình và đặc trưng">
  <div class="compare-head">
    <div class="compare-title">So sánh 4 tổ hợp</div>
    <div class="compare-sub">Cùng bình luận · Cùng văn bản sau tiền xử lý</div>
  </div>
  <div class="compare-table" role="table" aria-label="Kết quả của 4 tổ hợp mô hình và đặc trưng">
    <div class="compare-row compare-header" role="row">
      <span role="columnheader">Mô hình</span>
      <span role="columnheader">Đặc trưng</span>
      <span role="columnheader">Dự đoán</span>
      <span class="compare-prob-head" role="columnheader">Xác suất</span>
    </div>
    {"".join(rows)}
  </div>
</div>
"""
    st.markdown(comparison_html, unsafe_allow_html=True)


def render_explanation(
    label: str,
    explanation: dict[str, Any],
    combo_label: str,
) -> None:
    """Hiển thị công thức, xác suất hai lớp và đóng góp của từng đặc trưng."""
    kind = explanation["kind"]
    feature_key = explanation["feature_key"]
    base = explanation["base"]
    sum_contributions = explanation["sum_contributions"]
    score = explanation["score"]
    positive_terms = explanation["positive_terms"]
    negative_terms = explanation["negative_terms"]

    p_positive = sigmoid(score)
    p_negative = 1.0 - p_positive
    p_positive_text = format_percent(p_positive)
    p_negative_text = format_percent(p_negative)

    if kind == "logreg":
        score_symbol = "z"
        positive_formula = "P(Tích cực) = sigmoid(z)"
        base_label = "Hệ số chặn b"
        total_label = "Tổng điểm z"
        formula_definition = "z = b + Σ wᵢ·xᵢ"
        weight_note = "w là trọng số của đặc trưng trong hồi quy logistic; "
    else:
        score_symbol = "Δ"
        positive_formula = "P(Tích cực) = sigmoid(Δ)"
        base_label = "Chênh lệch log prior"
        total_label = "Tổng Δ"
        formula_definition = (
            "Δ = (log prior Tích cực - log prior Tiêu cực) + "
            "Σ xᵢ·[log P(xᵢ | Tích cực) - log P(xᵢ | Tiêu cực)]"
        )
        weight_note = (
            "w = log P(đặc trưng | Tích cực) - log P(đặc trưng | Tiêu cực); "
        )

    if feature_key == "tfidf":
        feature_note = "x là giá trị TF-IDF của từ/cụm từ"
    else:
        feature_note = "x là số lần xuất hiện (BoW) của từ/cụm từ"

    formula_html = (
        f'<code class="math-code">{formula_definition}</code>'
        f'<code class="math-code">{score_symbol} = '
        f"{format_signed(base)} + ({format_signed(sum_contributions)}) = "
        f"{format_signed(score)}</code>"
    )

    shown_terms = sorted(
        positive_terms + negative_terms,
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )

    term_rows: list[str] = []
    for term in shown_terms:
        is_bigram = " " in term["term"]
        kind_class = "term-kind bigram" if is_bigram else "term-kind"
        kind_text = "cụm 2 từ" if is_bigram else "từ"
        tone = "positive" if term["contribution"] > 0 else "negative"
        term_rows.append(
            '<div class="contrib-row term-row" role="row">'
            f'<span class="contrib-term" role="cell">'
            f'<span class="term-text">{escape(term["term"])}</span>'
            f'<span class="{kind_class}">{kind_text}</span></span>'
            '<div class="contrib-meta">'
            f'<span class="contrib-x" role="cell">'
            f'{format_feature_value(term["feature_value"], feature_key)}</span>'
            f'<span class="contrib-w" role="cell">{format_signed(term["weight"])}</span>'
            "</div>"
            f'<span class="contrib-value {tone}" role="cell">'
            f'{format_signed(term["contribution"])}</span>'
            "</div>"
        )

    shown_positive_sum = sum((item["contribution"] for item in positive_terms), 0.0)
    shown_negative_sum = sum((item["contribution"] for item in negative_terms), 0.0)
    other_count = (explanation["positive_total"] - len(positive_terms)) + (
        explanation["negative_total"] - len(negative_terms)
    )
    other_sum = sum_contributions - shown_positive_sum - shown_negative_sum

    if other_count > 0:
        other_tone = "positive" if other_sum >= 0 else "negative"
        term_rows.append(
            '<div class="contrib-row other-row" role="row">'
            f'<span class="contrib-term" role="cell">'
            f"Đặc trưng còn lại ({other_count})</span>"
            f'<span class="contrib-value {other_tone}" role="cell">'
            f"{format_signed(other_sum)}</span>"
            "</div>"
        )

    base_tone = "positive" if base >= 0 else "negative"
    score_tone = "positive" if score >= 0 else "negative"
    term_rows.append(
        '<div class="contrib-row base-row" role="row">'
        f'<span class="contrib-term" role="cell">{base_label}</span>'
        f'<span class="contrib-value {base_tone}" role="cell">'
        f"{format_signed(base)}</span>"
        "</div>"
        '<div class="contrib-row total-row" role="row">'
        f'<span class="contrib-term" role="cell">{total_label}</span>'
        f'<span class="contrib-value {score_tone}" role="cell">'
        f"{format_signed(score)}</span>"
        "</div>"
    )

    if p_positive > 0.5:
        comparator = "&gt; 50%"
        tie_suffix = ""
    elif p_positive < 0.5:
        comparator = "&lt; 50%"
        tie_suffix = ""
    else:
        comparator = "= 50%"
        tie_suffix = " (hòa 50%, mô hình mặc định xếp vào Tiêu cực)"

    label_tone = "verdict-positive" if label == LABELS[1] else "verdict-negative"

    margin_points = abs(p_positive - 0.5) * 100.0
    caution_html = ""
    if margin_points < NEAR_THRESHOLD_POINTS:
        margin_text = f"{margin_points:.2f}".replace(".", ",")
        caution_html = (
            '<p class="explain-caution">Sát ngưỡng 50%: P(Tích cực) chỉ cách ngưỡng '
            f"{margin_text} điểm phần trăm, nên đây là dự đoán kém chắc chắn và có thể "
            "đổi nhãn khi thay đổi mô hình hoặc đặc trưng.</p>"
        )

    notes: list[str] = []
    if not shown_terms:
        notes.append(
            "Không có đặc trưng nào của câu xuất hiện trong từ vựng của mô hình, "
            "nên điểm số chỉ còn lại phần cơ sở."
        )
    notes.append(
        f"{weight_note}{feature_note}. Đóng góp = x·w: dương (xanh) đẩy về Tích cực, "
        "âm (đỏ) đẩy về Tiêu cực."
    )
    if other_count > 0:
        notes.append(
            f"Hiển thị tối đa {EXPLANATION_MAX_TERMS} đóng góp mạnh nhất cho mỗi phía; "
            f"{other_count} đặc trưng còn lại được gộp chung."
        )
    notes.append("Số liệu đã làm tròn 4 chữ số thập phân.")
    safe_note = escape(" ".join(notes))

    explanation_html = f"""
<div class="explain-card" role="region" aria-label="Giải thích vì sao mô hình dự đoán như vậy">
  <div class="explain-head">
    <div class="explain-title">Vì sao dự đoán như vậy?</div>
    <div class="explain-sub">{escape(combo_label)} · Đóng góp vào P(Tích cực)</div>
  </div>
  <div class="explain-math">
    <div class="math-line">
      <span class="math-label">Công thức</span>
      <div class="math-values">{formula_html}</div>
    </div>
    <div class="math-line">
      <span class="math-label">Xác suất</span>
      <div class="prob-chips">
        <span class="prob-chip positive"><span class="prob-chip-name">{positive_formula}</span><strong>{p_positive_text}</strong></span>
        <span class="prob-chip negative"><span class="prob-chip-name">P(Tiêu cực) = 1 - P(Tích cực)</span><strong>{p_negative_text}</strong></span>
      </div>
    </div>
    <p class="explain-verdict">Vì P(Tích cực) = <strong>{p_positive_text}</strong> {comparator} nên mô hình xếp câu này vào <strong class="{label_tone}">{escape(label)}</strong>.{tie_suffix}</p>
    {caution_html}
  </div>
  <div class="contrib-table" role="table" aria-label="Đóng góp của từng đặc trưng vào xác suất Tích cực">
    <div class="contrib-row contrib-header" role="row">
      <span role="columnheader">Đặc trưng</span>
      <span role="columnheader">Giá trị x</span>
      <span role="columnheader">Trọng số w</span>
      <span role="columnheader">Đóng góp x·w</span>
    </div>
    {"".join(term_rows)}
  </div>
  <p class="explain-note">{safe_note}</p>
</div>
"""
    st.markdown(explanation_html, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Phân tích cảm xúc bình luận phim",
        page_icon="🎬",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    inject_styles()
    models = load_models()

    if "comment_text" not in st.session_state:
        st.session_state["comment_text"] = ""
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    st.markdown(HERO_HTML, unsafe_allow_html=True)

    with st.container(border=True, key="input_card"):
        raw_text = st.text_area(
            "Bình luận tiếng Anh",
            key="comment_text",
            height=112,
            placeholder="Ví dụ: The acting was brilliant and the story moved me.",
        ) or ""

        st.markdown(
            '<div class="examples-title">Hoặc bấm một ví dụ để điền nhanh</div>',
            unsafe_allow_html=True,
        )

        for row_start in range(0, len(EXAMPLES), 2):
            columns = st.columns(2, gap="small")
            for column, index in zip(columns, range(row_start, row_start + 2)):
                with column:
                    if index < len(EXAMPLES):
                        st.button(
                            EXAMPLES[index],
                            key=f"example_{index}",
                            on_click=fill_example,
                            args=(EXAMPLES[index],),
                            width="stretch",
                        )

        st.markdown(
            '<div class="config-title">Chọn mô hình và đặc trưng</div>',
            unsafe_allow_html=True,
        )

        config_columns = st.columns(2, gap="small")
        with config_columns[0]:
            selected_model = st.segmented_control(
                "Mô hình",
                options=list(MODEL_OPTIONS),
                default=DEFAULT_MODEL,
                format_func=MODEL_OPTIONS.get,
                key="model_choice",
                required=True,
                width="stretch",
            ) or DEFAULT_MODEL

        with config_columns[1]:
            selected_feature = st.segmented_control(
                "Đặc trưng",
                options=list(FEATURE_OPTIONS),
                default=DEFAULT_FEATURE,
                format_func=FEATURE_OPTIONS.get,
                key="feature_choice",
                required=True,
                width="stretch",
            ) or DEFAULT_FEATURE

        predict_clicked = st.button(
            "Dự đoán",
            key="predict_button",
            type="primary",
            icon=":material/auto_awesome:",
            width="stretch",
        )

    if predict_clicked:
        if not raw_text.strip():
            st.session_state["last_prediction"] = None
            st.warning("Vui lòng nhập bình luận tiếng Anh trước khi dự đoán.")
        else:
            processed = preprocess_text(raw_text)

            if not processed.strip():
                st.session_state["last_prediction"] = None
                st.warning(
                    "Không còn từ nào sau tiền xử lý (văn bản chỉ gồm dấu câu, "
                    "khoảng trắng hoặc từ dừng). Hãy nhập một bình luận khác."
                )
            else:
                try:
                    results = predict_all_models(processed, models)
                except ValueError as exc:
                    st.session_state["last_prediction"] = None
                    st.error(str(exc))
                else:
                    st.session_state["last_prediction"] = {
                        "raw_text": raw_text,
                        "processed": processed,
                        "results": results,
                    }

    prediction_state = st.session_state.get("last_prediction")
    if prediction_state is not None and prediction_state["raw_text"] == raw_text:
        selected_key = (selected_model, selected_feature)
        selected_result = prediction_state["results"][selected_key]
        combo_label = f"{MODEL_LABELS[selected_model]} + {FEATURE_BADGES[selected_feature]}"

        render_result(
            selected_result["label"],
            selected_result["tone"],
            selected_result["confidence"],
            prediction_state["processed"],
            combo_label,
        )
        render_comparison(prediction_state["results"], selected_key)
        explanation = build_explanation(
            prediction_state["processed"],
            models[selected_key],
            selected_feature,
        )
        render_explanation(selected_result["label"], explanation, combo_label)

    st.markdown(
        '<div class="footer-note">4 mô hình chạy cục bộ · Kết quả chỉ mang tính tham khảo</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
