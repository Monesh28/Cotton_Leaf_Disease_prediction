"""Look & feel for the Streamlit app: colour themes, CSS and small HTML builders.

Pure-Python helpers (no Streamlit import) so they can be unit-tested.
All user/CSV text is HTML-escaped. HTML strings contain no blank lines or leading
indentation, because Markdown would otherwise treat them as code blocks.
"""
import html

from PIL import Image

from . import config

# colour theme per class: main colour, soft background, emoji
CLASS_THEME = {
    "bacterial_blight": {"color": "#e65100", "bg": "#fff3e0", "icon": "🦠"},
    "healthy":          {"color": "#2e7d32", "bg": "#e8f5e9", "icon": "✅"},
    "fussarium_wilt":   {"color": "#7b1fa2", "bg": "#f3e5f5", "icon": "🥀"},
    "curl_virus":       {"color": "#0277bd", "bg": "#e1f5fe", "icon": "🌀"},
}
DEFAULT_THEME = {"color": "#455a64", "bg": "#eceff1", "icon": "🌿"}
_DISPLAY_TO_LABEL = {v: k for k, v in config.DISPLAY_NAMES.items()}


def theme_for(label_or_display: str) -> dict:
    label = _DISPLAY_TO_LABEL.get(label_or_display, label_or_display)
    return CLASS_THEME.get(label, DEFAULT_THEME)


def e(text) -> str:
    """Escape text and keep line breaks."""
    return html.escape(str(text)).replace("\n", "<br>")


def global_css() -> str:
    return """<style>
.stApp {background:#f4f7f3;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
[data-testid="stSidebar"] {background:#e8efe8;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(120deg,#1b5e20 0%,#2e7d32 40%,#00897b 100%);
 border-radius: 12px; padding: 1.5rem 1.8rem; color: #fff; margin-bottom: 1.2rem;
 box-shadow: 0 8px 24px rgba(27,94,32,.18);}
.hero h1 {margin:0; font-size: 2rem; color:#fff; font-weight: 800;}
.hero p {margin:.35rem 0 0 0; font-size:1.08rem; opacity:.95;}
.chip-row {margin-top:.9rem;}
.chip {display:inline-block; background:rgba(255,255,255,.2); border:1px solid rgba(255,255,255,.4);
 border-radius:8px; padding:.2rem .8rem; margin:.15rem .3rem .15rem 0; font-size:.85rem;}
.section-title {font-size:1.35rem; font-weight:800; margin:1.4rem 0 .6rem 0; color:#1b5e20;
 border-left:6px solid #43a047; padding-left:.7rem;}
.card {background:#fff; border-radius:8px; padding:1rem 1.15rem; margin-bottom:.75rem;
 box-shadow:0 2px 10px rgba(20,55,30,.06); border-top:4px solid #43a047;}
.card h4 {margin:0 0 .5rem 0; font-size:1.05rem;}
.card p {margin:0; line-height:1.55; color:#263238; font-size:.97rem;}
.card.treatment {border-top-color:#43a047;} .card.treatment h4 {color:#2e7d32;}
.card.pesticide {border-top-color:#fb8c00;} .card.pesticide h4 {color:#ef6c00;}
.card.precaution {border-top-color:#e53935;} .card.precaution h4 {color:#c62828;}
.card.source {border-top-color:#1e88e5;} .card.source h4 {color:#1565c0;}
.card.source p {font-size:.88rem; color:#455a64;}
.result-card {border-radius:10px; padding:1.2rem 1.35rem; color:#1b1b1b; box-shadow:0 4px 14px rgba(0,0,0,.08);}
.result-card .label {font-size:.85rem; text-transform:uppercase; letter-spacing:1px; opacity:.75;}
.result-card .disease {font-size:2rem; font-weight:800; line-height:1.15; margin:.15rem 0 .6rem 0;}
.result-card .conf {font-size:1.15rem; font-weight:700;}
.bar-track {background:rgba(0,0,0,.10); border-radius:999px; height:14px; margin-top:.4rem; overflow:hidden;}
.bar-fill {height:14px; border-radius:999px;}
.prob-row {display:flex; align-items:center; margin:.35rem 0;}
.prob-name {width:130px; font-size:.9rem; font-weight:600; color:#37474f;}
.prob-track {flex:1; background:#eceff1; border-radius:999px; height:12px; overflow:hidden; margin:0 .7rem;}
.prob-fill {height:12px; border-radius:999px;}
.prob-val {width:60px; text-align:right; font-size:.88rem; color:#37474f; font-weight:600;}
.steps {display:flex; flex-wrap:wrap; gap:.5rem; margin:.4rem 0 1rem 0;}
.step {background:#fff; border-radius:999px; padding:.3rem .9rem; font-size:.85rem; font-weight:600;
 color:#2e7d32; border:2px solid #a5d6a7;}
.cam-title {text-align:center; font-weight:700; margin:.3rem 0; padding:.35rem; border-radius:10px; color:#fff;}
.disclaimer {background:#fff8e1; border:2px solid #ffca28; border-radius:14px; padding:.9rem 1.2rem;
 color:#5d4037; font-size:.93rem; margin-top:1rem;}
.stButton>button, .stFormSubmitButton>button {border-radius:12px; font-weight:700;}
.stTabs [data-baseweb="tab"] {font-weight:700; font-size:1.02rem;}
[data-testid="stFileUploader"] section {border:2px dashed #43a047; border-radius:10px; background:#ffffffcc;}
@media (max-width:640px) {
 .block-container {padding-left:1rem; padding-right:1rem;}
 .hero {padding:1.15rem 1.2rem;}
 .hero h1 {font-size:1.55rem;}
 .prob-name {width:105px; flex:0 0 105px; font-size:.82rem;}
 .prob-track {margin:0 .4rem;}
 .prob-val {width:52px; font-size:.82rem;}
}
</style>"""


def hero_html(title: str, subtitle: str, chips=()) -> str:
    chip_html = "".join(f'<span class="chip">{e(c)}</span>' for c in chips)
    row = f'<div class="chip-row">{chip_html}</div>' if chip_html else ""
    return f'<div class="hero"><h1>🌿 {e(title)}</h1><p>{e(subtitle)}</p>{row}</div>'


def section_title(text: str) -> str:
    return f'<div class="section-title">{e(text)}</div>'


def result_card_html(label: str, display_name: str, confidence: float) -> str:
    t = theme_for(label)
    pct = max(0.0, min(100.0, confidence * 100))
    return (f'<div class="result-card" style="background:{t["bg"]};border-left:10px solid {t["color"]}">'
            f'<div class="label">Predicted disease</div>'
            f'<div class="disease" style="color:{t["color"]}">{t["icon"]} {e(display_name)}</div>'
            f'<div class="conf">Confidence: {pct:.2f}%</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.2f}%;background:{t["color"]}"></div></div>'
            f'</div>')


def probability_bars_html(probabilities: dict) -> str:
    rows = []
    for name, p in sorted(probabilities.items(), key=lambda kv: -kv[1]):
        pct = max(0.0, min(100.0, p * 100))
        color = theme_for(name)["color"]
        rows.append(f'<div class="prob-row"><span class="prob-name">{e(config.display_name(name))}</span>'
                    f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.2f}%;background:{color}"></div></div>'
                    f'<span class="prob-val">{pct:.1f}%</span></div>')
    return "".join(rows)


def steps_html(steps) -> str:
    return '<div class="steps">' + "".join(f'<span class="step">✔ {e(s)}</span>' for s in steps) + "</div>"


def info_card_html(title: str, body: str, kind: str) -> str:
    assert kind in {"treatment", "pesticide", "precaution", "source"}
    return f'<div class="card {kind}"><h4>{e(title)}</h4><p>{e(body)}</p></div>'


def cam_title_html(text: str, color: str) -> str:
    return f'<div class="cam-title" style="background:{color}">{e(text)}</div>'


def feature_html(title: str, text: str) -> str:
    return f'<div class="feature"><b>{e(title)}</b><br>{e(text)}</div>'


def disclaimer_html() -> str:
    return f'<div class="disclaimer">⚠️ <b>Disclaimer:</b> {e(config.DISCLAIMER)}</div>'


def upscale(img: Image.Image, size: int = 360) -> Image.Image:
    """Enlarge a small image for nicer display (display only, not used by the model)."""
    return img.resize((size, size), Image.Resampling.LANCZOS)
