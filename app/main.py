import sys
from html import escape
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from streamlit_js_eval import get_geolocation
except ImportError:
    get_geolocation = None

from src.bmkg_loader import (
    CITY_KECAMATAN_PRESETS,
    INDONESIA_MAJOR_CITIES,
    fetch_bmkg_with_status,
    resolve_bmkg_adm4,
)
from src.data_loader import (
    fetch_open_meteo_current,
    reverse_geocode_indonesia,
    search_indonesia_locations,
    search_kecamatan_in_city,
)
from src.models import predict_next_hours
from src.scoring import VALID_PERSONAS, calculate_activity_score


st.set_page_config(
    page_title="UdaRain — Indeks Aktivitas Luar Ruang Indonesia",
    page_icon="U",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet semantik kalem (sage, amber hangat, terracotta) — tanpa neon/gradasi
SEMANTIC_PALETTE = {
    "Baik": {
        "text": "#2B6247",
        "bg": "#F1F7F4",
        "border": "#CBE0D5",
        "bar": "#3B7A5B",
    },
    "Sedang": {
        "text": "#8F5512",
        "bg": "#FDF7EE",
        "border": "#E8D3B3",
        "bar": "#B97423",
    },
    "Hindari": {
        "text": "#963B2D",
        "bg": "#FCF3F1",
        "border": "#E6C4BC",
        "bar": "#B44B3A",
    },
}

ACCENT_BLUE = "#1D4ED8"
ACCENT_BLUE_FILL = "rgba(29, 78, 216, 0.05)"
PRED_LINE_COLOR = "#4B5563"


def render_html(markup: str) -> None:
    """Merender HTML mentah tanpa indentasi berlebih agar tidak dianggap blok kode Markdown."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


@st.cache_data(ttl=1800, show_spinner=False)
def load_open_meteo(lat: float, lon: float) -> pd.DataFrame:
    return fetch_open_meteo_current(lat=lat, lon=lon, past_days=2, forecast_days=1)


@st.cache_data(ttl=1800, show_spinner=False)
def load_predictions(lat: float, lon: float, hours: int) -> pd.DataFrame:
    return predict_next_hours(lat=lat, lon=lon, hours=hours)


@st.cache_data(ttl=1800, show_spinner=False)
def load_bmkg(adm4_code: str) -> tuple[pd.DataFrame, str | None]:
    return fetch_bmkg_with_status(adm4_code=adm4_code)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search_locations(query: str) -> list[dict]:
    return search_indonesia_locations(query=query, count=8)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_kecamatan_in_city(city_name: str, admin1: str = "") -> list[dict]:
    return search_kecamatan_in_city(city_name=city_name, admin1=admin1, limit=15)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_reverse_geocode(lat: float, lon: float) -> dict:
    return reverse_geocode_indonesia(lat=lat, lon=lon)


def fmt(value, digits: int = 1, fallback: str = "—") -> str:
    try:
        if pd.isna(value):
            return fallback
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return fallback


def status_palette(status: str) -> dict[str, str]:
    return SEMANTIC_PALETTE.get(status, SEMANTIC_PALETTE["Sedang"])


def aqi_status_text(aqi_val) -> tuple[str, str]:
    try:
        val = float(aqi_val)
        if pd.isna(val):
            return "Belum tersedia", "#6B7280"
    except (TypeError, ValueError):
        return "Belum tersedia", "#6B7280"
    if val <= 50:
        return "Baik", SEMANTIC_PALETTE["Baik"]["text"]
    if val <= 100:
        return "Sedang", SEMANTIC_PALETTE["Sedang"]["text"]
    return "Tidak Sehat", SEMANTIC_PALETTE["Hindari"]["text"]


def make_trend_chart(
    df_hist: pd.DataFrame,
    df_pred: pd.DataFrame,
    column: str,
    pred_column: str,
    title: str,
    unit: str,
) -> go.Figure:
    """Grafik garis editorial bergaya publikasi data: tanpa grid vertikal, kurva 2px, fill halus."""
    fig = go.Figure()

    if not df_hist.empty and column in df_hist:
        hist = df_hist.dropna(subset=[column])
        fig.add_trace(
            go.Scatter(
                x=hist["time"],
                y=hist[column],
                mode="lines",
                name="Historis (Open-Meteo)",
                line={"color": ACCENT_BLUE, "width": 2, "shape": "spline", "smoothing": 0.75},
                fill="tozeroy",
                fillcolor=ACCENT_BLUE_FILL,
                hovertemplate=(
                    "<b>%{x|%d %b, %H:%M} WIB</b><br>"
                    f"Historis: %{{y:.1f}} {unit}<extra></extra>"
                ),
            )
        )

    if not df_pred.empty and pred_column in df_pred:
        pred = df_pred.dropna(subset=[pred_column])
        if not df_hist.empty and column in df_hist and not df_hist[column].dropna().empty:
            last_hist = df_hist.dropna(subset=[column]).iloc[-1]
            pred_x = [last_hist["time"], *pred["timestamp"].tolist()]
            pred_y = [last_hist[column], *pred[pred_column].tolist()]
        else:
            pred_x = pred["timestamp"].tolist()
            pred_y = pred[pred_column].tolist()

        fig.add_trace(
            go.Scatter(
                x=pred_x,
                y=pred_y,
                mode="lines+markers",
                name="Prediksi UdaRain",
                line={
                    "color": PRED_LINE_COLOR,
                    "width": 2,
                    "dash": "dot",
                    "shape": "spline",
                    "smoothing": 0.75,
                },
                marker={"size": 4.5, "color": "#FFFFFF", "line": {"color": PRED_LINE_COLOR, "width": 1.5}},
                hovertemplate=(
                    "<b>%{x|%d %b, %H:%M} WIB</b><br>"
                    f"Prediksi: %{{y:.1f}} {unit}<extra></extra>"
                ),
            )
        )

    if not df_hist.empty and column in df_hist:
        now_wib = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None)
        fig.add_vline(
            x=now_wib,
            line_width=1,
            line_dash="dash",
            line_color="#D1D5DB",
            annotation_text="Sekarang",
            annotation_position="top right",
            annotation_font={"size": 10, "color": "#6B7280", "family": "Inter, sans-serif"},
        )

    yaxis_cfg: dict = {
        "title": {"text": unit, "font": {"size": 11, "color": "#6B7280"}},
        "showgrid": True,
        "gridcolor": "#F1F5F9",
        "gridwidth": 1,
        "zeroline": False,
        "showline": False,
        "tickfont": {"size": 11, "color": "#6B7280"},
        "automargin": True,
    }

    if pred_column == "pred_temp":
        temp_vals = []
        if not df_hist.empty and column in df_hist:
            temp_vals.extend(pd.to_numeric(df_hist[column], errors="coerce").dropna().tolist())
        if not df_pred.empty and pred_column in df_pred:
            temp_vals.extend(pd.to_numeric(df_pred[pred_column], errors="coerce").dropna().tolist())
        if temp_vals:
            lo, hi = min(temp_vals), max(temp_vals)
            pad = max(1.8, (hi - lo) * 0.14)
            yaxis_cfg["range"] = [lo - pad, hi + pad]

    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 14, "color": "#111827", "family": "Plus Jakarta Sans, sans-serif"},
            "x": 0.0,
            "xanchor": "left",
        },
        height=320,
        margin={"l": 8, "r": 12, "t": 54, "b": 12},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "color": "#374151"},
        dragmode=False,
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": "#E5E7EB",
            "font": {"family": "Inter, sans-serif", "size": 12, "color": "#111827"},
        },
        legend={
            "orientation": "h",
            "y": 1.13,
            "x": 1.0,
            "xanchor": "right",
            "font": {"size": 11, "color": "#6B7280"},
            "bgcolor": "rgba(0,0,0,0)",
        },
        xaxis={
            "showgrid": False,
            "showline": True,
            "linecolor": "#E5E7EB",
            "linewidth": 1,
            "zeroline": False,
            "tickfont": {"size": 11, "color": "#6B7280"},
            "automargin": True,
        },
        yaxis=yaxis_cfg,
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _build_city_default_location(city_key: str) -> dict:
    """Membangun state lokasi default tingkat kecamatan pertama untuk sebuah kota besar."""
    city_info = INDONESIA_MAJOR_CITIES[city_key]
    kec_list = CITY_KECAMATAN_PRESETS.get(city_key, [])
    if kec_list:
        first_kec = kec_list[0]
        return {
            "name": first_kec["name"],
            "kecamatan": first_kec["name"],
            "city_key": city_key,
            "label": f"Kec. {first_kec['name']}, {city_info['admin2']}, {city_info['admin1']}",
            "admin1": city_info["admin1"],
            "admin2": city_info["admin2"],
            "lat": first_kec["lat"],
            "lon": first_kec["lon"],
            "adm4": first_kec["adm4"],
            "bmkg_station": f"{first_kec['name']}, {city_key}",
            "source": "preset",
        }
    return {**dict(city_info), "city_key": city_key, "kecamatan": "", "source": "preset"}


def apply_gps_coordinates(gps_lat: float, gps_lon: float) -> None:
    """Memproses koordinat GPS menjadi kecamatan/kota/provinsi Indonesia dan menyimpannya ke state."""
    lat_f = round(float(gps_lat), 4)
    lon_f = round(float(gps_lon), 4)
    resolved = cached_reverse_geocode(lat_f, lon_f)
    adm4, station = resolve_bmkg_adm4(
        name=resolved.get("name", ""),
        admin1=resolved.get("admin1", ""),
        admin2=resolved.get("admin2", ""),
        lat=lat_f,
        lon=lon_f,
    )
    matched_city_key = _match_major_city_key(
        resolved.get("admin2", ""),
        resolved.get("name", ""),
    )
    st.session_state["selected_location"] = {
        "name": resolved["name"],
        "kecamatan": resolved.get("kecamatan", ""),
        "city_key": matched_city_key,
        "label": resolved["label"],
        "admin1": resolved.get("admin1", "Indonesia"),
        "admin2": resolved.get("admin2", ""),
        "lat": lat_f,
        "lon": lon_f,
        "adm4": adm4,
        "bmkg_station": station,
        "source": "gps",
    }
    st.session_state["custom_adm4"] = ""
    st.session_state["gps_synced_notice"] = f"Lokasi disinkronkan via GPS: {resolved['label']}"
    for state_key in list(st.session_state.keys()):
        if state_key.startswith("kecamatan_select_") or state_key.startswith("dyn_kec_"):
            st.session_state.pop(state_key, None)


def init_location_state() -> None:
    """Inisialisasi state lokasi dan status sinkronisasi GPS."""
    if "selected_location" not in st.session_state:
        st.session_state["selected_location"] = _build_city_default_location("Depok")
    if "custom_adm4" not in st.session_state:
        st.session_state["custom_adm4"] = ""
    if "gps_sync_active" not in st.session_state:
        st.session_state["gps_sync_active"] = False
    if "gps_req_id" not in st.session_state:
        st.session_state["gps_req_id"] = 0
    if "gps_error_msg" not in st.session_state:
        st.session_state["gps_error_msg"] = ""


def _match_major_city_key(admin2: str, name: str = "") -> str | None:
    blob = f"{admin2} {name}".casefold()
    for city_key in INDONESIA_MAJOR_CITIES:
        if city_key.casefold() in blob:
            return city_key
    return None


def set_selected_location(loc_dict: dict) -> None:
    """Menyimpan lokasi aktif ke st.session_state dan mereset override ADM4 kustom."""
    st.session_state["selected_location"] = dict(loc_dict)
    st.session_state["custom_adm4"] = ""
    st.session_state["gps_sync_active"] = False
    st.session_state["gps_error_msg"] = ""
    st.session_state.pop("gps_synced_notice", None)


render_html(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
  --bg-canvas: #F8F9FA;
  --bg-surface: #FFFFFF;
  --bg-subtle: #F3F4F6;
  --border-hairline: #E5E7EB;
  --border-muted: #F1F5F9;
  --ink-primary: #111827;
  --ink-secondary: #374151;
  --ink-muted: #6B7280;
  --ink-faint: #9CA3AF;
  --accent: #1D4ED8;
  --accent-hover: #1E40AF;
  --accent-soft: #EFF6FF;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink-primary);
  -webkit-font-smoothing: antialiased;
}

.stApp {
  background-color: var(--bg-canvas);
}

[data-testid="stHeader"] {
  background-color: var(--bg-canvas);
  border-bottom: 1px solid var(--border-muted);
}

[data-testid="stSidebar"] {
  background-color: var(--bg-surface);
  border-right: 1px solid var(--border-hairline);
}

[data-testid="stSidebar"] .stCaption p {
  color: var(--ink-muted);
  font-size: 0.8rem;
}

.block-container {
  max-width: 1320px;
  padding: 2.5rem 2.75rem 4rem;
}

h1, h2, h3, h4 {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  color: var(--ink-primary);
  letter-spacing: -0.025em;
}

.tnum {
  font-variant-numeric: tabular-nums;
  font-feature-settings: "tnum" 1;
}

.label-caps {
  font-size: 0.6875rem;
  font-weight: 600;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--ink-muted);
  line-height: 1.4;
}

/* Header Halaman */
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  padding-bottom: 1.5rem;
  margin-bottom: 2rem;
  border-bottom: 1px solid var(--border-hairline);
}

.page-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: clamp(1.75rem, 2.6vw, 2.25rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--ink-primary);
  line-height: 1.15;
  margin: 0.35rem 0 0.35rem;
}

.page-subtitle {
  color: var(--ink-muted);
  font-size: 0.92rem;
  margin: 0;
  line-height: 1.5;
}

.coord-meta {
  text-align: right;
  font-size: 0.78rem;
  color: var(--ink-muted);
  line-height: 1.6;
  white-space: nowrap;
}

/* Permukaan Kartu Bersih (Hairline, Tanpa Shadow Berat) */
.hero-panel {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 10px;
  padding: 1.75rem 1.85rem;
  min-height: 316px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.hero-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.25rem 0.65rem;
  border-radius: 6px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  border: 1px solid transparent;
}

.status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  display: inline-block;
}

.hero-score-row {
  display: flex;
  align-items: baseline;
  gap: 0.6rem;
  margin: 1.25rem 0 0.75rem;
}

.hero-score-val {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: clamp(2.75rem, 4.5vw, 3.35rem);
  font-weight: 700;
  line-height: 1;
  letter-spacing: -0.04em;
  color: var(--ink-primary);
}

.hero-score-denom {
  font-size: 0.95rem;
  font-weight: 500;
  color: var(--ink-muted);
}

.progress-track {
  width: 100%;
  height: 5px;
  border-radius: 999px;
  background: var(--bg-subtle);
  overflow: hidden;
  margin-bottom: 1.1rem;
}

.progress-fill {
  height: 100%;
  border-radius: 999px;
}

.hero-reason {
  color: var(--ink-secondary);
  font-size: 0.93rem;
  line-height: 1.6;
  margin: 0 0 1.25rem;
}

.best-strip {
  border-top: 1px solid var(--border-muted);
  padding-top: 1rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
}

.best-time {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--ink-primary);
  margin-top: 0.15rem;
}

.best-score-badge {
  font-size: 0.82rem;
  font-weight: 600;
  padding: 0.3rem 0.65rem;
  border-radius: 6px;
  white-space: nowrap;
}

/* Grid Metrik 2x2 */
.metric-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  height: 100%;
}

.metric-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 10px;
  padding: 1.35rem 1.4rem;
  min-height: 151px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.metric-value {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: clamp(1.65rem, 2.4vw, 2.05rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--ink-primary);
  line-height: 1.15;
  margin: 0.6rem 0 0.4rem;
}

.metric-foot {
  font-size: 0.78rem;
  color: var(--ink-muted);
  line-height: 1.4;
}

/* Section Spacing */
.section-block {
  margin-top: 2.5rem;
  margin-bottom: 0.75rem;
}

.section-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink-primary);
  margin: 0.2rem 0 0;
}

/* Chart Container (Streamlit bordered container) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline) !important;
  border-radius: 10px !important;
  padding: 0.65rem 0.85rem 0.25rem !important;
}

/* Tabel Editorial Kohesif (Jadwal & Komparasi BMKG) */
.editorial-table {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 10px;
  overflow: hidden;
}

.table-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  padding: 1rem 1.4rem;
  background: #FCFCFD;
  border-bottom: 1px solid var(--border-hairline);
}

.table-toolbar-title {
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--ink-primary);
}

.table-toolbar-meta {
  font-size: 0.78rem;
  color: var(--ink-muted);
}

.schedule-head,
.schedule-row {
  display: grid;
  grid-template-columns: 112px 132px 76px 136px 128px 1fr;
  align-items: center;
  gap: 1rem;
  padding: 0.9rem 1.4rem;
}

.schedule-head {
  background: #FAFAFB;
  border-bottom: 1px solid var(--border-hairline);
}

.schedule-row {
  border-bottom: 1px solid var(--border-muted);
  font-size: 0.85rem;
  color: var(--ink-secondary);
}

.schedule-row:last-child {
  border-bottom: none;
}

.compare-head,
.compare-row {
  display: grid;
  grid-template-columns: 148px 1.1fr 1.1fr 132px;
  align-items: center;
  gap: 1.25rem;
  padding: 1rem 1.4rem;
}

.compare-head {
  background: #FAFAFB;
  border-bottom: 1px solid var(--border-hairline);
}

.compare-row {
  border-bottom: 1px solid var(--border-muted);
  font-size: 0.86rem;
  color: var(--ink-secondary);
}

.compare-row:last-child {
  border-bottom: none;
}

.cell-primary {
  font-weight: 600;
  color: var(--ink-primary);
  font-size: 0.9rem;
}

.cell-secondary {
  font-size: 0.78rem;
  color: var(--ink-muted);
  margin-top: 0.15rem;
  line-height: 1.45;
}

.inline-bar-wrap {
  display: flex;
  align-items: center;
  gap: 0.55rem;
}

.inline-bar-track {
  flex: 1;
  height: 4px;
  background: var(--bg-subtle);
  border-radius: 999px;
  overflow: hidden;
}

.inline-bar-fill {
  height: 100%;
  border-radius: 999px;
}

.delta-tag {
  display: inline-flex;
  align-items: center;
  padding: 0.25rem 0.55rem;
  border-radius: 6px;
  background: var(--bg-subtle);
  color: var(--ink-secondary);
  font-size: 0.78rem;
  font-weight: 600;
}

.notice-bar {
  background: #FDF7EE;
  border: 1px solid #E8D3B3;
  color: #8F5512;
  padding: 0.75rem 1rem;
  border-radius: 8px;
  font-size: 0.84rem;
  margin-bottom: 1rem;
}

.sync-bar {
  background: #F1F7F4;
  border: 1px solid #CBE0D5;
  color: #2B6247;
  padding: 0.65rem 0.9rem;
  border-radius: 8px;
  font-size: 0.82rem;
  margin-bottom: 1rem;
}

.empty-state {
  background: var(--bg-surface);
  border: 1px dashed #D1D5DB;
  border-radius: 10px;
  padding: 1.75rem;
  color: var(--ink-muted);
  font-size: 0.88rem;
  line-height: 1.6;
}

.footer-bar {
  margin-top: 3rem;
  padding-top: 1.25rem;
  border-top: 1px solid var(--border-hairline);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  color: var(--ink-muted);
  font-size: 0.78rem;
}

/* Override Kontrol Streamlit agar Menyatu dengan Sistem Desain */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 1.75rem;
  border-bottom: 1px solid var(--border-hairline);
  margin-bottom: 1.5rem;
}

div[data-testid="stTabs"] button[role="tab"] {
  padding: 0.65rem 0.1rem;
  color: var(--ink-muted);
  font-size: 0.88rem;
  font-weight: 500;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--ink-primary);
  font-weight: 600;
}

div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  background-color: var(--accent) !important;
  height: 2px !important;
}

div.stButton > button[kind="primary"] {
  background-color: var(--accent) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--accent) !important;
  border-radius: 8px;
  font-weight: 600;
  font-size: 0.84rem;
  box-shadow: none;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span {
  color: #FFFFFF !important;
}

div.stButton > button[kind="primary"]:hover {
  background-color: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
  color: #FFFFFF !important;
  box-shadow: none;
}

div.stButton > button[kind="secondary"] {
  background-color: var(--bg-surface) !important;
  color: var(--ink-secondary) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 8px;
  font-weight: 500;
  font-size: 0.82rem;
  box-shadow: none;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}

div.stButton > button[kind="secondary"] p,
div.stButton > button[kind="secondary"] span {
  color: var(--ink-secondary) !important;
}

div.stButton > button[kind="secondary"]:hover {
  background-color: var(--bg-canvas) !important;
  border-color: #CBD5E1 !important;
  color: var(--ink-primary) !important;
}

.sidebar-brand {
  margin-bottom: 1.1rem;
}

.sidebar-brand-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.35rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--ink-primary);
  margin: 0.2rem 0 0.25rem;
}

.sidebar-section-label {
  font-size: 0.6875rem;
  font-weight: 600;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin: 1.1rem 0 0.45rem;
}

.sidebar-meta-box {
  background: var(--bg-canvas);
  border: 1px solid var(--border-hairline);
  border-radius: 8px;
  padding: 0.8rem 0.9rem;
  margin-top: 1rem;
  font-size: 0.76rem;
  color: var(--ink-muted);
  line-height: 1.65;
}

@media (max-width: 900px) {
  .block-container {
    padding: 1.25rem 1rem 3rem;
  }
  .page-header {
    flex-direction: column;
    align-items: flex-start;
    gap: 0.5rem;
  }
  .coord-meta {
    text-align: left;
  }
  .schedule-head,
  .compare-head {
    display: none;
  }
  .schedule-row,
  .compare-row {
    grid-template-columns: 1fr;
    gap: 0.45rem;
  }
  .footer-bar {
    flex-direction: column;
    align-items: flex-start;
  }
}
</style>
"""
)

init_location_state()

# --- SIDEBAR: SINKRONISASI GPS, PENCARIAN ALAMAT/KECAMATAN & AKSES CEPAT ---
with st.sidebar:
    render_html(
        """
        <div class="sidebar-brand">
          <div class="label-caps">UdaRain</div>
          <div class="sidebar-brand-title">Indeks Luar Ruang</div>
          <p style="margin:0;color:#6B7280;font-size:0.82rem;line-height:1.5;">
            Prakiraan kualitas udara dan cuaca berbasis machine learning hingga tingkat kecamatan di seluruh Indonesia.
          </p>
        </div>
        """
    )

    # 1. Sinkronisasi Lokasi Pengguna (via streamlit-js-eval get_geolocation — tanpa redirect URL)
    if st.button("Sinkronkan Lokasi Saya (GPS)", width="stretch", type="secondary", key="btn_sync_gps"):
        st.session_state["gps_sync_active"] = True
        st.session_state["gps_req_id"] = int(st.session_state.get("gps_req_id", 0)) + 1
        st.session_state["gps_error_msg"] = ""

    if st.session_state.get("gps_sync_active"):
        if get_geolocation is None:
            st.session_state["gps_sync_active"] = False
            st.session_state["gps_error_msg"] = (
                "Library streamlit-js-eval belum terpasang. Jalankan pip install -r requirements.txt."
            )
        else:
            st.caption("Mengambil koordinat GPS dari perangkat Anda…")
            geo_data = get_geolocation(
                component_key=f"udarain_gps_eval_{st.session_state['gps_req_id']}"
            )
            if isinstance(geo_data, dict):
                coords = geo_data.get("coords")
                if (
                    isinstance(coords, dict)
                    and coords.get("latitude") is not None
                    and coords.get("longitude") is not None
                ):
                    st.session_state["gps_sync_active"] = False
                    st.session_state["gps_error_msg"] = ""
                    apply_gps_coordinates(float(coords["latitude"]), float(coords["longitude"]))
                    st.rerun()
                else:
                    st.session_state["gps_sync_active"] = False
                    st.session_state["gps_error_msg"] = (
                        "Izin lokasi ditolak atau koordinat tidak tersedia. Aktifkan lokasi browser/HP lalu coba lagi."
                    )
                    st.rerun()

    if st.session_state.get("gps_error_msg"):
        st.caption(st.session_state["gps_error_msg"])

    # 2. Pencarian Bebas (Kota / Kecamatan / Kelurahan / Alamat)
    render_html("<div class='sidebar-section-label'>Cari Kota, Kecamatan, atau Alamat</div>")
    search_query = st.text_input(
        "Cari kota, kecamatan, atau alamat",
        placeholder="Contoh: Medan Johor, Coblong, Cilandak…",
        label_visibility="collapsed",
        key="location_search_input",
    )

    if search_query and len(search_query.strip()) >= 2:
        try:
            search_results = cached_search_locations(search_query.strip())
        except Exception:
            search_results = []
            st.caption("Layanan pencarian lokasi tidak dapat dijangkau saat ini.")

        if search_results:
            option_labels = [item["label"] for item in search_results]
            chosen_label = st.selectbox(
                "Hasil pencarian",
                options=option_labels,
                label_visibility="collapsed",
                key="location_search_select",
            )
            if st.button("Gunakan Lokasi Ini", width="stretch", type="primary", key="apply_search_loc"):
                matched = next(item for item in search_results if item["label"] == chosen_label)
                resolved_adm4, resolved_station = resolve_bmkg_adm4(
                    name=matched["name"],
                    admin1=matched.get("admin1", ""),
                    admin2=matched.get("admin2", ""),
                    lat=matched["lat"],
                    lon=matched["lon"],
                )
                city_key = _match_major_city_key(matched.get("admin2", ""), matched.get("name", ""))
                set_selected_location(
                    {
                        "name": matched["name"],
                        "kecamatan": matched.get("kecamatan", ""),
                        "city_key": city_key,
                        "label": matched["label"],
                        "admin1": matched.get("admin1", ""),
                        "admin2": matched.get("admin2", ""),
                        "lat": matched["lat"],
                        "lon": matched["lon"],
                        "adm4": resolved_adm4,
                        "bmkg_station": resolved_station,
                        "source": "search",
                    }
                )
                st.rerun()
        else:
            st.caption("Tidak ada lokasi Indonesia yang cocok dengan kata kunci tersebut.")

    # 3. Akses Cepat 8 Kota Besar
    render_html("<div class='sidebar-section-label'>Akses Cepat Kota Besar</div>")
    active_loc = st.session_state["selected_location"]
    active_city_key = active_loc.get("city_key") or _match_major_city_key(
        active_loc.get("admin2", ""), active_loc.get("name", "")
    )
    quick_cities = list(INDONESIA_MAJOR_CITIES.keys())
    for row_start in range(0, len(quick_cities), 2):
        col_a, col_b = st.columns(2, gap="small")
        for col, city_name in zip((col_a, col_b), quick_cities[row_start : row_start + 2]):
            is_active = active_city_key == city_name
            with col:
                if st.button(
                    city_name,
                    key=f"quick_city_{city_name}",
                    width="stretch",
                    type="primary" if is_active else "secondary",
                ):
                    set_selected_location(_build_city_default_location(city_name))
                    st.rerun()

    # 4. Drilldown Kecamatan untuk Kota Aktif (Instant untuk 8 Kota Besar + Dinamis via OSM untuk kota lain)
    active_loc = st.session_state["selected_location"]
    active_city_key = active_loc.get("city_key") or _match_major_city_key(
        active_loc.get("admin2", ""), active_loc.get("name", "")
    )

    if active_city_key and active_city_key in CITY_KECAMATAN_PRESETS:
        kec_options = CITY_KECAMATAN_PRESETS[active_city_key]
        kec_names = [k["name"] for k in kec_options]
        current_kec = active_loc.get("kecamatan") or active_loc.get("name")
        is_exact_preset = current_kec in kec_names and active_loc.get("source") != "gps"

        if is_exact_preset:
            select_options = kec_names
            default_idx = kec_names.index(current_kec)
            active_sentinel = current_kec
        else:
            active_sentinel = f"{current_kec} (Aktif)"
            select_options = [active_sentinel, *kec_names]
            default_idx = 0

        render_html(f"<div class='sidebar-section-label'>Kecamatan di {escape(active_city_key)}</div>")
        selected_kec_name = st.selectbox(
            f"Pilih kecamatan di {active_city_key}",
            options=select_options,
            index=default_idx,
            label_visibility="collapsed",
            key=f"kecamatan_select_{active_city_key}",
        )
        if selected_kec_name != active_sentinel and selected_kec_name in kec_names:
            chosen_kec = next(k for k in kec_options if k["name"] == selected_kec_name)
            city_meta = INDONESIA_MAJOR_CITIES[active_city_key]
            set_selected_location(
                {
                    "name": chosen_kec["name"],
                    "kecamatan": chosen_kec["name"],
                    "city_key": active_city_key,
                    "label": f"Kec. {chosen_kec['name']}, {city_meta['admin2']}, {city_meta['admin1']}",
                    "admin1": city_meta["admin1"],
                    "admin2": city_meta["admin2"],
                    "lat": chosen_kec["lat"],
                    "lon": chosen_kec["lon"],
                    "adm4": chosen_kec["adm4"],
                    "bmkg_station": f"{chosen_kec['name']}, {active_city_key}",
                    "source": "kecamatan",
                }
            )
            st.rerun()
    elif active_loc.get("admin2") or active_loc.get("name"):
        city_for_lookup = (active_loc.get("admin2") or active_loc.get("name") or "").replace("Kota ", "").replace("Kabupaten ", "").strip()
        dyn_kec_list = cached_kecamatan_in_city(city_for_lookup, active_loc.get("admin1", ""))
        if dyn_kec_list:
            dyn_names = ["— Pilih kecamatan —"] + [k["name"] for k in dyn_kec_list]
            current_kec = active_loc.get("kecamatan", "")
            dyn_idx = dyn_names.index(current_kec) if current_kec in dyn_names else 0
            render_html(f"<div class='sidebar-section-label'>Kecamatan di {escape(city_for_lookup)}</div>")
            picked_dyn = st.selectbox(
                f"Pilih kecamatan di {city_for_lookup}",
                options=dyn_names,
                index=dyn_idx,
                label_visibility="collapsed",
                key=f"dyn_kec_{city_for_lookup}",
            )
            if picked_dyn != "— Pilih kecamatan —" and picked_dyn != current_kec:
                chosen = next(k for k in dyn_kec_list if k["name"] == picked_dyn)
                adm4, station = resolve_bmkg_adm4(
                    name=chosen["name"],
                    admin1=chosen.get("admin1", ""),
                    admin2=chosen.get("admin2", ""),
                    lat=chosen["lat"],
                    lon=chosen["lon"],
                )
                set_selected_location(
                    {
                        "name": chosen["name"],
                        "kecamatan": chosen["name"],
                        "city_key": None,
                        "label": chosen["label"],
                        "admin1": chosen.get("admin1", ""),
                        "admin2": chosen.get("admin2", ""),
                        "lat": chosen["lat"],
                        "lon": chosen["lon"],
                        "adm4": adm4,
                        "bmkg_station": station,
                        "source": "kecamatan",
                    }
                )
                st.rerun()

    st.divider()
    render_html("<div class='sidebar-section-label' style='margin-top:0'>Profil Aktivitas</div>")
    selected_persona = st.selectbox(
        "Aktivitas",
        list(VALID_PERSONAS),
        index=0,
        label_visibility="collapsed",
    )
    horizon_label = st.radio("Horizon prediksi", ["6 Jam", "12 Jam"], horizontal=True)
    horizon_hours = 6 if horizon_label == "6 Jam" else 12

    st.divider()
    if st.button("Perbarui Data", width="stretch", type="primary"):
        st.cache_data.clear()
        st.rerun()

    loc = st.session_state["selected_location"]
    effective_adm4 = (st.session_state.get("custom_adm4") or "").strip() or loc.get("adm4")
    bmkg_station_label = loc.get("bmkg_station") or (
        "Kode kustom" if st.session_state.get("custom_adm4") else "Tidak terpetakan"
    )
    render_html(
        f"""
        <div class="sidebar-meta-box tnum">
          <div><strong style="color:#111827">{escape(loc['label'])}</strong></div>
          <div>Koordinat: {float(loc['lat']):.4f}, {float(loc['lon']):.4f}</div>
          <div>Referensi BMKG: {escape(bmkg_station_label)}</div>
          <div>Kode ADM4: {escape(effective_adm4 or '—')}</div>
        </div>
        """
    )


# --- PENGAMBILAN DATA & INFERENSI MODEL ---
loc = st.session_state["selected_location"]
lat_val = float(loc["lat"])
lon_val = float(loc["lon"])
effective_adm4 = (st.session_state.get("custom_adm4") or "").strip() or loc.get("adm4")

now = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None)
df_raw = pd.DataFrame()
df_pred = pd.DataFrame()
df_bmkg = pd.DataFrame()
warnings: list[str] = []
bmkg_notice: str | None = None

try:
    with st.spinner("Memuat kondisi cuaca dan kualitas udara…"):
        df_raw = load_open_meteo(lat_val, lon_val)
except Exception as exc:
    warnings.append(f"Data Open-Meteo belum tersedia ({type(exc).__name__}).")

try:
    with st.spinner("Menjalankan model prediksi UdaRain…"):
        df_pred = load_predictions(lat_val, lon_val, horizon_hours)
except Exception as exc:
    warnings.append(
        f"Prediksi model belum tersedia ({type(exc).__name__}). Pastikan file model tersedia di direktori models/."
    )

if effective_adm4:
    try:
        df_bmkg, bmkg_warning = load_bmkg(effective_adm4)
        if bmkg_warning:
            bmkg_notice = bmkg_warning
    except Exception as exc:
        bmkg_notice = f"Data resmi BMKG belum dapat dimuat ({type(exc).__name__})."
        df_bmkg = pd.DataFrame()

if not df_raw.empty and "time" in df_raw:
    df_raw["time"] = pd.to_datetime(df_raw["time"], errors="coerce")
    df_hist = df_raw.loc[df_raw["time"].le(now)].tail(24).copy()
else:
    df_hist = pd.DataFrame()

if not df_pred.empty:
    df_pred["timestamp"] = pd.to_datetime(df_pred["timestamp"], errors="coerce")
    try:
        df_scored, best_hour_info = calculate_activity_score(df_pred, persona=selected_persona)
    except (ValueError, KeyError) as exc:
        warnings.append(f"Skor aktivitas tidak dapat dihitung ({exc}).")
        df_scored, best_hour_info = pd.DataFrame(), {}
else:
    df_scored, best_hour_info = pd.DataFrame(), {}


# --- HEADER EDITORIAL ---
region_eyebrow = (loc.get("admin1") or "Indonesia").upper()
date_eyebrow = now.strftime("%d %B %Y · %H:%M WIB").upper()
lat_dir = "LU" if lat_val >= 0 else "LS"
lon_dir = "BT" if lon_val >= 0 else "BB"

render_html(
    f"""
    <div class="page-header">
      <div>
        <div class="label-caps">{escape(region_eyebrow)} · {escape(date_eyebrow)}</div>
        <div class="page-title">{escape(loc['name'])}</div>
        <p class="page-subtitle">
          {escape(loc['label'])} · Rekomendasi aktivitas untuk {escape(selected_persona.lower())} ({horizon_label.lower()} ke depan).
        </p>
      </div>
      <div class="coord-meta tnum">
        <div>{abs(lat_val):.4f}° {lat_dir}, {abs(lon_val):.4f}° {lon_dir}</div>
        <div>Open-Meteo · Random Forest · BMKG</div>
      </div>
    </div>
    """
)

if st.session_state.get("gps_synced_notice"):
    render_html(f"<div class='sync-bar'>{escape(st.session_state['gps_synced_notice'])}</div>")

for warn_msg in warnings:
    render_html(f"<div class='notice-bar'>{escape(warn_msg)}</div>")


# --- RINGKASAN PERSONA ACTIVITY SCORING & METRIK UTAMA ---
if df_scored.empty:
    render_html(
        "<div class='empty-state'>Rekomendasi kelayakan belum dapat ditampilkan. Periksa koneksi layanan data atau ketersediaan model, lalu klik <strong>Perbarui Data</strong>.</div>"
    )
else:
    current = df_scored.iloc[0]
    status = str(current["status"])
    score = int(current["score"])
    pal = status_palette(status)

    best = best_hour_info or {}
    best_score = int(best.get("score", score))
    best_time = str(best.get("jam_str", "Belum tersedia"))
    best_status = str(best.get("status", status))
    best_pal = status_palette(best_status)
    reason = str(current.get("alasan", "Rekomendasi belum tersedia."))

    hero_col, metrics_col = st.columns([1.15, 1], gap="large")

    with hero_col:
        render_html(
            f"""
            <div class="hero-panel">
              <div>
                <div class="hero-header">
                  <span class="label-caps">Kelayakan Aktivitas · {escape(selected_persona)}</span>
                  <span class="status-pill" style="color:{pal['text']};background:{pal['bg']};border-color:{pal['border']};">
                    <span class="status-dot" style="background:{pal['bar']};"></span>
                    {escape(status)}
                  </span>
                </div>
                <div class="hero-score-row tnum">
                  <span class="hero-score-val">{score}</span>
                  <span class="hero-score-denom">/ 100 · jam berikutnya</span>
                </div>
                <div class="progress-track">
                  <div class="progress-fill" style="width:{score}%;background:{pal['bar']};"></div>
                </div>
                <p class="hero-reason">{escape(reason)}</p>
              </div>
              <div class="best-strip">
                <div>
                  <div class="label-caps">Waktu Terbaik · {escape(horizon_label)} ke Depan</div>
                  <div class="best-time tnum">{escape(best_time)}</div>
                </div>
                <div class="best-score-badge tnum" style="color:{best_pal['text']};background:{best_pal['bg']};border:1px solid {best_pal['border']};">
                  Skor {best_score}/100 · {escape(best_status)}
                </div>
              </div>
            </div>
            """
        )

    hist_latest = df_hist.iloc[-1] if not df_hist.empty else pd.Series(dtype="object")
    temp_now = hist_latest.get("temperature_2m", current.get("pred_temp"))
    pm_now = hist_latest.get("pm2_5", current.get("pred_pm25"))
    next_rain = current.get("pred_rain_prob")
    next_aqi = current.get("pred_aqi")

    temp_delta = (
        float(current.get("pred_temp", 0)) - float(temp_now)
        if pd.notna(temp_now) and pd.notna(current.get("pred_temp"))
        else None
    )
    pm_delta = (
        float(current.get("pred_pm25", 0)) - float(pm_now)
        if pd.notna(pm_now) and pd.notna(current.get("pred_pm25"))
        else None
    )
    aqi_label, aqi_color = aqi_status_text(next_aqi)

    metrics = [
        (
            "Suhu Udara",
            f"{fmt(temp_now)}°C",
            f"{temp_delta:+.1f}°C menuju jam berikutnya" if temp_delta is not None else "Tren suhu belum tersedia",
            "#6B7280",
        ),
        (
            "Peluang Hujan · 1 Jam",
            f"{fmt(next_rain, 0)}%",
            "Probabilitas model UdaRain",
            "#6B7280",
        ),
        (
            "Konsentrasi PM2.5",
            f"{fmt(pm_now)} µg/m³",
            f"{pm_delta:+.1f} µg/m³ menuju jam berikutnya" if pm_delta is not None else "Tren PM2.5 belum tersedia",
            "#6B7280",
        ),
        (
            "Estimasi US AQI",
            fmt(next_aqi, 0),
            f"Kategori: {aqi_label}",
            aqi_color,
        ),
    ]

    metric_cards_html = "".join(
        f"<div class='metric-card'>"
        f"<div class='label-caps'>{escape(label)}</div>"
        f"<div class='metric-value tnum'>{escape(value)}</div>"
        f"<div class='metric-foot tnum' style='color:{foot_color};'>{escape(foot)}</div>"
        f"</div>"
        for label, value, foot, foot_color in metrics
    )
    with metrics_col:
        render_html(f"<div class='metric-grid'>{metric_cards_html}</div>")


# --- BAGIAN ANALISIS, JADWAL & KOMPARASI BMKG ---
render_html(
    """
    <div class="section-block">
      <div class="label-caps">Analisis Detail</div>
      <div class="section-title">Tren, jadwal kelayakan, dan komparasi resmi BMKG</div>
    </div>
    """
)

tab_trend, tab_schedule, tab_bmkg = st.tabs(
    ["Tren Historis & Prediksi", "Jadwal Kelayakan Per Jam", "Komparasi Resmi BMKG"]
)

with tab_trend:
    if df_hist.empty and df_pred.empty:
        render_html(
            "<div class='empty-state'>Grafik tren akan tampil setelah data historis Open-Meteo dan prediksi model tersedia.</div>"
        )
    else:
        chart_col_1, chart_col_2 = st.columns(2, gap="large")
        with chart_col_1:
            with st.container(border=True):
                st.plotly_chart(
                    make_trend_chart(df_hist, df_pred, "pm2_5", "pred_pm25", "Konsentrasi PM2.5", "µg/m³"),
                    width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True},
                )
        with chart_col_2:
            with st.container(border=True):
                st.plotly_chart(
                    make_trend_chart(df_hist, df_pred, "temperature_2m", "pred_temp", "Suhu Udara", "°C"),
                    width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True},
                )
        st.caption(
            "Garis penuh berwarna biru menunjukkan data observasi historis Open-Meteo (24 jam terakhir); "
            "garis titik-titik abu-abu menunjukkan prediksi multi-horizon model UdaRain."
        )

with tab_schedule:
    if df_scored.empty:
        render_html(
            "<div class='empty-state'>Jadwal kelayakan per jam akan tampil setelah prediksi model tersedia.</div>"
        )
    else:
        rows_html = []
        for _, row in df_scored.iterrows():
            st_label = str(row["status"])
            pal = status_palette(st_label)
            score_val = int(row["score"])
            rain_val = float(row["pred_rain_prob"]) if pd.notna(row["pred_rain_prob"]) else 0.0
            pm_val = float(row["pred_pm25"]) if pd.notna(row["pred_pm25"]) else 0.0
            ts = pd.to_datetime(row["timestamp"])
            hour_str = ts.strftime("%H:%M WIB")
            day_str = ts.strftime("%a, %d %b")
            reason_str = str(row.get("alasan", ""))
            rain_width = min(100.0, max(0.0, rain_val))

            rows_html.append(
                f"<div class='schedule-row'>"
                f"<div class='tnum'><div class='cell-primary'>{escape(hour_str)}</div><div class='cell-secondary'>{escape(day_str)}</div></div>"
                f"<div><span class='status-pill tnum' style='color:{pal['text']};background:{pal['bg']};border-color:{pal['border']};'>"
                f"<span class='status-dot' style='background:{pal['bar']};'></span>{escape(st_label)} · {score_val}</span></div>"
                f"<div class='cell-primary tnum'>{fmt(row.get('pred_temp'))}°C</div>"
                f"<div class='inline-bar-wrap tnum'><span class='inline-bar-track'>"
                f"<span class='inline-bar-fill' style='width:{rain_width:.0f}%;background:{ACCENT_BLUE};'></span></span>"
                f"<span style='min-width:34px;text-align:right;font-weight:600;color:#111827;'>{fmt(rain_val, 0)}%</span></div>"
                f"<div class='tnum'><div style='font-weight:600;color:#111827;'>{fmt(pm_val)} µg/m³</div>"
                f"<div class='cell-secondary'>US AQI {fmt(row.get('pred_aqi'), 0)}</div></div>"
                f"<div style='color:#374151;line-height:1.5;'>{escape(reason_str)}</div>"
                f"</div>"
            )

        render_html(
            f"""
            <div class="editorial-table">
              <div class="table-toolbar">
                <span class="table-toolbar-title">Rekomendasi Per Jam · {escape(selected_persona)}</span>
                <span class="table-toolbar-meta tnum">{len(df_scored)} slot prediksi · {escape(loc['name'])}</span>
              </div>
              <div class="schedule-head label-caps">
                <div>Waktu</div>
                <div>Kelayakan</div>
                <div>Suhu</div>
                <div>Peluang Hujan</div>
                <div>Kualitas Udara</div>
                <div>Catatan Aktivitas</div>
              </div>
              {''.join(rows_html)}
            </div>
            """
        )

with tab_bmkg:
    if bmkg_notice:
        render_html(f"<div class='notice-bar'>{escape(bmkg_notice)}</div>")

    if not effective_adm4:
        render_html(
            f"""
            <div class="empty-state">
              <strong style="color:#111827;">Kode wilayah BMKG (ADM4) belum terpetakan otomatis untuk {escape(loc['label'])}.</strong><br>
              Seluruh metrik Open-Meteo, prediksi machine learning, dan penilaian aktivitas tetap aktif menggunakan koordinat lokasi ini.
              Untuk membandingkan dengan prakiraan resmi BMKG, Anda dapat memilih salah satu kota utama di sidebar atau memasukkan kode wilayah ADM4 tingkat kelurahan/desa secara manual di bawah.
            </div>
            """
        )
    elif df_bmkg.empty and df_pred.empty:
        render_html(
            "<div class='empty-state'>Prakiraan model UdaRain dan BMKG belum tersedia saat ini.</div>"
        )
    else:
        bmkg_slots = df_bmkg.copy()
        if not bmkg_slots.empty:
            bmkg_slots["timestamp"] = pd.to_datetime(bmkg_slots["timestamp"], errors="coerce")
            bmkg_slots = bmkg_slots.dropna(subset=["timestamp"]).head(8)

        pred_slots = df_pred.copy()
        compare_rows_html = []

        if not bmkg_slots.empty:
            for _, bmkg in bmkg_slots.iterrows():
                if not pred_slots.empty:
                    distances = (pred_slots["timestamp"] - bmkg["timestamp"]).abs()
                    nearest_idx = distances.idxmin()
                    model = pred_slots.loc[nearest_idx] if distances.loc[nearest_idx] <= pd.Timedelta(hours=2) else None
                else:
                    model = None

                ts = bmkg["timestamp"]
                time_str = ts.strftime("%H:%M WIB")
                day_str = ts.strftime("%a, %d %b")
                bmkg_cond = str(bmkg.get("cuaca_desc", "Prakiraan cuaca"))
                bmkg_temp = fmt(bmkg.get("suhu"))
                bmkg_hum = fmt(bmkg.get("kelembapan"), 0)
                bmkg_wind = fmt(bmkg.get("kecepatan_angin"))

                if model is not None:
                    delta = (
                        float(model["pred_temp"]) - float(bmkg["suhu"])
                        if pd.notna(bmkg.get("suhu")) and pd.notna(model.get("pred_temp"))
                        else None
                    )
                    delta_str = f"{delta:+.1f}°C" if delta is not None else "—"
                    model_primary = f"{fmt(model['pred_temp'])}°C · Hujan {fmt(model['pred_rain_prob'], 0)}%"
                    model_secondary = f"PM2.5 {fmt(model['pred_pm25'])} µg/m³ · US AQI {fmt(model.get('pred_aqi'), 0)}"
                else:
                    delta_str = "Di luar horizon"
                    model_primary = "—"
                    model_secondary = "Di luar rentang jam prediksi aktif"

                compare_rows_html.append(
                    f"<div class='compare-row'>"
                    f"<div class='tnum'><div class='cell-primary'>{escape(time_str)}</div><div class='cell-secondary'>{escape(day_str)}</div></div>"
                    f"<div class='tnum'><div class='cell-primary'>{escape(model_primary)}</div><div class='cell-secondary'>{escape(model_secondary)}</div></div>"
                    f"<div class='tnum'><div class='cell-primary'>{escape(bmkg_cond)} · {bmkg_temp}°C</div><div class='cell-secondary'>Kelembapan {bmkg_hum}% · Angin {bmkg_wind} km/j</div></div>"
                    f"<div class='tnum'><span class='delta-tag'>{escape(delta_str)}</span></div>"
                    f"</div>"
                )
        elif not pred_slots.empty:
            for _, model in pred_slots.iterrows():
                ts = model["timestamp"]
                compare_rows_html.append(
                    f"<div class='compare-row'>"
                    f"<div class='tnum'><div class='cell-primary'>{escape(ts.strftime('%H:%M WIB'))}</div><div class='cell-secondary'>{escape(ts.strftime('%a, %d %b'))}</div></div>"
                    f"<div class='tnum'><div class='cell-primary'>{fmt(model['pred_temp'])}°C · Hujan {fmt(model['pred_rain_prob'], 0)}%</div><div class='cell-secondary'>PM2.5 {fmt(model['pred_pm25'])} µg/m³</div></div>"
                    f"<div class='cell-secondary'>Data BMKG belum tersedia untuk slot ini</div>"
                    f"<div><span class='delta-tag'>—</span></div>"
                    f"</div>"
                )

        station_caption = loc.get("bmkg_station") or f"ADM4 {effective_adm4}"
        render_html(
            f"""
            <div class="editorial-table">
              <div class="table-toolbar">
                <span class="table-toolbar-title">Komparasi Model UdaRain vs Prakiraan Resmi BMKG</span>
                <span class="table-toolbar-meta tnum">Stasiun: {escape(station_caption)} · ADM4 {escape(effective_adm4)}</span>
              </div>
              <div class="compare-head label-caps">
                <div>Waktu</div>
                <div>Model UdaRain</div>
                <div>Prakiraan Resmi BMKG</div>
                <div>Selisih Suhu</div>
              </div>
              {''.join(compare_rows_html)}
            </div>
            """
        )

    with st.expander("Atur kode wilayah BMKG (ADM4) secara manual"):
        adm4_col_1, adm4_col_2 = st.columns([3, 1])
        with adm4_col_1:
            manual_adm4 = st.text_input(
                "Kode ADM4 Kemendagri",
                value=st.session_state.get("custom_adm4") or (loc.get("adm4") or ""),
                placeholder="Contoh: 32.76.06.1004",
                label_visibility="collapsed",
            )
        with adm4_col_2:
            if st.button("Terapkan ADM4", width="stretch", type="secondary"):
                st.session_state["custom_adm4"] = manual_adm4.strip()
                st.rerun()
        st.caption("Format kode wilayah tingkat kelurahan/desa Kemendagri (misal 12.71.11.1001 untuk Medan Johor).")


# --- FOOTER ---
render_html(
    """
    <div class="footer-bar">
      <div>Sumber data: Open-Meteo (cuaca, kualitas udara, geocoding), OpenStreetMap Nominatim (kecamatan &amp; GPS), dan BMKG (prakiraan resmi).</div>
      <div>Prediksi model bersifat informatif dan tidak menggantikan peringatan dini resmi BMKG.</div>
    </div>
    """
)
