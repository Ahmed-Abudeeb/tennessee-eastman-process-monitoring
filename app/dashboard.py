"""Streamlit dashboard: replay a Tennessee Eastman test run and raise alarms online.

Run:  streamlit run app/dashboard.py

Every score shown at time t uses only data up to t (causal windows), so replaying the
pre-computed run is equivalent to running the monitor live at the plant's 3-minute cadence.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402
from tep.inference import Monitor  # noqa: E402

st.set_page_config(page_title="TEP Process Monitor", page_icon="🏭", layout="wide")

# Palette (validated reference palette; status colours are reserved for alarms/limits)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CRITICAL, GOOD, MUTED = "#dc3c3d", "#0aac23", "#8a8a8a"


@st.cache_resource
def get_monitor():
    return Monitor()


@st.cache_data
def load_runs():
    """Full processed test set if present, otherwise the bundled demo slice (1 run per fault)."""
    proc = C.PROC_DIR / "faulty_test.npy"
    if proc.exists() and not os.environ.get("TEP_DEMO"):
        ff = np.load(C.PROC_DIR / "ff_test.npy", mmap_mode="r")
        ft = np.load(proc, mmap_mode="r")
        return "processed test set", ff, ft
    d = np.load(C.DEMO_DIR / "demo_runs.npz")
    return "bundled demo slice", d["x"][:1], d["x"][1:, None]


@st.cache_data
def score(fault: int, run: int):
    _, ff, ft = load_runs()
    x = np.asarray(ff[run] if fault == 0 else ft[fault - 1, run], dtype=np.float32)
    return x, get_monitor().score_run(x)


def hours(n):
    return np.arange(n) * C.SAMPLE_MIN / 60


def stat_chart(t_h, y, lim, name, color, now, onset_h, log=True):
    """Monitoring statistic vs time with its 99 % control limit (dashed red) and the fault onset."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_h, y=y, name=name, line=dict(color=color, width=2),
                             hovertemplate="%{x:.2f} h<br>%{y:.1f}<extra>" + name + "</extra>"))
    # limit drawn as a trace: add_hline misbehaves on log axes
    fig.add_trace(go.Scatter(x=[0, now], y=[lim, lim], mode="lines", name="99 % limit",
                             line=dict(color=CRITICAL, width=1.5, dash="dash"),
                             hovertemplate="99 %% limit: %.1f<extra></extra>" % lim))
    if onset_h is not None and onset_h <= now:
        fig.add_vline(x=onset_h, line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_layout(height=240, margin=dict(l=10, r=10, t=36, b=10),
                      title=dict(text=f"{name}  <span style='font-size:11px;color:{MUTED}'>"
                                      f"dashed = 99 % limit · dotted = fault onset</span>", x=0, font_size=14),
                      showlegend=False, xaxis=dict(range=[0, now], title="time (h)"),
                      yaxis=dict(type="log" if log else "linear"), hovermode="x unified")
    return fig


# ------------------------------------------------------------------------------ sidebar
src, ff_runs, ft_runs = load_runs()
st.sidebar.title("🏭 TEP process monitor")
st.sidebar.caption(f"Data: {src}")
fault = st.sidebar.selectbox("Scenario", range(21),
                             format_func=lambda f: f"{'Normal' if f == 0 else f'IDV({f})'} - {C.FAULT_DESCRIPTIONS[f]}",
                             index=1)
n_runs = ff_runs.shape[0] if fault == 0 else ft_runs.shape[1]
run = st.sidebar.number_input("Simulation run", 0, n_runs - 1, 0) if n_runs > 1 else 0
speed = st.sidebar.select_slider("Replay speed (samples / tick)", [1, 2, 5, 10, 20], value=5)
x, s = score(fault, int(run))
T = len(x)

# Replay state. The slider is bound to st.session_state.t; playback writes the *next* position
# to `pending_t`, which is applied before the slider is created on the following rerun.
if "t" not in st.session_state or st.session_state.get("key") != (fault, run):
    st.session_state.update(t=C.ONSET_TEST - 20, playing=False, key=(fault, run))
if "pending_t" in st.session_state:
    st.session_state.t = st.session_state.pop("pending_t")
c1, c2, c3 = st.sidebar.columns(3)
if c1.button("▶", help="Play", width="stretch"):
    st.session_state.playing = True
if c2.button("⏸", help="Pause", width="stretch"):
    st.session_state.playing = False
if c3.button("⟲", help="Reset to t = 0", width="stretch"):
    st.session_state.update(t=0, playing=False)
st.sidebar.slider("Current sample (3 min each)", 0, T - 1, key="t")
st.sidebar.markdown(
    "**Alarm logic** (each confirmed after **3 consecutive** samples = 6 min, to avoid chattering)\n\n"
    "🚨 **Alarm** - PCA T², PCA SPE or the autoencoder error is above its 99 % limit. "
    "Needs no fault history, so it also catches new, never-seen faults.\n\n"
    "⚠️ **Warning** - statistics are within limits, but the 1D-CNN recognises a known fault "
    "pattern (catches faults the control system masks, e.g. IDV 5, 10, 16, 19, 20)."
)

t = int(st.session_state.t)
now_h = (t + 1) * C.SAMPLE_MIN / 60
t_h = hours(t + 1)
onset_h = C.ONSET_TEST * C.SAMPLE_MIN / 60 if fault else None

# ------------------------------------------------------------------------------ status banner
st.title("TEP online fault detection")


def event_start(flags: np.ndarray, t: int) -> int:
    """First sample of the event (run of True values) that is active at time t."""
    quiet = np.flatnonzero(~flags[: t + 1])
    return quiet[-1] + 1 if len(quiet) else 0


diag = int(s.clf_pred[t])
if s.alarm[t]:
    diag_txt = (f"classifier suggests **IDV({diag})** - {C.FAULT_DESCRIPTIONS[diag]} "
                f"(p = {s.clf_conf[t]:.2f})" if diag else "classifier: pattern not recognised (possible new fault)")
    start = event_start(s.alarm, t)
    st.error(f"🚨 **ALARM** active since {start * C.SAMPLE_MIN / 60:.2f} h "
             f"(for {(t - start) * C.SAMPLE_MIN / 60:.1f} h) · {diag_txt}")
elif s.clf_alarm[t]:
    start = event_start(s.clf_alarm, t)
    st.warning(f"⚠️ **WARNING** since {start * C.SAMPLE_MIN / 60:.2f} h · statistics within limits, but the "
               f"classifier recognises **IDV({diag})** - {C.FAULT_DESCRIPTIONS[diag]} (p = {s.clf_conf[t]:.2f})")
else:
    st.success(f"✅ **Normal** · t = {now_h:.2f} h (sample {t})")

k1, k2, k3, k4 = st.columns(4)
k1.metric("PCA T² / limit", f"{s.t2[t] / get_monitor().pca.t2_lim:.2f}")
k2.metric("PCA SPE / limit", f"{s.spe[t] / get_monitor().pca.spe_lim:.2f}")
k3.metric("Autoencoder error / limit", "warming up" if np.isnan(s.ae[t]) else f"{s.ae[t] / get_monitor().ae_lim:.2f}")
ana = x[t, C.VARIABLES.index("xmeas_38")]
k4.metric("Product E (soft sensor)", f"{s.soft_sensor[t]:.3f} mol %" if not np.isnan(s.soft_sensor[t]) else "warming up",
          f"analyzer {ana:.3f}", delta_color="off")

# ------------------------------------------------------------------------------ charts
mon = get_monitor()
a, b = st.columns(2)
a.plotly_chart(stat_chart(t_h, s.t2[: t + 1], mon.pca.t2_lim, "PCA Hotelling T²", BLUE, now_h, onset_h),
               width="stretch")
b.plotly_chart(stat_chart(t_h, s.spe[: t + 1], mon.pca.spe_lim, "PCA SPE (Q)", BLUE, now_h, onset_h),
               width="stretch")
a, b = st.columns(2)
a.plotly_chart(stat_chart(t_h, s.ae[: t + 1], mon.ae_lim, "Autoencoder reconstruction error", ORANGE, now_h, onset_h),
               width="stretch")

fig = go.Figure()
fig.add_trace(go.Scatter(x=t_h, y=x[: t + 1, C.VARIABLES.index("xmeas_38")], name="Analyzer (15-min GC)",
                         line=dict(color=MUTED, width=2, shape="hv")))
fig.add_trace(go.Scatter(x=t_h, y=s.soft_sensor[: t + 1], name="Soft sensor (3-min)", line=dict(color=AQUA, width=2)))
fig.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                  title=dict(text="Product E impurity (mol %)", x=0, font_size=14),
                  xaxis=dict(range=[0, now_h], title="time (h)"), legend=dict(orientation="h", y=-0.35))
b.plotly_chart(fig, width="stretch")

a, b = st.columns(2)
contrib = pd.Series(s.contrib[t], index=C.VARIABLES).nlargest(8)[::-1]
fig = go.Figure(go.Bar(x=contrib.values, y=[f"{v} · {C.VARIABLE_DESCRIPTIONS[v]}" for v in contrib.index],
                       orientation="h", marker_color=BLUE,
                       hovertemplate="%{y}<br>contribution %{x:.2f}<extra></extra>"))
fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10),
                  title=dict(text="Top SPE contributions now (where to look)", x=0, font_size=14))
a.plotly_chart(fig, width="stretch")

pred = pd.Series(s.clf_pred[: t + 1])
fig = go.Figure(go.Scatter(x=t_h, y=pred, mode="markers", marker=dict(size=4, color=BLUE),
                           hovertemplate="%{x:.2f} h<br>predicted IDV(%{y})<extra></extra>"))
if fault:
    fig.add_hline(y=fault, line=dict(color=GOOD, dash="dash"), annotation_text=f"true: IDV({fault})")
fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(range=[0, now_h], title="time (h)"),
                  yaxis=dict(range=[-0.5, 20.5], dtick=2, title="class (0 = normal)"),
                  title=dict(text="1D-CNN fault diagnosis (1-h window)", x=0, font_size=14))
b.plotly_chart(fig, width="stretch")

# alarm / warning event log
rows = []
for kind, flags in (("🚨 alarm (statistics)", s.alarm), ("⚠️ warning (classifier)", s.clf_alarm)):
    edges = np.diff(np.r_[0, flags[: t + 1].astype(int), 0])
    for a0, a1 in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        rows.append({"type": kind, "start (h)": round(a0 * C.SAMPLE_MIN / 60, 2),
                     "duration (min)": (a1 - a0) * C.SAMPLE_MIN,
                     "diagnosis at start": f"IDV({s.clf_pred[a0]})" if s.clf_pred[a0] else "normal/unknown"})
if rows:
    log = pd.DataFrame(rows).sort_values("start (h)")
    with st.expander(f"Alarm & warning log ({len(rows)} events)", expanded=False):
        st.dataframe(log, width="stretch", hide_index=True)

if st.session_state.playing:
    if t < T - 1:
        time.sleep(0.15)
        st.session_state.pending_t = min(t + speed, T - 1)
        st.rerun()
    else:
        st.session_state.playing = False
