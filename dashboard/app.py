"""Streamlit dashboard. Talks to the API only.

Run with: streamlit run dashboard/app.py
Environment: API_URL (default http://localhost:8000), HEART_API_KEY (if the API requires one).
"""

import os
import re
from datetime import UTC, datetime

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DEVICE_ID = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"  # same rule as the API
STALE_SECONDS = 120  # a "live" reading older than this is flagged as out of date

BLUE, RED, MUTED, GRID = "#2a78d6", "#e34948", "#898781", "#e1e0d9"
LEVELS = {
    "low": ("success", ":material/check_circle:", "Low risk"),
    "elevated": ("warning", ":material/warning:", "Elevated risk"),
    "high": ("error", ":material/error:", "High risk"),
}
VITALS = [  # key, label, unit, decimals, short label for the narrow tiles
    ("heart_rate_bpm", "Heart rate", "bpm", 0, "Pulse"),
    ("spo2_percent", "SpO₂", "%", 1, "SpO₂ %"),
    ("systolic_bp_mmhg", "Systolic BP", "mm Hg", 0, "Systolic"),
    ("diastolic_bp_mmhg", "Diastolic BP", "mm Hg", 0, "Diastolic"),
    ("body_temperature_c", "Temperature", "°C", 1, "Temp °C"),
]


def percent(score: float) -> str:
    """A model is never certain, so don't print 0% or 100%."""
    return "<0.1%" if score < 0.001 else ">99.9%" if score > 0.999 else f"{score:.1%}"


class ApiError(Exception):
    pass


def api(method: str, path: str, **kwargs):
    key = os.getenv("HEART_API_KEY")
    try:
        response = requests.request(
            method, f"{API_URL}{path}", headers={"X-API-Key": key} if key else {}, timeout=10, **kwargs
        )
        response.raise_for_status()
    except requests.HTTPError as error:
        raise ApiError(f"The API returned {error.response.status_code} for {path}.") from error
    except requests.RequestException as error:
        raise ApiError(f"Cannot reach the API at {API_URL}. Is it running?") from error
    return response.json()


def chart(figure: go.Figure, height: int = 260, **layout) -> None:
    figure.update_layout(
        height=height, margin=dict(l=0, r=8, t=36, b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", **layout,
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def line(x, y, title: str, hover: str, height: int = 220, threshold: float | None = None,
         diagonal: bool = False, **layout):
    figure = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers", line=dict(color=BLUE, width=2), marker=dict(size=6),
        hovertemplate=hover + "<extra></extra>",
    ))
    if threshold is not None:
        figure.add_hline(y=threshold, line=dict(color=MUTED, dash="dash", width=1),
                         annotation_text=f"flag at {threshold:.0%}", annotation_font_color=MUTED)
    if diagonal:
        figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=MUTED, dash="dash", width=1))
    chart(figure, height, title=title, **layout)


def contribution_chart(explanation: list[dict], top: int = 8) -> None:
    items = explanation[:top][::-1]
    values = [i["contribution"] for i in items]
    figure = go.Figure(go.Bar(
        x=values, y=[i["label"] for i in items], orientation="h",
        marker=dict(color=[RED if v > 0 else BLUE for v in values], cornerradius=4),
        customdata=[["not measured" if i["value"] is None else i["value"]] for i in items],
        hovertemplate="%{y}: %{customdata[0]}<br>contribution %{x:+.2f}<extra></extra>",
    ))
    chart(figure, 300, title="What moved this score", bargap=0.35)
    st.caption("Red bars to the right raise the risk, blue bars to the left lower it, "
               "compared with an average patient.")


def show_result(result: dict) -> None:
    kind, icon, label = LEVELS[result["risk_level"]]
    getattr(st, kind)(f"**{label}**: model score {percent(result['risk_score'])} "
                      f"(flagged from {result['threshold']:.1%})", icon=icon)
    if result.get("model_variant") == "wearable":
        st.info("No blood pressure reading, so this score comes from the wearable-only model, "
                "which is less accurate.", icon=":material/blood_pressure:")
    for alert in result.get("alerts", []):
        icon = ":material/emergency:" if alert["severity"] == "critical" else ":material/notifications:"
        st.markdown(f"{icon} **{alert['severity'].title()}**: {alert['message']}")


def current_device() -> str:
    return st.session_state.get("device", "ESP32_001")


@st.fragment(run_every=5)
def live_panel() -> None:
    device = current_device()
    try:
        rows = api("GET", f"/readings/{device}", params={"limit": 60})
    except ApiError as error:
        st.error(str(error))
        return
    if not rows:
        st.info(f"No readings from **{device}** yet. Send some with:")
        st.code(f"python scripts/mock_iot_device.py --device {device}")
        return

    latest, previous = rows[0], rows[1] if len(rows) > 1 else None
    reading, result = latest["reading"], latest["result"]
    age = (datetime.now(UTC) - datetime.fromisoformat(latest["timestamp"])).total_seconds()
    if age > STALE_SECONDS:
        ago = f"{age / 60:.0f} minutes" if age < 7200 else f"{age / 3600:.0f} hours"
        st.warning(f"**Not live**: the last reading from this device is {ago} old. "
                   "Check that the device is still sending.", icon=":material/sensors_off:")
    show_result(result)
    if result["imputed_features"]:
        names = ", ".join(n.replace("_", " ") for n in result["imputed_features"])
        st.warning(f"Not measured, filled with typical values: {names}. Treat the score with caution.")

    for column, (key, label, unit, digits, short) in zip(st.columns(len(VITALS)), VITALS, strict=True):
        value = reading.get(key)
        before = previous["reading"].get(key) if previous else None
        column.metric(
            short, "n/a" if value is None else f"{value:.{digits}f}",
            None if value is None or before is None else f"{value - before:+.{digits}f}",
            delta_color="off", border=True, help=f"{label}, {unit}",
        )
    st.caption(f"Last reading {latest['timestamp'][:19].replace('T', ' ')} UTC. Refreshes every 5 seconds. "
               "Pulse in bpm, blood pressure in mm Hg.")

    left, right = st.columns([3, 2])
    with left:
        ordered = rows[::-1]
        line(pd.to_datetime([r["timestamp"] for r in ordered]), [r["result"]["risk_score"] for r in ordered],
             "Risk score, recent readings", "%{x|%H:%M:%S}<br>%{y:.1%}", 300,
             threshold=result["threshold"], yaxis=dict(range=[0, 1.02], tickformat=".0%"))
    with right:
        contribution_chart(result["explanation"])


def live_page() -> None:
    st.title("Live monitor")
    live_panel()


def history_page() -> None:
    st.title("History")
    device = current_device()
    limit = st.select_slider("Readings to load", [50, 100, 250, 500, 1000], value=250)
    stats = api("GET", f"/stats/{device}")
    rows = api("GET", f"/readings/{device}", params={"limit": limit})
    if not rows:
        st.info(f"No readings from **{device}** yet.")
        return

    columns = st.columns(4)
    columns[0].metric("Readings", f"{stats['readings']:,}", border=True)
    columns[1].metric("Flagged", f"{stats['flagged']:,}", border=True)
    columns[2].metric("Alerts", f"{stats['alerts']:,}", border=True)
    columns[3].metric("Mean score", percent(stats["average_risk"]), border=True)

    table = pd.DataFrame([
        {"time": r["timestamp"], **{k: r["reading"].get(k) for k, *_ in VITALS},
         "risk_score": r["result"]["risk_score"], "risk_level": r["result"]["risk_level"],
         "alerts": "; ".join(a["message"] for a in r["result"]["alerts"])}
        for r in rows
    ])
    table["time"] = pd.to_datetime(table["time"])
    ordered = table.sort_values("time")

    columns = st.columns(2)
    measured = [v for v in VITALS if ordered[v[0]].notna().any()]  # no empty charts
    for index, (key, label, unit, digits, _) in enumerate(measured):
        with columns[index % 2]:
            line(ordered["time"], ordered[key], f"{label} ({unit})", f"%{{x}}<br>%{{y:.{digits}f}} {unit}")
    with columns[1]:
        line(ordered["time"], ordered["risk_score"], "Risk score", "%{x}<br>%{y:.1%}",
             yaxis=dict(range=[0, 1.02], tickformat=".0%"))

    st.subheader("Readings")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        **{key: f"{label} ({unit})" for key, label, unit, *_ in VITALS},
        "risk_level": "Level", "alerts": "Alerts",
        "time": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
        "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="percent"),
    })
    st.download_button("Download CSV", table.to_csv(index=False), f"{device}.csv", "text/csv")


def what_if_page() -> None:
    st.title("What if?")
    st.caption("Change the values and see how the model responds. Nothing is saved. "
               "The values are treated as the patient's steady recent state.")
    inputs, output = st.columns([2, 3])
    with inputs:
        has_pressure = st.toggle("Blood pressure available", value=True)
        case = {
            "age": st.slider("Age", 30, 85, 60),
            "sex": {"Female": 0, "Male": 1}[st.radio("Sex", ["Female", "Male"], horizontal=True)],
            "heart_rate_bpm": st.slider("Heart rate (bpm)", 40, 180, 82),
            "systolic_bp_mmhg": st.slider("Systolic BP (mm Hg)", 90, 200, 140, disabled=not has_pressure),
            "diastolic_bp_mmhg": st.slider("Diastolic BP (mm Hg)", 60, 130, 92, disabled=not has_pressure),
            "spo2_percent": st.slider("SpO₂ (%)", 85, 100, 97),
            "body_temperature_c": st.slider("Temperature (°C)", 35.0, 40.0, 36.7, 0.1),
            "activity_level": st.select_slider(
                "Activity", [0, 1, 2, 3], format_func=["Rest", "Light", "Moderate", "Vigorous"].__getitem__),
        }
    if not has_pressure:
        del case["systolic_bp_mmhg"], case["diastolic_bp_mmhg"]
    with output:
        result = api("POST", "/simulate", json=case)
        show_result(result)
        contribution_chart(result["explanation"], top=12)


def model_page() -> None:
    st.title("Model performance")
    metadata = api("GET", "/model")
    data = metadata["data"]
    st.warning("These numbers come from **synthetic** data. They describe how well the models learned "
               "the data generator, not how they would perform on people.", icon=":material/science:")
    names = {"With blood pressure": "full", "Wearable only (no blood pressure)": "wearable"}
    chosen = st.radio("Model", list(names), horizontal=True)
    card = metadata["variants"][names[chosen]]
    test, interval = card["test"], card["test_ci95"]
    st.markdown(f"**{card['model']}**, tested on {data['test_patients']} patients "
                f"({data['test_readings']:,} readings) never used in training. "
                f"{data['positive_rate']:.1%} of readings are positive.")

    shown = [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1"),
             ("accuracy", "Accuracy"), ("average_precision", "Average precision"), ("roc_auc", "ROC AUC")]
    for start in (0, 3):
        for column, (key, label) in zip(st.columns(3), shown[start:start + 3], strict=True):
            column.metric(label, f"{test[key]:.3f}", border=True)
            column.caption(f"95% interval {interval[key][0]:.3f} to {interval[key][1]:.3f}")

    confusion = test["confusion"]
    rule, age_only = metadata["rule_baseline"], metadata["age_only_baseline"]
    st.markdown(
        f"It catches **{confusion['tp']:,}** of {confusion['tp'] + confusion['fn']:,} positive readings "
        f"and raises **{confusion['fp']:,}** false alarms. For comparison, a plain rule (recent systolic "
        f"≥ 150 or heart rate ≥ 100) has recall {rule['recall']:.2f} and precision {rule['precision']:.2f}; "
        f"age alone has average precision {age_only['average_precision']:.2f}."
    )
    st.markdown("**If an input is not supplied**")
    st.dataframe(pd.DataFrame([
        {"Missing": name, "Recall": r["recall"], "Precision": r["precision"]}
        for name, r in card["test_without"].items()
    ]).round(3), hide_index=True, width="stretch")

    curves = card["curves"]
    first, second = st.columns(2)
    with first:
        line(curves["pr"]["recall"], curves["pr"]["precision"], "Precision against recall",
             "recall %{x:.2f}<br>precision %{y:.2f}", 320,
             xaxis=dict(title="Recall"), yaxis=dict(title="Precision", range=[0, 1.02]))
    with second:
        line(curves["calibration"]["predicted"], curves["calibration"]["observed"],
             "Calibration: predicted against observed", "predicted %{x:.2f}<br>observed %{y:.2f}", 320,
             diagonal=True, xaxis=dict(title="Predicted probability"), yaxis=dict(title="Observed share"))
        st.caption("Points on the dashed line mean the probabilities can be taken at face value.")

    importance = sorted(card["importance"].items(), key=lambda item: item[1])
    figure = go.Figure(go.Bar(
        x=[v for _, v in importance], y=[k.replace("_", " ") for k, _ in importance], orientation="h",
        marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{y}: %{x:.2f}<extra></extra>",
    ))
    chart(figure, 360, title="Average influence of each input")

    st.subheader("Candidates compared")
    st.dataframe(pd.DataFrame([
        {"Model": name,
         "CV average precision": r["cv_average_precision"], "± std. error": r["cv_standard_error"],
         "Test average precision": r["test"]["average_precision"], "Test recall": r["test"]["recall"],
         "Test precision": r["test"]["precision"]}
        for name, r in card["candidates"].items()
    ]).round(3), hide_index=True, width="stretch")
    st.caption("The simplest model within one standard error of the best cross-validation score is used.")


def main() -> None:
    st.set_page_config(page_title="Heart Risk Monitor", page_icon=":material/monitor_heart:", layout="wide")
    page = st.navigation([
        st.Page(live_page, title="Live monitor", icon=":material/monitor_heart:", default=True),
        st.Page(history_page, title="History", icon=":material/timeline:"),
        st.Page(what_if_page, title="What if?", icon=":material/tune:"),
        st.Page(model_page, title="Model", icon=":material/query_stats:"),
    ])
    with st.sidebar:
        try:
            known = [d["device_id"] for d in api("GET", "/devices")]
        except ApiError:
            known = []
        st.selectbox("Device", known or ["ESP32_001"], key="device", accept_new_options=True)
        st.caption("Educational prototype trained on synthetic data. **Not a medical device.** "
                   "In an emergency, call your local emergency number.")
    # The name is typed by the user and goes into API URLs, so check it first.
    if not re.fullmatch(DEVICE_ID, current_device()):
        st.error("Device IDs are up to 64 letters, digits, '_', '.' or '-', starting with a letter or digit.")
        return
    try:
        page.run()
    except ApiError as error:
        st.error(str(error))


main()
