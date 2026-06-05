"""
Streamlit dashboard for MSwarms realtime forecasts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "demo_output" / "stock_realtime"
FEATURE_COLUMNS = ["btc_return", "btc_volume_change", "btc_volatility", "eth_return"]


def _mtime_label(path: Path) -> str:
    if not path.exists():
        return "-"
    ts = pd.Timestamp.fromtimestamp(path.stat().st_mtime)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _autorefresh(seconds: int) -> None:
    if seconds <= 0:
        return
    ms = seconds * 1000
    components.html(
        f"""
        <script>
        setTimeout(function() {{
            window.parent.location.reload();
        }}, {ms});
        </script>
        """,
        height=0,
    )


def main() -> None:
    st.set_page_config(page_title="MSwarms Realtime", layout="wide")

    st.title("MSwarms Realtime Forecast")
    with st.sidebar:
        output_dir_text = st.text_input("Output directory", str(DEFAULT_OUTPUT_DIR))
        refresh_seconds = st.number_input("Refresh seconds", min_value=0, max_value=3600, value=15, step=5)

    output_dir = Path(output_dir_text)
    image_path = output_dir / "latest_forecast.png"
    csv_path = output_dir / "latest_forecast.csv"

    top_cols = st.columns(4)
    top_cols[0].metric("Output", str(output_dir))
    top_cols[1].metric("Image updated", _mtime_label(image_path))
    top_cols[2].metric("CSV updated", _mtime_label(csv_path))
    top_cols[3].metric("Refresh", f"{refresh_seconds}s" if refresh_seconds else "off")

    if not image_path.exists() and not csv_path.exists():
        st.warning("No forecast output found yet.")
        st.code(
            "python stock_realtime_demo.py --symbol BTC-USD --eth-symbol ETH-USD --provider yahoo "
            "--interval 1m --range 5d --include-prepost --updates 9999 --poll-seconds 60"
        )
        _autorefresh(int(refresh_seconds))
        return

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        metric_cols = st.columns(3)
        if "price_forecast" in df.columns and not df.empty:
            metric_cols[0].metric("Next price", f"{df['price_forecast'].iloc[0]:.2f}")
            metric_cols[1].metric("Last forecast", f"{df['price_forecast'].iloc[-1]:.2f}")
            metric_cols[2].metric("Steps", str(len(df)))

            price_chart = df[["step", "price_forecast"]].set_index("step")
            st.subheader("BTC Price Forecast")
            st.line_chart(price_chart, height=220)

        present_features = [col for col in FEATURE_COLUMNS if col in df.columns]
        if present_features:
            st.subheader("Feature Forecasts")
            st.line_chart(df[["step", *present_features]].set_index("step"), height=260)

        with st.expander("Forecast CSV"):
            st.dataframe(df, use_container_width=True)

    _autorefresh(int(refresh_seconds))


if __name__ == "__main__":
    main()
