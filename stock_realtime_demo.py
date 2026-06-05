"""
Realtime stock forecasting demo for MSwarms.

The script periodically pulls OHLCV bars from a market-data API, converts them
to a small feature matrix, and updates a live forecast plot. It keeps the
existing MSwarms core untouched and adds a live-window forecaster for the
"future that is not in the test sequence yet" case.

Examples
--------
Run with the no-key Yahoo chart endpoint:

    python stock_realtime_demo.py --symbol AAPL --provider yahoo --interval 1m

Run with Alpha Vantage:

    set ALPHA_VANTAGE_API_KEY=your_key
    python stock_realtime_demo.py --symbol IBM --provider alphavantage --interval 5min
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib
import numpy as np
import pandas as pd


PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import mswarms.core.myutils as utl
import mswarms.mswarms_core as mswarms_core_mod
from mswarms.core.time_sequence import TimeSequence
from mswarms.mswarms_core import (
    MSwarms_CORE,
    _compute_Fitness_of_topk_candid,
    _mswarms_update_monads,
    id_STATIC,
)


logger = logging.getLogger(__name__)
FEATURE_COLUMNS = ["btc_return", "btc_volume_change", "btc_volatility", "eth_return"]


@dataclass
class ForecastResult:
    feature_forecast: np.ndarray
    price_forecast: np.ndarray
    latest_price: float
    latest_timestamp: pd.Timestamp
    topk_idx: np.ndarray
    fitness: np.ndarray
    regime_scores: np.ndarray
    current_regime: int
    queen_ids: list[int]
    regime_price_forecasts: np.ndarray
    collected_at: pd.Timestamp
    actual_price_future: Optional[np.ndarray] = None
    actual_timestamps: Optional[pd.Series] = None


class StockDataClient:
    def __init__(self, provider: str, symbol: str, interval: str, data_range: str, api_key: str = "", include_prepost: bool = False):
        self.provider = provider
        self.symbol = symbol.upper()
        self.interval = interval
        self.data_range = data_range
        self.api_key = api_key
        self.include_prepost = include_prepost

    def fetch(self) -> pd.DataFrame:
        if self.provider == "yahoo":
            return self._fetch_yahoo()
        if self.provider == "binance":
            return self._fetch_binance()
        if self.provider == "alphavantage":
            return self._fetch_alphavantage()
        if self.provider == "demo":
            return self._fetch_demo()
        raise ValueError(f"Unknown provider: {self.provider}")

    def _fetch_yahoo(self) -> pd.DataFrame:
        params = {
            "range": self.data_range,
            "interval": self.interval,
            "includePrePost": str(self.include_prepost).lower(),
            "events": "div,splits",
        }
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{self.symbol}?{urlencode(params)}"
        payload = _get_json(url)
        chart = payload.get("chart", {})
        error = chart.get("error")
        if error:
            raise RuntimeError(f"Yahoo chart API error: {error}")
        result = chart.get("result") or []
        if not result:
            raise RuntimeError("Yahoo chart API returned no chart result.")

        item = result[0]
        timestamps = item.get("timestamp") or []
        quote = (item.get("indicators", {}).get("quote") or [{}])[0]
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(timestamps, unit="s", utc=True),
                "open": quote.get("open"),
                "high": quote.get("high"),
                "low": quote.get("low"),
                "close": quote.get("close"),
                "volume": quote.get("volume"),
            }
        )
        return _filter_regular_hours(_clean_ohlcv(df), self.include_prepost)

    def _fetch_binance(self) -> pd.DataFrame:
        symbol = _to_binance_symbol(self.symbol)
        interval = _to_binance_interval(self.interval)
        end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
        start_ms = end_ms - _range_to_milliseconds(self.data_range)
        rows = []

        while start_ms < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 1000,
            }
            url = f"https://data-api.binance.vision/api/v3/klines?{urlencode(params)}"
            batch = _get_json(url)
            if isinstance(batch, dict) and "code" in batch:
                raise RuntimeError(f"Binance klines API error: {batch}")
            if not batch:
                break
            rows.extend(batch)
            next_start_ms = int(batch[-1][0]) + 1
            if next_start_ms <= start_ms:
                break
            start_ms = next_start_ms
            if len(batch) < 1000:
                break
            time.sleep(0.05)

        df = pd.DataFrame(
            [
                {
                    "timestamp": pd.to_datetime(int(row[0]), unit="ms", utc=True),
                    "open": row[1],
                    "high": row[2],
                    "low": row[3],
                    "close": row[4],
                    "volume": row[5],
                }
                for row in rows
            ]
        )
        return _clean_ohlcv(df)

    def _fetch_alphavantage(self) -> pd.DataFrame:
        if not self.api_key:
            raise ValueError("Alpha Vantage needs --api-key or ALPHA_VANTAGE_API_KEY.")
        params = {
            "function": "TIME_SERIES_INTRADAY",
            "symbol": self.symbol,
            "interval": self.interval,
            "outputsize": "full",
            "adjusted": "true",
            "extended_hours": str(self.include_prepost).lower(),
            "apikey": self.api_key,
        }
        url = f"https://www.alphavantage.co/query?{urlencode(params)}"
        payload = _get_json(url)
        if "Note" in payload:
            raise RuntimeError(payload["Note"])
        if "Information" in payload:
            raise RuntimeError(payload["Information"])

        series_key = next((k for k in payload.keys() if k.startswith("Time Series")), None)
        if series_key is None:
            raise RuntimeError(f"Alpha Vantage returned no intraday series: {payload.keys()}")

        rows = []
        for ts, values in payload[series_key].items():
            rows.append(
                {
                    "timestamp": pd.Timestamp(ts, tz="America/New_York").tz_convert("UTC"),
                    "open": values.get("1. open"),
                    "high": values.get("2. high"),
                    "low": values.get("3. low"),
                    "close": values.get("4. close"),
                    "volume": values.get("5. volume"),
                }
            )
        return _filter_regular_hours(_clean_ohlcv(pd.DataFrame(rows)), self.include_prepost)

    def _fetch_demo(self) -> pd.DataFrame:
        n = 420
        now = pd.Timestamp.now(tz="UTC").floor("min")
        timestamps = pd.date_range(end=now, periods=n, freq="min")
        t = np.arange(n)
        symbol_shift = 0.8 if "ETH" in self.symbol else 0.0
        base = 2500.0 if "ETH" in self.symbol else 63000.0
        drift = (0.35 + symbol_shift * 0.08) * t
        seasonal = 260.0 * np.sin(t / 18.0 + symbol_shift) + 95.0 * np.sin(t / 5.0 + symbol_shift)
        close = base + drift + seasonal
        open_ = close - 0.2 * np.sin(t / 7.0)
        high = np.maximum(open_, close) + 0.25 + 0.05 * np.cos(t / 3.0)
        low = np.minimum(open_, close) - 0.25 - 0.05 * np.sin(t / 4.0)
        volume = 100000 + 20000 * (1.0 + np.sin(t / 13.0))
        return _clean_ohlcv(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
        )


def _get_json(url: str) -> dict:
    req = Request(url, headers={"User-Agent": "MSwarms realtime stock demo/1.0"})
    with urlopen(req, timeout=30) as res:
        return json.loads(res.read().decode("utf-8"))


def _to_binance_symbol(symbol: str) -> str:
    symbol = symbol.upper().replace("/", "").replace("-", "")
    if symbol.endswith("USD") and not symbol.endswith("USDT"):
        symbol = f"{symbol[:-3]}USDT"
    return symbol


def _to_binance_interval(interval: str) -> str:
    interval = interval.lower()
    if interval.endswith("min"):
        interval = interval.replace("min", "m")
    valid = {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w", "1M"}
    if interval not in valid:
        raise ValueError(f"Unsupported Binance interval: {interval}")
    return interval


def _range_to_milliseconds(data_range: str) -> int:
    text = data_range.strip().lower()
    units = {
        "m": 60 * 1000,
        "h": 60 * 60 * 1000,
        "d": 24 * 60 * 60 * 1000,
        "w": 7 * 24 * 60 * 60 * 1000,
        "mo": 30 * 24 * 60 * 60 * 1000,
    }
    for suffix in ["mo", "w", "d", "h", "m"]:
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * units[suffix])
    raise ValueError(f"Unsupported range format for Binance: {data_range}")


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    df = df[df["close"] > 0]
    return df.reset_index(drop=True)



def _filter_regular_hours(df: pd.DataFrame, include_prepost: bool) -> pd.DataFrame:
    if include_prepost or df.empty:
        return df.reset_index(drop=True)
    ts_et = df["timestamp"].dt.tz_convert("America/New_York")
    minutes = ts_et.dt.hour * 60 + ts_et.dt.minute
    is_weekday = ts_et.dt.weekday < 5
    is_regular = is_weekday & (minutes >= 9 * 60 + 30) & (minutes <= 16 * 60)
    return df.loc[is_regular].reset_index(drop=True)


def make_stock_features(btc_df: pd.DataFrame, eth_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eth_close = eth_df[["timestamp", "close"]].rename(columns={"close": "eth_close"})
    market_df = pd.merge(btc_df, eth_close, on="timestamp", how="inner")
    market_df = market_df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)

    btc_close = market_df["close"].clip(lower=1e-12)
    eth_close = market_df["eth_close"].clip(lower=1e-12)
    btc_return = np.log(btc_close).diff()

    features = pd.DataFrame(index=market_df.index)
    features["btc_return"] = btc_return
    features["btc_volume_change"] = np.log1p(market_df["volume"].fillna(0).clip(lower=0)).diff()
    features["btc_volatility"] = btc_return.rolling(20, min_periods=5).std()
    features["eth_return"] = np.log(eth_close).diff()
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return features[FEATURE_COLUMNS].astype(float), market_df


def make_time_sequence(features: pd.DataFrame, name: str, scaler=None) -> TimeSequence:
    ts = TimeSequence()
    ts.set_df(df_X=features, name=name)
    ts.normalize_seq_X(scaler=scaler)
    return ts


def train_mswarms(features: pd.DataFrame, args) -> tuple[MSwarms_CORE, TimeSequence]:
    train_features = features.copy() if args.train_bars == 0 else features.tail(args.train_bars)
    msws = MSwarms_CORE(str(args.ini), _slash_dir(args.output_dir))
    if len(train_features) <= msws.params.len_monads:
        raise RuntimeError(
            f"Need more than len_monads={msws.params.len_monads} training bars; got {len(train_features)}. "
            "Increase --range or reduce MSwarms window settings."
        )
    if train_features.shape[1] != msws.params.dim_seq_X:
        raise ValueError(
            f"params dim_seq_X={msws.params.dim_seq_X}, but stock features={train_features.shape[1]}"
        )
    logger.info(
        "training_bars=%d monads=%d levels=%d internal_models=%d topk=%d swarms=%d dim_hidden=%d",
        len(train_features),
        msws.params.num_monads,
        msws.params.num_levels,
        msws.params.num_monads * msws.params.num_levels,
        msws.params.num_prediction_topk,
        msws.params.num_swarms,
        msws.params.model_monads.get("dim_hidden", -1),
    )
    split_idx = len(train_features) // 2
    if args.no_history_adaptation or split_idx <= msws.params.len_monads:
        init_features = train_features
        adapt_features = train_features.iloc[0:0]
    else:
        init_features = train_features.iloc[:split_idx]
        adapt_features = train_features.iloc[split_idx:]

    logger.info(
        "history_mode=%s initial_bars=%d adaptation_bars=%d",
        "plain" if args.no_history_adaptation or len(adapt_features) == 0 else "split-adapt",
        len(init_features),
        len(adapt_features),
    )

    ts_train = make_time_sequence(init_features, "stock_train")
    ts_train.generate_multi_scale_seq_X_H(
        num_levels=msws.params.num_levels,
        len_moving_average_H=msws.params.len_moving_average_H,
        viz=False,
        fn=str(Path(args.output_dir) / "data_train_mscale_H.png"),
    )
    msws.monad_set_H = mswarms_core_mod._create_monads_H(msws.params, ts_train)
    msws.segmentation(None, viz=False, savefig=False)
    msws.mscan_train = MSwarms_CORE.MScan(msws.params, ts_train)

    if len(adapt_features) > msws.params.len_monads:
        ts_adapt = make_time_sequence(adapt_features, "stock_adapt", scaler=ts_train.scaler)
        ts_adapt.generate_multi_scale_seq_X_H(
            num_levels=msws.params.num_levels,
            len_moving_average_H=msws.params.len_moving_average_H,
            viz=False,
            fn=str(Path(args.output_dir) / "data_adapt_mscale_H.png"),
        )
        msws.mscan_adapt = msws.mswarms_scan(ts_adapt, want_model_update=True)
        msws.segmentation(None, viz=False, savefig=False)

    return msws, ts_train


def forecast_live_window(msws: MSwarms_CORE, ts_live: TimeSequence) -> ForecastResult:
    params = msws.params
    if not hasattr(ts_live, "seq_X_H"):
        ts_live.generate_multi_scale_seq_X_H(
            num_levels=params.num_levels,
            len_moving_average_H=params.len_moving_average_H,
            viz=False,
        )

    t_e = ts_live.len_seq_X
    if t_e < params.len_current_window:
        raise ValueError(f"Need at least {params.len_current_window} live bars; got {t_e}.")

    monad_set_H_t = utl.dcopy(msws.monad_set_H)
    t_s = t_e - params.len_current_window
    trange_C = range(t_s, t_e)
    seq_X_C = ts_live.seq_X[t_s:t_e]
    seq_X_C_H = [ts_live.seq_X_H[j][t_s:t_e] for j in range(params.num_levels)]

    fitness_err = np.zeros(params.num_monads)
    if params.use_static_model:
        for j in range(params.num_levels):
            monad_set_H_t[id_STATIC][j].update(trange_C, seq_X_C_H[j], method="LS", WFIT=params.type_fit)

    for i in range(params.num_monads):
        for j in range(params.num_levels):
            pred = monad_set_H_t[i][j].seq_X_pred[0 : params.len_current_window]
            fitness_err[i] += utl.accuracy(seq_X_C_H[j], pred, "RMSE")

    topk_idx = np.argsort(fitness_err)[0 : params.num_prediction_topk]
    candidates = np.zeros((params.num_prediction_topk, params.len_monads, params.dim_seq_X))

    for rank, monad_idx in enumerate(topk_idx):
        for j in range(params.num_levels):
            monad_set_H_t[monad_idx][j].update(trange_C, seq_X_C_H[j], method="LS", WFIT=params.type_fit)
            candidates[rank] += monad_set_H_t[monad_idx][j].generate_seq_X_pred(
                len_seq_X_pred=params.len_monads
            )

    fitness = _compute_Fitness_of_topk_candid(params, seq_X_C, candidates)
    seq_X_CFP_pred = np.zeros((params.len_monads, params.dim_seq_X))
    for rank in range(params.num_prediction_topk):
        seq_X_CFP_pred += fitness[rank] * candidates[rank]

    fitness_for_regime = np.zeros(params.num_monads)
    if np.nansum(fitness) > 0:
        fitness_for_regime[topk_idx] = fitness
    else:
        topk_err = fitness_err[topk_idx]
        topk_score = 1.0 / (topk_err + 1e-12)
        fitness_for_regime[topk_idx] = topk_score / np.nansum(topk_score)
    regime_scores = msws.seg.compute_swarm_Matrix(fitness_for_regime, msws.assign_Matrix)
    current_regime = int(np.nanargmax(regime_scores)) if len(regime_scores) else -1

    queen_ids = [int(q) for q in msws.queen_id_set]
    regime_candidates = np.zeros((len(queen_ids), params.len_monads, params.dim_seq_X))
    for regime_idx, queen_idx in enumerate(queen_ids):
        for j in range(params.num_levels):
            monad_set_H_t[queen_idx][j].update(trange_C, seq_X_C_H[j], method="LS", WFIT=params.type_fit)
            regime_candidates[regime_idx] += monad_set_H_t[queen_idx][j].generate_seq_X_pred(
                len_seq_X_pred=params.len_monads
            )

    future_scaled = seq_X_CFP_pred[params.len_current_window :]
    regime_future_scaled = regime_candidates[:, params.len_current_window :, :]
    return future_scaled, topk_idx, fitness, regime_scores, current_regime, queen_ids, regime_future_scaled


def scaled_forecast_to_prices(future_scaled: np.ndarray, scaler, latest_price: float) -> tuple[np.ndarray, np.ndarray]:
    future_features = scaler.inverse_transform(future_scaled)
    log_returns = np.nan_to_num(future_features[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
    price_path = latest_price * np.exp(np.cumsum(log_returns))
    return future_features, price_path


def scaled_regime_forecasts_to_prices(regime_scaled: np.ndarray, scaler, latest_price: float) -> np.ndarray:
    if regime_scaled.size == 0:
        return np.zeros((0, 0))
    n_regimes, n_steps, n_features = regime_scaled.shape
    regime_features = scaler.inverse_transform(regime_scaled.reshape(n_regimes * n_steps, n_features))
    regime_features = regime_features.reshape(n_regimes, n_steps, n_features)
    log_returns = np.nan_to_num(regime_features[:, :, 0], nan=0.0, posinf=0.0, neginf=0.0)
    return latest_price * np.exp(np.cumsum(log_returns, axis=1))


def maybe_update_monads(
    msws: MSwarms_CORE,
    ts_live: TimeSequence,
    frame_idx: int,
    latest_time: pd.Timestamp,
    last_bar_time: Optional[pd.Timestamp],
    args,
) -> bool:
    if args.monad_update_every <= 0:
        return False
    if last_bar_time == latest_time:
        return False
    if frame_idx == 0 or frame_idx % args.monad_update_every != 0:
        return False
    if not hasattr(ts_live, "seq_X_H"):
        ts_live.generate_multi_scale_seq_X_H(
            num_levels=msws.params.num_levels,
            len_moving_average_H=msws.params.len_moving_average_H,
            viz=False,
        )

    mscan_live = getattr(msws, "mscan_live_update", None)
    if mscan_live is None or mscan_live.len_seq_X != ts_live.len_seq_X:
        mscan_live = MSwarms_CORE.MScan(msws.params, ts_live)
    else:
        mscan_live.ts_scan = ts_live
    _mswarms_update_monads(msws, mscan_live, ts_live.len_seq_X - 1)
    msws.mscan_live_update = mscan_live
    return True


def maybe_refresh_regimes(
    msws: MSwarms_CORE,
    frame_idx: int,
    latest_time: pd.Timestamp,
    last_bar_time: Optional[pd.Timestamp],
    args,
) -> bool:
    if args.regime_refresh_every <= 0:
        return False
    if last_bar_time == latest_time:
        return False
    if frame_idx == 0 or frame_idx % args.regime_refresh_every != 0:
        return False
    msws.segmentation(None, viz=False, savefig=False)
    return True



def render_plot(df: pd.DataFrame, feature_history: pd.DataFrame, result: ForecastResult, args, frame_idx: int) -> Path:
    outdir = Path(args.output_dir)
    frames_dir = outdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    history = df.tail(args.plot_bars).copy()
    feature_history = feature_history.tail(args.plot_bars).copy()
    forecast_x = np.arange(len(history), len(history) + len(result.price_forecast))
    connected_forecast_x = np.r_[len(history) - 1, forecast_x]
    connected_price_forecast = np.r_[result.latest_price, result.price_forecast]
    display_tz = args.display_tz
    now_dt = result.latest_timestamp.tz_convert(display_tz)
    now_label = now_dt.strftime("%Y-%m-%d %H:%M %Z")
    collected_label = result.collected_at.tz_convert(display_tz).strftime("%Y-%m-%d %H:%M:%S %Z")

    fig, axes = matplotlib.pyplot.subplots(
        7,
        1,
        figsize=(11, 10),
        gridspec_kw={"height_ratios": [3, 1.5, 1, 1, 1, 1, 1.1]},
    )
    ax_price = axes[0]
    ax_regime = axes[1]
    feature_axes = axes[2:6]
    ax_meta = axes[6]
    ax_price.plot(np.arange(len(history)), history["close"], label="close", color="#1f77b4", linewidth=1.8)
    ax_price.plot(connected_forecast_x, connected_price_forecast, label="MSwarms forecast", color="#d62728", linewidth=2.0)
    if result.actual_price_future is not None:
        actual_len = min(len(result.actual_price_future), len(result.price_forecast))
        ax_price.plot(
            forecast_x[:actual_len],
            result.actual_price_future[:actual_len],
            label="actual future",
            color="#2ca02c",
            linewidth=2.0,
            linestyle="--",
        )
    ax_price.axvline(len(history) - 1, color="#444444", linewidth=1.0, linestyle="--")
    mode_label = "backtest" if args.backtest else "realtime"
    ax_price.set_title(f"{args.symbol.upper()} {mode_label} MSwarms forecast  |  cutoff {now_label}")
    ax_price.set_xlabel("Bar index")
    ax_price.set_ylabel("Price")
    ax_price.legend(loc="upper left")
    ax_price.grid(True, alpha=0.25)

    ax_regime.plot(np.arange(len(history)), history["close"], color="#9aa0a6", linewidth=1.0, alpha=0.55, label="close")
    for regime_idx, queen_id in enumerate(result.queen_ids):
        if regime_idx >= len(result.regime_price_forecasts):
            continue
        connected_regime_price = np.r_[result.latest_price, result.regime_price_forecasts[regime_idx]]
        is_current = regime_idx == result.current_regime
        ax_regime.plot(
            connected_forecast_x,
            connected_regime_price,
            linewidth=2.0 if is_current else 1.2,
            linestyle="-" if is_current else "--",
            alpha=0.95 if is_current else 0.55,
            label=f"regime {regime_idx} queen {queen_id}",
        )
    ax_regime.axvline(len(history) - 1, color="#444444", linewidth=0.8, linestyle="--")
    ax_regime.set_ylabel("Regimes")
    ax_regime.grid(True, alpha=0.2)
    ax_regime.legend(loc="upper left", fontsize=8)

    x_hist = np.arange(len(feature_history))
    for col_idx, col in enumerate(FEATURE_COLUMNS):
        ax = feature_axes[col_idx]
        connected_feature_forecast = np.r_[feature_history[col].iloc[-1], result.feature_forecast[:, col_idx]]
        ax.plot(x_hist, feature_history[col], label=col, color="#1f77b4", linewidth=1.2)
        ax.plot(connected_forecast_x, connected_feature_forecast, label="forecast", color="#d62728", linewidth=1.4)
        ax.axvline(len(history) - 1, color="#444444", linewidth=0.8, linestyle="--")
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.2)
        if col_idx == 0:
            ax.legend(loc="upper left", fontsize=8)

    ax_meta.axis("off")
    forecast_text = ", ".join([f"{p:.2f}" for p in result.price_forecast[: min(6, len(result.price_forecast))]])
    score_text = ""
    if result.actual_price_future is not None:
        actual_len = min(len(result.actual_price_future), len(result.price_forecast))
        diff = result.price_forecast[:actual_len] - result.actual_price_future[:actual_len]
        rmse = float(np.sqrt(np.nanmean(diff ** 2)))
        mae = float(np.nanmean(np.abs(diff)))
        score_text = f"  actual_rmse={rmse:.4f}  actual_mae={mae:.4f}"
    ax_meta.text(
        0.01,
        0.65,
        f"latest={result.latest_price:.2f}  next={forecast_text}{score_text}",
        fontsize=10,
        transform=ax_meta.transAxes,
    )
    session_label = "regular+prepost" if args.include_prepost else "regular"
    regime_text = np.round(result.regime_scores, 3).tolist()
    ax_meta.text(
        0.01,
        0.25,
        f"collected_at={collected_label}  session={session_label}  current_regime={result.current_regime}  regime_scores={regime_text}  queens={result.queen_ids}  top monads={result.topk_idx.tolist()}  fitness={np.round(result.fitness, 3).tolist()}",
        fontsize=9,
        transform=ax_meta.transAxes,
    )

    fig.tight_layout()
    frame_path = frames_dir / f"stock_forecast_{frame_idx:05d}.png"
    latest_path = outdir / "latest_forecast.png"
    fig.savefig(frame_path, dpi=140)
    fig.savefig(latest_path, dpi=140)
    if args.show:
        matplotlib.pyplot.pause(0.01)
    else:
        matplotlib.pyplot.close(fig)
    return latest_path

def run(args) -> None:
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as _plt  # noqa: F401

    mswarms_core_mod.MULTIPROCESSING_MONAD_CREATION = False
    mswarms_core_mod.MULTIPROCESSING_MONAD_UPDATE = False
    mswarms_core_mod.MULTIPROCESSING_MONAD_UPDATE_scan = False

    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    client = StockDataClient(
        provider=args.provider,
        symbol=args.symbol,
        interval=args.interval,
        data_range=args.range,
        api_key=args.api_key or os.getenv("ALPHA_VANTAGE_API_KEY", ""),
        include_prepost=args.include_prepost,
    )
    eth_client = StockDataClient(
        provider=args.provider,
        symbol=args.eth_symbol,
        interval=args.interval,
        data_range=args.range,
        api_key=args.api_key or os.getenv("ALPHA_VANTAGE_API_KEY", ""),
        include_prepost=args.include_prepost,
    )

    msws: Optional[MSwarms_CORE] = None
    ts_train: Optional[TimeSequence] = None
    last_bar_time: Optional[pd.Timestamp] = None

    for frame_idx in range(args.updates):
        try:
            df = client.fetch()
            eth_df = eth_client.fetch()
            collected_at = pd.Timestamp.now(tz="UTC")
            features, market_df = make_stock_features(df, eth_df)
        except Exception as exc:
            logger.exception("market data fetch failed; retrying after %.1f seconds", args.poll_seconds)
            if frame_idx < args.updates - 1:
                time.sleep(args.poll_seconds)
                continue
            raise exc

        min_bars = args.live_bars + (args.backtest_bars if args.backtest else 0)
        if args.train_bars > 0:
            min_bars += args.train_bars
        if len(features) < min_bars:
            raise RuntimeError(f"Need at least {min_bars} bars from API; got {len(features)}.")

        cutoff_idx = len(features) - args.backtest_bars if args.backtest else len(features)
        visible_df = market_df.iloc[:cutoff_idx].copy()
        visible_features = features.iloc[:cutoff_idx].copy()
        actual_future = None
        actual_timestamps = None
        if args.backtest:
            actual_future = market_df["close"].iloc[cutoff_idx:].to_numpy(dtype=float)
            actual_timestamps = market_df["timestamp"].iloc[cutoff_idx:]

        latest_time = visible_df["timestamp"].iloc[-1]
        should_train = msws is None or (
            args.retrain_every > 0 and frame_idx > 0 and frame_idx % args.retrain_every == 0
        )
        if should_train:
            msws, ts_train = train_mswarms(visible_features.iloc[: -args.live_bars], args)

        live_features = visible_features.tail(args.live_bars)
        ts_live = make_time_sequence(live_features, "stock_live", scaler=ts_train.scaler)
        monads_updated = maybe_update_monads(msws, ts_live, frame_idx, latest_time, last_bar_time, args)
        regimes_refreshed = maybe_refresh_regimes(msws, frame_idx, latest_time, last_bar_time, args)
        (
            future_scaled,
            topk_idx,
            fitness,
            regime_scores,
            current_regime,
            queen_ids,
            regime_future_scaled,
        ) = forecast_live_window(msws, ts_live)
        future_features, price_forecast = scaled_forecast_to_prices(
            future_scaled,
            ts_train.scaler,
            latest_price=float(visible_df["close"].iloc[-1]),
        )
        regime_price_forecasts = scaled_regime_forecasts_to_prices(
            regime_future_scaled,
            ts_train.scaler,
            latest_price=float(visible_df["close"].iloc[-1]),
        )
        result = ForecastResult(
            feature_forecast=future_features,
            price_forecast=price_forecast,
            latest_price=float(visible_df["close"].iloc[-1]),
            latest_timestamp=latest_time,
            topk_idx=topk_idx,
            fitness=fitness,
            regime_scores=regime_scores,
            current_regime=current_regime,
            queen_ids=queen_ids,
            regime_price_forecasts=regime_price_forecasts,
            collected_at=collected_at,
            actual_price_future=actual_future,
            actual_timestamps=actual_timestamps,
        )

        plot_start = max(0, cutoff_idx - args.plot_bars)
        plot_df = market_df.iloc[plot_start:cutoff_idx].copy()
        plot_features = features.iloc[plot_start:cutoff_idx].copy()
        latest_plot = render_plot(plot_df, plot_features, result, args, frame_idx)
        _write_forecast_csv(args.output_dir / "latest_forecast.csv", result)

        status = "new bar" if last_bar_time != latest_time else "same bar"
        if monads_updated:
            status += ", monad updated"
        if regimes_refreshed:
            status += ", regimes refreshed"
        latest_time_label = latest_time.tz_convert(args.display_tz).strftime("%Y-%m-%d %H:%M %Z")
        logger.info(
            "[%s] %s close=%.4f forecast_next=%.4f plot=%s",
            status,
            latest_time_label,
            result.latest_price,
            result.price_forecast[0],
            latest_plot,
        )
        last_bar_time = latest_time

        if frame_idx < args.updates - 1:
            time.sleep(args.poll_seconds)


def _write_forecast_csv(path: Path, result: ForecastResult) -> None:
    df = pd.DataFrame(result.feature_forecast, columns=FEATURE_COLUMNS)
    df.insert(0, "step", np.arange(1, len(df) + 1))
    df["price_forecast"] = result.price_forecast
    df["current_regime"] = result.current_regime
    for regime_idx, score in enumerate(result.regime_scores):
        df[f"regime_{regime_idx}_score"] = score
    if result.actual_price_future is not None:
        actual_len = min(len(result.actual_price_future), len(df))
        df["actual_price"] = np.nan
        df.loc[: actual_len - 1, "actual_price"] = result.actual_price_future[:actual_len]
        df["error"] = df["price_forecast"] - df["actual_price"]
    df.to_csv(path, index=False)


def _slash_dir(path: Path) -> str:
    text = str(path)
    if not text.endswith(("/", "\\")):
        text += os.sep
    return text


def parse_args(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description="Realtime stock forecast demo using MSwarms.")
    parser.add_argument("--symbol", default="BTC-USD", help="Primary symbol used for price forecasting.")
    parser.add_argument("--eth-symbol", default="ETH-USD", help="ETH symbol used for the fourth input feature.")
    parser.add_argument("--provider", choices=["yahoo", "binance", "alphavantage", "demo"], default="yahoo")
    parser.add_argument("--api-key", default="", help="Alpha Vantage API key. Defaults to ALPHA_VANTAGE_API_KEY.")
    parser.add_argument("--interval", default="1m", help="Yahoo/Binance: 1m/5m/1d etc. Alpha Vantage: 1min/5min/15min/30min/60min.")
    parser.add_argument("--range", default="5d", help="Yahoo/Binance chart range, e.g. 1d, 5d, 1mo. Ignored by Alpha Vantage.")
    parser.add_argument("--display-tz", default="America/New_York", help="Timezone used in plot labels. Default is US Eastern time for NASDAQ/NYSE.")
    parser.add_argument("--include-prepost", action="store_true", help="Include pre-market and after-hours bars. Default uses regular US session only.")
    parser.add_argument("--ini", type=Path, default=PKG_DIR / "params_stock_realtime.ini")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "demo_output" / "stock_realtime")
    parser.add_argument("--train-bars", type=int, default=0, help="Training bars for initial monads. 0 uses all available past bars before the live window.")
    parser.add_argument("--live-bars", type=int, default=150)
    parser.add_argument("--plot-bars", type=int, default=60)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--backtest", action="store_true", help="Hide the last bars and compare forecast against actual future prices.")
    parser.add_argument("--backtest-bars", type=int, default=30, help="Number of final bars reserved as actual future in --backtest mode.")
    parser.add_argument("--retrain-every", type=int, default=0, help="Retrain every N updates. 0 means train once.")
    parser.add_argument("--monad-update-every", type=int, default=15, help="Create and swap in one newborn monad every N new-bar updates. 0 disables partial monad updates.")
    parser.add_argument("--regime-refresh-every", type=int, default=30, help="Recompute all regime queens and the monad assignment matrix every N new-bar updates. 0 disables live reclustering.")
    parser.add_argument("--no-history-adaptation", action="store_true", help="Disable split-history adaptation and train initial monads on all training bars.")
    parser.add_argument("--show", action="store_true", help="Show an interactive Matplotlib window.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    if args.provider == "alphavantage" and args.interval.endswith("m"):
        args.interval = args.interval.replace("m", "min")
    if args.train_bars < 0 or args.live_bars <= 0:
        raise ValueError("--train-bars must be >= 0 and --live-bars must be positive.")
    if args.updates <= 0:
        raise ValueError("--updates must be positive.")
    if args.monad_update_every < 0:
        raise ValueError("--monad-update-every must be >= 0.")
    if args.regime_refresh_every < 0:
        raise ValueError("--regime-refresh-every must be >= 0.")
    if args.backtest_bars <= 0:
        raise ValueError("--backtest-bars must be positive.")
    return args


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()























