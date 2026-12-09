#!/usr/bin/env python3
"""Emit the compact forecast.json feed consumed by the Baran Gold app.

Reads the standard Gold4Cast outputs produced by forecast_xgboost_live.py
(latest_xgboost_forecast.csv) plus the optional live snapshot and scorecard
CSVs, then writes a single small JSON document. The app fetches this file
from the `forecast-data` branch via raw.githubusercontent.com.

Part of the Gold4Cast integration (Apache-2.0, see NOTICE). The Jalali
conversion below is copied from forecast_xgboost_live.py.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
LATEST = ROOT / "latest_xgboost_forecast.csv"
MARKET = ROOT / "market_data.csv"
SNAPSHOT = ROOT / "live_snapshot.csv"
EVALS = ROOT / "forecast_evaluations.csv"
OUT = ROOT / "forecast.json"

SCHEMA = 1
FEED_VERSION = "1.0.3"  # Gold4Cast package version this feed is built from

# Static backtest numbers from the Gold4Cast v1.0 validation (131 origins),
# used until the live scorecard accumulates its own matured evaluations.
VALIDATION_BACKTEST = {
    "source": "gold4cast-v1-backtest-131-origins",
    "directionAccuracyPct": {"3M": 71.76, "6M": 83.97, "12M": 90.08, "all": 81.93},
    "mapePct": {"3M": 12.86, "6M": 18.89, "12M": 29.55, "all": 20.43},
    "bandCoveragePct": {"3M": 68.70, "6M": 61.83, "12M": 63.36},
}

HORIZON_MONTHS = {63: 3, 126: 6, 252: 12}


def gregorian_to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    if gy > 1600:
        jy = 979
        gy -= 1600
    else:
        jy = 0
        gy -= 621
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        365 * gy
        + (gy2 + 3) // 4
        - (gy2 + 99) // 100
        + (gy2 + 399) // 400
        - 80
        + gd
        + g_d_m[gm - 1]
    )
    jy += 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm = 1 + days // 31
        jd = 1 + days % 31
    else:
        jm = 7 + (days - 186) // 30
        jd = 1 + (days - 186) % 30
    return jy, jm, jd


def jalali_string(iso_date: str) -> str:
    gy, gm, gd = (int(x) for x in iso_date.split("-"))
    jy, jm, jd = gregorian_to_jalali(gy, gm, gd)
    return f"{jy:04d}/{jm:02d}/{jd:02d}"


def approx_target_iso(iso_date: str, horizon: int) -> str:
    """Calendar approximation of `horizon` Iranian trading sessions."""
    months = HORIZON_MONTHS.get(int(horizon))
    ts = pd.Timestamp(iso_date)
    if months:
        ts = ts + pd.DateOffset(months=months)
    else:
        ts = ts + pd.Timedelta(days=int(round(horizon * 7 / 5)))
    return str(ts.date())


def build_scorecard() -> dict:
    """Aggregate matured-forecast evaluations when the scorecard has any."""
    if not EVALS.exists():
        return {"evaluations": 0, "byHorizon": {}, "last": None}
    try:
        ev = pd.read_csv(EVALS)
    except Exception:
        return {"evaluations": 0, "byHorizon": {}, "last": None}
    if ev.empty:
        return {"evaluations": 0, "byHorizon": {}, "last": None}

    def agg(frame: pd.DataFrame) -> dict:
        out = {
            "count": int(len(frame)),
            "directionAccuracyPct": round(
                float(pd.to_numeric(frame["direction_correct"], errors="coerce")
                      .astype(float).mean() * 100), 2),
            "meanApePct": round(
                float(pd.to_numeric(frame["ape_pct"], errors="coerce").mean()), 2),
            "insideBandPct": round(
                float(pd.to_numeric(frame["inside_q10_q90"], errors="coerce")
                      .astype(float).mean() * 100), 2),
        }
        return out

    by_horizon = {}
    for label, frame in ev.groupby(ev["label"].astype(str)):
        by_horizon[label] = agg(frame)
    scorecard = {"evaluations": int(len(ev)), "byHorizon": by_horizon,
                 "all": agg(ev)}

    last = ev.sort_values(["forecast_date", "horizon"]).iloc[-1]
    scorecard["last"] = {
        "forecastDate": str(last.get("forecast_date")),
        "label": str(last.get("label")),
        "actualDate": str(last.get("actual_date")),
        "signedErrorPct": round(float(last.get("signed_error_pct", 0.0)), 2),
        "directionCorrect": bool(last.get("direction_correct")),
        "insideBand": bool(last.get("inside_q10_q90")),
    }
    return scorecard


def main() -> int:
    if not LATEST.exists():
        print("latest_xgboost_forecast.csv not found - run "
              "forecast_xgboost_live.py first.", file=sys.stderr)
        return 1
    latest = pd.read_csv(LATEST)
    if latest.empty:
        print("latest forecast CSV is empty.", file=sys.stderr)
        return 1

    data_date = str(latest["data_date"].iloc[0])
    current = float(latest["current_toman"].iloc[0])

    live = None
    if SNAPSHOT.exists():
        try:
            snap = pd.read_csv(SNAPSHOT)
            row = snap.iloc[-1]
            live = {
                "gold18Toman": float(row["gold18_toman"]),
                "usdIrr": float(row["usd_irr"]),
                "xauUsd": float(row["xau_usd"]),
                "quoteTime": str(row.get("gold_quote_time") or ""),
            }
        except Exception as e:
            print(f"live snapshot ignored: {e}", file=sys.stderr)

    horizons = []
    for _, r in latest.sort_values("horizon").iterrows():
        h = int(r["horizon"])
        target = approx_target_iso(data_date, h)
        horizons.append({
            "label": str(r["label"]),
            "tradingDays": h,
            "targetDate": target,
            "targetJalali": jalali_string(target),
            "q10": round(float(r["q10_toman"]), 0),
            "q50": round(float(r["q50_toman"]), 0),
            "q90": round(float(r["q90_toman"]), 0),
            "q10ChangePct": round(float(r["q10_return_pct"]), 2),
            "q50ChangePct": round(float(r["q50_return_pct"]), 2),
            "q90ChangePct": round(float(r["q90_return_pct"]), 2),
        })

    scorecard = build_scorecard()

    feed = {
        "schema": SCHEMA,
        "generatedAtUtc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "name": "Gold4Cast",
            "algo": "XGBoost Quantile Regression (Q10/Q50/Q90)",
            "inputs": ["gold18_toman", "usd_irr", "xau_usd"],
            "packageVersion": FEED_VERSION,
            "license": "Apache-2.0",
        },
        "asOf": {
            "dataDate": data_date,
            "dataJalali": jalali_string(data_date),
            "generatedJalali": jalali_string(
                str(datetime.now(timezone.utc).date())),
        },
        "current": {
            "gold18Toman": current,
            "live": bool(live),
            "liveSnapshot": live,
        },
        "horizons": horizons,
        "scorecard": scorecard,
        "validation": VALIDATION_BACKTEST,
        "dataFreshness": {
            "source": "live-snapshot" if live else "history-csv",
            "lastDate": data_date,
        },
        "disclaimer": (
            "پیش‌بینی آماری است و قطعیت ندارد؛ شوک‌های بازار می‌توانند نتیجه "
            "را عوض کنند. این گزارش به‌تنهایی دستور خرید یا فروش نیست."
        ),
    }

    OUT.write_text(json.dumps(feed, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"Saved: {OUT} ({OUT.stat().st_size} bytes)")
    for hz in horizons:
        print(f"  {hz['label']}: Q50={hz['q50']:,.0f} "
              f"({hz['q50ChangePct']:+.1f}%) band "
              f"[{hz['q10']:,.0f} .. {hz['q90']:,.0f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
