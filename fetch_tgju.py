#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fetch_tgju.py — کلکتور داده TGJU برای Gold4Cast
=================================================
این اسکریپت داده روزانه را مستقیم از API عمومی TGJU می‌گیرد و
فایل نرمال‌شده‌ی مورد نیاز Gold4Cast را می‌سازد:

    date,gold18_toman,usd_irr,xau_usd

واحدها:
  - geram18 (TGJU): ریال → به تومان تبدیل می‌شود (/10)
  - price_dollar_rl (TGJU): ریال
  - ons (TGJU): دلار بر اونس

اجرا:
    python fetch_tgju.py                     # داده را در market_data.csv می‌نویسد
    python fetch_tgju.py --out my_data.csv   # مسیر دلخواه
    python fetch_tgju.py --snapshot          # فقط snapshot لحظه‌ای برای Gold4Cast
                                             # (live_snapshot.csv برای overlay زنده)
نکته:
  - TGJU مرجع قیمت طلا و ارز ایران است (اتحادیه طلا و جواهر تهران).
  - بین‌المللی: انس از همان TGJU گرفته می‌شود تا واحد و منبع یکدست باشد.
  - آخرین ردیف معمولاً «امروز (ناقص)» است؛ در حالت پیش‌فرض حذف نمی‌شود
    ولی می‌توانید با --drop-today حذفش کنید.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import requests

TGJU_API = "https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
SLUG_GOLD18 = "geram18"        # طلای ۱۸ عیار — ریال بر گرم
SLUG_USD = "price_dollar_rl"   # دلار آزاد — ریال
SLUG_OUNCE = "ons"             # انس جهانی — دلار بر اونس

TIMEOUT = 30
HEADERS = {"User-Agent": "Mozilla/5.0 (Gold4Cast data collector)"}


def _clean(x) -> str:
    return re.sub(r"<[^>]+>", "", str(x)).replace(",", "").strip()


def fetch_series(slug: str) -> list[tuple[str, float]]:
    """دریافت سری تاریخی TGJU به صورت [(date_iso, value), ...] مرتب‌شده."""
    url = TGJU_API.format(slug=slug)
    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    rows: list[tuple[str, float]] = []
    for rec in r.json().get("data", []):
        # ساختار ردیف: [قیمت, ?, ?, ?, تغییر, تغییر٪, تاریخ میلادی, تاریخ شمسی]
        try:
            dt = datetime.strptime(str(rec[6]), "%Y/%m/%d")
            val = float(_clean(rec[0]))
        except (ValueError, IndexError, TypeError):
            continue
        rows.append((dt.strftime("%Y-%m-%d"), val))
    rows.sort()
    if not rows:
        raise RuntimeError(f"داده‌ای برای {slug} دریافت نشد")
    return rows


def build_market_csv(out_path: Path, drop_today: bool = False) -> int:
    print("دریافت طلای ۱۸ عیار (geram18)...", flush=True)
    gold = fetch_series(SLUG_GOLD18)
    print(f"  {len(gold)} روز | {gold[0][0]} → {gold[-1][0]}")

    print("دریافت دلار آزاد (price_dollar_rl)...", flush=True)
    usd = dict(fetch_series(SLUG_USD))
    print(f"  {len(usd)} روز")

    print("دریافت انس جهانی (ons)...", flush=True)
    ons = dict(fetch_series(SLUG_OUNCE))
    print(f"  {len(ons)} روز")

    # انس در روزهای تعطیل بازار جهانی هم‌روز ایران نیست؛
    # نزدیک‌ترین قیمت قبلی (forward-fill) استفاده می‌شود.
    ons_dates = sorted(ons)

    def ons_at(date_iso: str) -> float | None:
        i = bisect.bisect_right(ons_dates, date_iso) - 1
        return ons[ons_dates[i]] if i >= 0 else None

    today = datetime.now().strftime("%Y-%m-%d")
    n = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "gold18_toman", "usd_irr", "xau_usd"])
        for d, g in gold:
            if drop_today and d == today:
                continue
            u = usd.get(d)
            o = ons_at(d)
            if u is None or o is None:
                continue
            gold_toman = g / 10.0   # TGJU: ریال → تومان
            w.writerow([d, round(gold_toman, 0), round(u, 0), o])
            n += 1
    return n


def build_live_snapshot(out_path: Path) -> None:
    """فایل live_snapshot.csv برای overlay لحظه‌ای Gold4Cast."""
    print("ساخت snapshot لحظه‌ای...", flush=True)
    gold = fetch_series(SLUG_GOLD18)[-1]
    usd = fetch_series(SLUG_USD)[-1]
    ons = fetch_series(SLUG_OUNCE)[-1]
    now = datetime.now().strftime("%H:%M")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "gold18_toman", "usd_irr", "xau_usd",
                    "gold_quote_time", "usd_quote_time", "xau_quote_time"])
        w.writerow([gold[0], round(gold[1] / 10.0, 0), round(usd[1], 0), ons[1],
                    now, now, now])
    print(f"  نوشته شد: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="کلکتور داده TGJU برای Gold4Cast")
    ap.add_argument("--out", default="market_data.csv", help="مسیر فایل CSV خروجی")
    ap.add_argument("--snapshot", action="store_true",
                    help="فقط snapshot لحظه‌ای (live_snapshot.csv) بساز")
    ap.add_argument("--drop-today", action="store_true",
                    help="ردیف امروز (ناقص) را حذف کن")
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    if args.snapshot:
        build_live_snapshot(out)
        return

    n = build_market_csv(out, drop_today=args.drop_today)
    print(f"\n✅ {n} ردیف در {out} نوشته شد.")
    print("قدم بعدی:  python forecast_xgboost_live.py")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as e:
        sys.exit(f"خطای شبکه در دریافت داده TGJU: {e}")
