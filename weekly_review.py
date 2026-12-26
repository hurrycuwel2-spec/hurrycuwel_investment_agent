import os
import csv
import json
import math
import io
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.utils import formatdate
from datetime import datetime, timezone, timedelta
from collections import defaultdict
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from google import genai

CONFIG_PATH = os.environ.get("CONFIG_PATH", "config.json")
HISTORY_CSV = os.environ.get("HISTORY_CSV", "trade_history.csv")


def load_config() -> dict:
    cfg = {
        "risk": {
            "MAX_RISK_PER_TRADE_JPY": 10000,
            "MAX_POSITION_AMOUNT_JPY": 300000,
            "RR_RATIO": 1.8,
            "ATR_MULTIPLIER": 1.5,
            "RSI_UPPER_LIMIT": 65.0,
            "EARNINGS_ALERT_DAYS": 7,
            "COOLDOWN_DAYS": 3,
        },
        "review": {
            "DEDUP_SAME_DAY_TICKER": True,
            "ONLY_ORDERED": False,
        },
    }
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg["risk"].update(data.get("risk", {}))
            cfg["review"].update(data.get("review", {}))
        except Exception as e:
            print(f"[WARN] config.json 読み込み失敗: {e}")
    return cfg


def _safe_float(val) -> float | None:
    if val is None:
        return None
    s = str(val).replace(",", "").replace("円", "").replace("$", "").strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    try:
        num = float(s)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except ValueError:
        return None


def _format_jpy(val: float, show_plus: bool = False) -> str:
    rounded = int(round(val))
    if show_plus and rounded > 0:
        return f"+{rounded:,}円"
    return f"{rounded:,}円"


def get_usdjpy_rate() -> float:
    try:
        fx = yf.download("USDJPY=X", period="5d", interval="1d", progress=False, auto_adjust=False)
        if fx is not None and not fx.empty:
            if isinstance(fx.columns, pd.MultiIndex):
                fx.columns = fx.columns.get_level_values(0)
            rate = _safe_float(fx["Close"].dropna().iloc[-1])
            if rate and 80.0 < rate < 250.0:
                return round(rate, 2)
    except Exception as e:
        print(f"[WARN] 為替レート取得失敗のため150.0円を使用: {e}")
    return 150.0


def _pick(row: dict, *keys: str) -> str:
    for k in keys:
        if k in row and row[k] is not None:
            val = str(row[k]).strip()
            if val != "":
                return val
    return ""


def load_history(csv_path: str, dedup: bool, only_ordered: bool) -> list[dict]:
    if not os.path.exists(csv_path):
        print(f"[WARN] CSVが見つかりません: {csv_path}")
        return []

    raw_text = None
    for enc in ("utf-8-sig", "cp932", "utf-8"):
        try:
            with open(csv_path, "r", encoding=enc, newline="") as f:
                raw_text = f.read()
            break
        except UnicodeDecodeError:
            continue
    if raw_text is None:
        return []

    rows = []
    seen = set()
    reader = csv.DictReader(raw_text.splitlines())
    for row in reader:
        norm = {(k or "").strip().lstrip("\ufeff"): v for k, v in row.items()}

        date_str = _pick(norm, "signal_date", "通知日", "日付", "date")
        code = _pick(norm, "code", "銘柄コード", "コード", "ticker")
        name = _pick(norm, "name", "銘柄名", "銘柄") or code
        ordered = _pick(norm, "actual_traded", "実発注有無", "発注")

        if only_ordered and ordered in ("", "0", "false", "False", "no", "No"):
            continue
        if dedup and date_str and code:
            key = (date_str, code)
            if key in seen:
                continue
            seen.add(key)

        norm["通知日"] = date_str
        norm["銘柄コード"] = code
        norm["銘柄名"] = name
        norm["実発注有無"] = ordered
        norm["