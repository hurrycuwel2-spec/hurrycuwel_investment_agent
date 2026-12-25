import os
import csv
import time
import argparse
import smtplib
from email.mime.text import MIMEText
from email.utils import formatdate
from datetime import datetime, timezone, timedelta
import math
import pandas as pd
import yfinance as yf
from google import genai


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or str(val).strip() == "":
        return default
    return int(float(val))


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None or str(val).strip() == "":
        return default
    return float(val)


# ==========================================
# 1. 資金・リスク管理ルール（環境変数で上書き可能）
# ==========================================
MAX_RISK_PER_TRADE_JPY = _env_int("MAX_RISK_PER_TRADE_JPY", 10000)      # 1トレードあたりの最大許容損失額（円）
MAX_POSITION_AMOUNT_JPY = _env_int("MAX_POSITION_AMOUNT_JPY", 300000)    # 1銘柄あたりの最大投資上限額（円）
RR_RATIO = _env_float("RR_RATIO", 1.8)                                   # 目標リスクリワード比（短期回転向けに1.8）
ATR_MULTIPLIER = _env_float("ATR_MULTIPLIER", 1.5)                       # 損切り幅の目安（ATR14 × 倍率）
RSI_UPPER_LIMIT = _env_float("RSI_UPPER_LIMIT", 65.0)                    # RSI上限フィルター（65超の高値圏は除外）
EARNINGS_ALERT_DAYS = _env_int("EARNINGS_ALERT_DAYS", 7)                 # 決算発表までこの日数以内なら自動除外
COOLDOWN_DAYS = _env_int("COOLDOWN_DAYS", 3)                             # 未決済のまま再通知を抑止する日数（0で無効）
MAX_CANDIDATES = _env_int("MAX_CANDIDATES", 3)                           # 1回の通知で抽出する最大銘柄数
HISTORY_CSV = os.environ.get("HISTORY_CSV", "trade_history.csv")

# ==========================================
# 2. 監視リスト（国内30銘柄 ＋ 米国20銘柄 = 計50銘柄）
# ==========================================
WATCHLIST_JP = [
    {"code": "9432.T", "name": "日本電信電話（NTT）"},
    {"code": "9433.T", "name": "KDDI"},
    {"code": "9434.T", "name": "ソフトバンク"},
    {"code": "8306.T", "name": "三菱UFJフィナンシャル・グループ"},
    {"code": "8316.T", "name": "三井住友フィナンシャルグループ"},
    {"code": "8411.T", "name": "みずほフィナンシャルグループ"},
    {"code": "7203.T", "name": "トヨタ自動車"},
    {"code": "7267.T", "name": "本田技研工業"},
    {"code": "6758.T", "name": "ソニーグループ"},
    {"code": "6501.T", "name": "日立製作所"},
    {"code": "6702.T", "name": "富士通"},
    {"code": "7011.T", "name": "三菱重工業"},
    {"code": "7012.T", "name": "川崎重工業"},
    {"code": "8058.T", "name": "三菱商事"},
    {"code": "8001.T", "name": "伊藤忠商事"},
    {"code": "8031.T", "name": "三井物産"},
    {"code": "4502.T", "name": "武田薬品工業"},
    {"code": "4503.T", "name": "アステラス製薬"},
    {"code": "2914.T", "name": "日本たばこ産業（JT）"},
    {"code": "5401.T", "name": "日本製鉄"},
    {"code": "6098.T", "name": "リクルートホールディングス"},
    {"code": "6861.T", "name": "キーエンス"},
    {"code": "6367.T", "name": "ダイキン工業"},
    {"code": "4661.T", "name": "オリエンタルランド"},
    {"code": "7974.T", "name": "任天堂"},
    {"code": "9983.T", "name": "ファーストリテイリング"},
    {"code": "4063.T", "name": "信越化学工業"},
    {"code": "8035.T", "name": "東京エレクトロン"},
    {"code": "6857.T", "name": "アドバンテスト"},
    {"code": "1812.T", "name": "鹿島建設"},
]

WATCHLIST_US = [
    {"code": "NVDA", "name": "NVIDIA"},
    {"code": "AAPL", "name": "Apple"},
    {"code": "MSFT", "name": "Microsoft"},
    {"code": "AMZN", "name": "Amazon.com"},
    {"code": "GOOGL", "name": "Alphabet (Class A)"},
    {"code": "META", "name": "Meta Platforms"},
    {"code": "TSLA", "name": "Tesla"},
    {"code": "AVGO", "name": "Broadcom"},
    {"code": "PLTR", "name": "Palantir Technologies"},
    {"code": "AMD", "name": "Advanced Micro Devices"},
    {"code": "COST", "name": "Costco Wholesale"},
    {"code": "NFLX", "name": "Netflix"},
    {"code": "CRM", "name": "Salesforce"},
    {"code": "JPM", "name": "JPMorgan Chase"},
    {"code": "V", "name": "Visa"},
    {"code": "UNH", "name": "UnitedHealth Group"},
    {"code": "LLY", "name": "Eli Lilly"},
    {"code": "GE", "name": "GE Aerospace"},
    {"code": "CAT", "name": "Caterpillar"},
    {"code": "QQQ", "name": "Invesco QQQ Trust (ETF)"},
]


def get_usdjpy_rate() -> float:
    """最新のUSD/JPYレートを取得する（失敗時はフォールバック値150.0）"""
    try:
        fx = yf.download("USDJPY=X", period="5d", interval="1d", progress=False, auto_adjust=False)
        if fx is not None and not fx.empty:
            if isinstance(fx.columns, pd.MultiIndex):
                fx.columns = fx.columns.get_level_values(0)
            rate = float(fx["Close"].dropna().iloc[-1])
            if 80.0 < rate < 250.0:
                return round(rate, 2)
    except Exception as e:
        print(f"[WARN] 為替レート取得失敗のため150.0円を使用します: {e}")
    return 150.0


def calc_atr14(df: pd.DataFrame) -> float | None:
    if df is None or len(df) < 16:
        return None
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14).mean().iloc[-1]
    if pd.isna(atr) or atr <= 0:
        return None
    return float(atr)


def calc_rsi14(close: pd.Series) -> float | None:
    if close is None or len(close) < 15:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    last_loss = loss.iloc[-1]
    if pd.isna(last_loss) or last_loss == 0:
        return 100.0
    rs = gain.iloc[-1] / last_loss
    return round(float(100 - (100 / (1 + rs))), 1)


def get_open_cooldown_codes(today_jst, cooldown_days: int) -> dict[str, str]:
    """直近cooldown_days日以内に通知され、かつ実績損益が未入力の銘柄コードを返す"""
    if cooldown_days <= 0 or not os.path.exists(HISTORY_CSV):
        return {}

    cutoff = today_jst - timedelta(days=cooldown_days)
    blocked = {}

    try:
        with open(HISTORY_CSV, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                code = (row.get("銘柄コード") or "").strip()
                date_str = (row.get("通知日") or "").strip()
                pnl = (row.get("実績損益") or "").strip()
                if not code or not date_str:
                    continue
                # 実績損益が入力済み＝決済済みとみなして再通知を許可
                if pnl != "":
                    continue
                try:
                    row_date = datetime.fromisoformat(date_str[:10]).date()
                except ValueError:
                    continue
                if cutoff <= row_date <= today_jst:
                    blocked[code] = date_str
    except Exception as e:
        print(f"[WARN] クールダウン履歴の読み込みに失敗: {e}")

    return blocked


def get_qualitative_info(ticker: str, today_jst, earnings_alert_days: int) -> dict:
    """yfinanceから直近ニュース見出しと次回決算予定日を取得する"""
    info = {
        "news_headlines": [],
        "earnings_date": None,
        "earnings_days_left": None,
        "upcoming_earnings": False,
    }
    try:
        t_obj = yf.Ticker(ticker)

        try:
            raw_news = t_obj.news or []
            headlines = []
            for item in raw_news[:5]:
                if not isinstance(item, dict):
                    continue
                title = item.get("title")
                if not title and isinstance(item.get("content"), dict):
                    title = item["content"].get("title")
                if title:
                    headlines.append(str(title).strip())
            info["news_headlines"] = headlines
        except Exception:
            pass

        try:
            cal = t_obj.calendar
            earnings_dates = None
            if isinstance(cal, dict):
                earnings_dates = cal.get("Earnings Date")
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                if "Earnings Date" in cal.index:
                    earnings_dates = cal.loc["Earnings Date"].dropna().tolist()

            if earnings_dates:
                next_dt = earnings_dates[0] if isinstance(earnings_dates, (list, tuple)) else earnings_dates
                if hasattr(next_dt, "date"):
                    next_date = next_dt.date()
                elif isinstance(next_dt, str):
                    next_date = datetime.fromisoformat(next_dt[:10]).date()
                else:
                    next_date = None

                if next_date is not None:
                    days_left = (next_date - today_jst).days
                    if days_left >= 0:
                        info["earnings_date"] = str(next_date)
                        info["earnings_days_left"] = days_left
                        if days_left <= earnings_alert_days:
                            info["upcoming_earnings"] = True
        except Exception:
            pass
    except Exception:
        pass

    return info


def build_candidate_data(market: str, fx_rate: float, cfg: dict) -> tuple[list[dict], list[str]]:
    watchlist = WATCHLIST_JP if market == "JP" else WATCHLIST_US
    is_jp = (market == "JP")
    unit_shares = 100 if is_jp else 1
    effective_fx = 1.0 if is_jp else fx_rate

    jst = timezone(timedelta(hours=9))
    today_jst = datetime.now(jst).date()
    cooldown_blocked = get_open_cooldown_codes(today_jst, cfg["cooldown_days"])

    candidates = []
    skipped_logs = []

    for item in watchlist:
        ticker = item["code"]
        name = item["name"]

        if ticker in cooldown_blocked:
            skipped_logs.append(f"{name}: 直近通知({cooldown_blocked[ticker]})が未決済のためクールダウン中")
            continue

        try:
            df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=False)
            if df is None or df.empty or len(df) < 76:
                skipped_logs.append(f"{name}: データ不足")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            close_series = df["Close"].dropna()
            vol_series = df["Volume"].dropna()
            if len(close_series) < 76 or len(vol_series) < 6:
                continue

            decimals = 1 if is_jp else 2
            latest_close = round(float(close_series.iloc[-1]), decimals)
            prev_close = round(float(close_series.iloc[-2]), decimals)
            close_5d_ago = round(float(close_series.iloc[-6]), decimals)

            ma5 = round(float(close_series.rolling(5).mean().iloc[-1]), decimals)
            ma25 = round(float(close_series.rolling(25).mean().iloc[-1]), decimals)
            ma75 = round(float(close_series.rolling(75).mean().iloc[-1]), decimals)

            vol_latest = int(vol_series.iloc[-1])
            vol_avg5 = float(vol_series.rolling(5).mean().iloc[-1])
            vol_ratio_5d = round(vol_latest / vol_avg5, 2) if vol_avg5 > 0 else 0.0

            atr14 = calc_atr14(df)
            rsi14 = calc_rsi14(close_series)
            if atr14 is None or latest_close <= 0:
                continue

            if rsi14 is not None and
