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
# 2. 監視リスト（国内60銘柄 ＋ 米国20銘柄 = 計80銘柄）
# ==========================================
WATCHLIST_JP = [
    # --- 既存30銘柄 ---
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
    # --- 追加30銘柄 ---
    {"code": "9020.T", "name": "東日本旅客鉄道（JR東日本）"},
    {"code": "9021.T", "name": "西日本旅客鉄道（JR西日本）"},
    {"code": "9531.T", "name": "東京ガス"},
    {"code": "9532.T", "name": "大阪ガス"},
    {"code": "9503.T", "name": "関西電力"},
    {"code": "3407.T", "name": "旭化成"},
    {"code": "4005.T", "name": "住友化学"},
    {"code": "4188.T", "name": "三菱ケミカルグループ"},
    {"code": "5201.T", "name": "AGC"},
    {"code": "5713.T", "name": "住友金属鉱山"},
    {"code": "8766.T", "name": "東京海上ホールディングス"},
    {"code": "8725.T", "name": "MS&ADインシュアランスグループ"},
    {"code": "8630.T", "name": "SOMPOホールディングス"},
    {"code": "8591.T", "name": "オリックス"},
    {"code": "8267.T", "name": "イオン"},
    {"code": "3382.T", "name": "セブン＆アイ・ホールディングス"},
    {"code": "9843.T", "name": "ニトリホールディングス"},
    {"code": "2802.T", "name": "味の素"},
    {"code": "2502.T", "name": "アサヒグループホールディングス"},
    {"code": "2503.T", "name": "キリンホールディングス"},
    {"code": "4452.T", "name": "花王"},
    {"code": "6301.T", "name": "小松製作所"},
    {"code": "6326.T", "name": "クボタ"},
    {"code": "6503.T", "name": "三菱電機"},
    {"code": "6981.T", "name": "村田製作所"},
    {"code": "8801.T", "name": "三井不動産"},
    {"code": "8802.T", "name": "三菱地所"},
    {"code": "4755.T", "name": "楽天グループ"},
    {"code": "4689.T", "name": "LINEヤフー"},
    {"code": "7201.T", "name": "日産自動車"},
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


def get_qualitative_info(ticker: str, today_jst, earnings_alert_days: int
