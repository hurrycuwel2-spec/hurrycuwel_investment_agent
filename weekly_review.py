import os
import io
import time
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.utils import formatdate
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from google import genai

HISTORY_CSV = "trade_history.csv"

CURRENT_CONFIG = {
    "MAX_RISK_PER_TRADE_JPY": 10000,
    "MAX_POSITION_AMOUNT_JPY": 300000,
    "RR_RATIO": 2.0,
    "ATR_MULTIPLIER": 1.5,
    "MAX_CANDIDATES": 3,
}


def pick_col(row: pd.Series, candidates: list[str], default=""):
    """複数の列名候補から存在する値を安全に取得する"""
    for col in candidates:
        if col in row.index:
            val = row[col]
            if pd.notna(val) and str(val).strip() != "":
                return val
    return default


def is_us_ticker(ticker: str) -> bool:
    """日本株（.T）以外のティッカーを米国株として扱う"""
    t = str(ticker).strip().upper()
    return t != "" and not t.endswith(".T")


def evaluate_trades(df: pd.DataFrame) -> pd.DataFrame:
    """trade_history.csv の各シグナルについて、翌営業日以降の株価からIFDOCO結果を自動判定する"""
    results = []
    jst = timezone(timedelta(hours=9))
    today = datetime.now(jst).date()

    for _, row in df.iterrows():
        sig_date_str = str(pick_col(row, ["通知日", "signal_date"], "")).strip()
        ticker = str(pick_col(row, ["銘柄コード", "コード", "code"], "")).strip()
        name = str(pick_col(row, ["銘柄名", "名前", "name"], ticker)).strip()
        shares = int(float(pick_col(row, ["推奨株数", "共有", "shares"], 100)))
        entry_price = float(pick_col(row, ["新規指値", "エントリー価格", "entry_price"], 0))
        tp_price = float(pick_col(row, ["利確指値", "take_profit_price"], 0))
        sl_price = float(pick_col(row, ["損切逆指値", "stop_price"], 0))
        est_profit = float(pick_col(row, ["想定利益", "est_profit"], 0))
        est_loss = float(pick_col(row, ["想定損失", "est_loss"], 0))
        rsi14 = pick_col(row, ["RSI14", "rsi14"], "")
        vol_ratio_5d = pick_col(row, ["出来高5日比", "vol_ratio_5d"], "")
        atr14 = pick_col(row, ["ATR14", "atr14"], "")
        trend_status = pick_col(row, ["トレンド判定", "トレンドステータス", "trend_status"], "")

        normalized = {
            "通知日": sig_date_str,
            "銘柄コード": ticker,
            "銘柄名": name,
            "推奨株数": shares,
            "新規指値": entry_price,
            "利確指値": tp_price,
            "損切逆指値": sl_price,
            "想定利益": est_profit,
            "想定損失": est_loss,
            "RSI14": rsi14,
            "出来高5日比": vol_ratio_5d,
            "ATR14": atr14,
            "トレンド判定": trend_status,
        }

        manual_pnl = str(pick_col(row, ["実績損益", "manual_pnl"], "")).strip()
        if manual_pnl != "" and manual_pnl.lower() != "nan":
            pnl_val = float(manual_pnl)
            status = "利確(実績)" if pnl_val > 0 else ("損切(実績)" if pnl_val < 0 else "同値撤退")
            results.append({**normalized, "status": status, "pnl": pnl_val, "exit_date": "-"})
            continue

        if not sig_date_str or not ticker or entry_price <= 0:
            results.append({**normalized, "status": "データ不備", "pnl": 0.0, "exit_date": "-"})
            continue

        try:
            sig_date = datetime.strptime(sig_date_str, "%Y-%m-%d").date()
            start_dt = (sig_date + timedelta(days=1)).strftime("%Y-%m-%d")
            end_dt = (today + timedelta(days=1)).strftime("%Y-%m-%d")

            hist = yf.download(ticker, start=start_dt, end=end_dt, interval="1d", progress=False, auto_adjust=False)
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

            if hist is None or hist.empty:
                results.append({**normalized, "status": "待機中(翌営業日未到来)", "pnl": 0.0, "exit_date": "-"})
                continue

            entered = False
            status = "未約定(指値届かず)"
            pnl = 0.0
            exit_date = "-"

            for idx, bar in hist.iterrows():
                bar_date = idx.strftime("%Y-%m-%d")
                open_p = float(bar["Open"])
                high_p = float(bar["High"])
                low_p = float(bar["Low"])
                close_p = float(bar["Close"])

                if not entered:
                    if low_p <= entry_price:
                        entered = True
                        actual_entry = min(open_p, entry_price)
                        if sl_price > 0 and low_p <= sl_price:
                            status = "損切り(SL)"
                            pnl = -abs(est_loss)
                            exit_date = bar_date
                            break
                        elif tp_price > 0 and high_p >= tp_price:
                            status = "利確(TP)"
                            pnl = abs(est_profit)
                            exit_date = bar_date
                            break
                        else:
                            status = "保有中(未決済)"
                            pnl = round((close_p - actual_entry) * shares, 0)
                    continue

                if sl_price > 0 and low_p <= sl_price:
                    status = "損切り(SL)"
                    pnl = -abs(est_loss)
                    exit_date = bar_date
                    break
                elif tp_price > 0 and high_p >= tp_price:
                    status = "利確(TP)"
                    pnl = abs(est_profit)
                    exit_date = bar_date
                    break
                else:
                    status = "保有中(未決済)"
                    pnl = round((close_p - entry_price) * shares, 0)

            results
