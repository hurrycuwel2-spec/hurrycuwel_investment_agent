import os
import csv
import json
import math
import smtplib
from email.mime.text import MIMEText
from email.utils import formatdate
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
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


def load_history(csv_path: str, dedup: bool, only_ordered: bool) -> list[dict]:
    if not os.path.exists(csv_path):
        return []
    rows = []
    seen = set()
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            date_str = (row.get("通知日") or "").strip()
            code = (row.get("銘柄コード") or "").strip()
            ordered = (row.get("実発注有無") or "").strip()
            if only_ordered and ordered == "":
                continue
            if dedup and date_str and code:
                key = (date_str, code)
                if key in seen:
                    continue
                seen.add(key)
            rows.append(row)
    return rows


def evaluate_rows(rows: list[dict], fx_rate: float) -> dict:
    realized_pnls = []
    unrealized_pnls = []
    sl_losses = []
    tp_wins = []
    filled_count = 0
    nan_skipped = 0
    details = []

    latest_prices = {}
    unique_codes = sorted({(r.get("銘柄コード") or "").strip() for r in rows if (r.get("銘柄コード") or "").strip()})
    for code in unique_codes:
        try:
            df = yf.download(code, period="10d", interval="1d", progress=False, auto_adjust=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                close_val = _safe_float(df["Close"].dropna().iloc[-1])
                if close_val is not None:
                    latest_prices[code] = close_val
        except Exception:
            pass

    for r in rows:
        code = (r.get("銘柄コード") or "").strip()
        name = (r.get("銘柄名") or code).strip()
        date_str = (r.get("通知日") or "").strip()
        is_jp = code.endswith(".T")
        fx = 1.0 if is_jp else fx_rate

        shares = _safe_float(r.get("推奨株数")) or 0.0
        entry = _safe_float(r.get("新規指値"))
        tp = _safe_float(r.get("利確指値"))
        sl = _safe_float(r.get("損切逆指値"))
        actual_pnl = _safe_float(r.get("実績損益"))

        status = "未約定(指値届かず)"
        pnl_jpy = 0.0
        is_realized = False

        if actual_pnl is not None:
            pnl_jpy = actual_pnl
            is_realized = True
            filled_count += 1
            realized_pnls.append(pnl_jpy)
            if pnl_jpy >= 0:
                tp_wins.append(pnl_jpy)
            else:
                sl_losses.append(pnl_jpy)
            status = "確定(実績入力)"
        else:
            last_px = latest_prices.get(code)
            if last_px is None or entry is None or shares <= 0:
                nan_skipped += 1
                status = "データ欠損(除外)"
            else:
                if tp is not None and last_px >= tp:
                    pnl_jpy = (tp - entry) * shares * fx
                    is_realized = True
                    filled_count += 1
                    realized_pnls.append(pnl_jpy)
                    tp_wins.append(pnl_jpy)
                    status = "利確(TP)"
                elif sl is not None and last_px <= sl:
                    pnl_jpy = (sl - entry) * shares * fx
                    is_realized = True
                    filled_count += 1
                    realized_pnls.append(pnl_jpy)
                    sl_losses.append(pnl_jpy)
                    status = "損切り(SL)"
                else:
                    pnl_jpy = (last_px - entry) * shares * fx
                    filled_count += 1
                    unrealized_pnls.append(pnl_jpy)
                    status = "保有中(未決済・参考)"

        details.append({
            "date": date_str,
            "code": code,
            "name": name,
            "entry": entry,
            "tp": tp,
            "sl": sl,
            "status": status,
            "pnl_jpy": round(pnl_jpy),
            "is_realized": is_realized,
        })

    realized_total = sum(realized_pnls)
    unrealized_total = sum(unrealized_pnls)
    sl_total = sum(sl_losses)
    closed_count = len(tp_wins) + len(sl_losses)
    win_rate = (len(tp_wins) / closed_count * 100.0) if closed_count > 0 else 0.0

    return {
        "total_rows": len(rows),
        "filled_count": filled_count,
        "closed_count": closed_count,
        "win_rate": round(win_rate, 1),
        "realized_total": round(realized_total),
        "unrealized_total": round(unrealized_total),
        "sl_total": round(sl_total),
        "nan_skipped": nan_skipped,
        "details": details,
    }


def generate_advice(summary: dict, current_cfg: dict) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "（GEMINI_API_KEY未設定のためAI改善提案をスキップ）"

    client = genai.Client(api_key=api_key)
    prompt = f"""
あなたは日米株トレードシステムの改善アナリストです。
以下の集計結果と現行パラメータを踏まえ、過大な利益見積もりやNaN混入に注意しながら、来週のチューニング案を簡潔に3点以内で提示してください。

【現行パラメータ】
{current_cfg}

【集計サマリー（確定損益と含み損益は分離済み）】
- 対象シグナル件数: {summary["total_rows"]}件
- 約定/照合件数: {summary["filled_count"]}件（うち決済確定: {summary["closed_count"]}件、確定勝率: {summary["win_rate"]}%）
- 確定損益合計: {summary["realized_total"]:,}円
- 損切り(SL)合計: {summary["sl_total"]:,}円
- 未決済含み損益合計（参考）: {summary["unrealized_total"]:,}円
- データ欠損除外件数: {summary["nan_skipped"]}件
"""
    res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return (res.text or "").strip()


def send_gmail(subject: str, body: str) -> None:
    sender = os.environ.get("GMAIL_SENDER")
    app_password = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("GMAIL_RECIPIENT") or sender
    if not sender or not app_password:
        raise RuntimeError("GMAIL_SENDER / GMAIL_APP_PASSWORD が未設定です。")
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = formatdate(localtime=True)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)


def main():
    cfg = load_config()
    dedup = os.environ.get("DEDUP_SAME_DAY_TICKER", str(cfg["review"].get("DEDUP_SAME_DAY_TICKER", True))).lower() in ("1", "true", "yes")
    only_ordered = os.environ.get("ONLY_ORDERED", str(cfg["review"].get("ONLY_ORDERED", False))).lower() in ("1", "true", "yes")

    jst = timezone(timedelta(hours=9))
    today_str = datetime.now(jst).strftime("%Y-%m-%d")
    fx_rate = get_usdjpy_rate()
    rows = load_history(HISTORY_CSV, dedup=dedup, only_ordered=only_ordered)
    summary = evaluate_rows(rows, fx_rate)
    advice = generate_advice(summary, cfg["risk"])

    lines = [
        "📊 日米株AIトレード 週次振り返り＆改善レポート（確定/含み分離・NaN除外版）",
        f"作成日: {today_str}｜参考為替: 1USD={fx_rate}円",
        "",
        f"・確定損益合計: {_format_jpy(summary['realized_total'], show_plus=True)}",
        f"・損切り(SL)合計: {_format_jpy(summary['sl_total'])}",
        f"・未決済含み損益（参考）: {_format_jpy(summary['unrealized_total'], show_plus=True)}",
        f"・確定勝率（TP/SL）: {summary['win_rate']}%（決済確定 {summary['closed_count']} / 照合 {summary['filled_count']} / 総件数 {summary['total_rows']}）",
        f"・データ欠損除外: {summary['nan_skipped']}件",
        "",
        "🤖 AIロジック改善提案",
        advice,
        "",
        "📋 直近シグナル（最新25件）",
    ]

    for d in summary["details"][-25:]:
        entry_s = "-" if d["entry"] is None else f"{d['entry']}"
        tp_s = "-" if d["tp"] is None else f"{d['tp']}"
        sl_s = "-" if d["sl"] is None else f"{d['sl']}"
        lines.append(
            f"- {d['date']} | {d['name']}({d['code']}) | 指値:{entry_s} TP:{tp_s} SL:{sl_s} | {d['status']} | {_format_jpy(d['pnl_jpy'], show_plus=True)}"
        )

    body = "\n".join(lines)
    print(body)
    send_gmail(subject=f"【週次AI株レビュー】{today_str}", body=body)


if __name__ == "__main__":
    main()
