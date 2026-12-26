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
        norm["推奨株数"] = _pick(norm, "shares", "推奨株数", "株数")
        norm["新規指値"] = _pick(norm, "entry_price", "新規指値", "指値")
        norm["利確指値"] = _pick(norm, "take_profit_price", "利確指値", "TP")
        norm["損切逆指値"] = _pick(norm, "stop_price", "損切逆指値", "SL")
        norm["実績損益"] = _pick(norm, "manual_pnl", "実績損益", "損益")
        rows.append(norm)

    print(f"[INFO] 読み込み件数: {len(rows)}件 (path={csv_path})")
    return rows


def evaluate_rows(rows: list[dict], fx_rate: float) -> dict:
    realized_pnls = []
    unrealized_pnls = []
    sl_losses = []
    tp_wins = []
    filled_count = 0
    nan_skipped = 0
    unfilled_count = 0
    open_count = 0
    details = []
    daily_realized_pnl = defaultdict(float)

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
                unfilled_count += 1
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
                    open_count += 1
                    unrealized_pnls.append(pnl_jpy)
                    status = "保有中(未決済・参考)"

        if date_str and is_realized:
            daily_realized_pnl[date_str] += pnl_jpy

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
        "tp_count": len(tp_wins),
        "sl_count": len(sl_losses),
        "open_count": open_count,
        "unfilled_count": unfilled_count,
        "win_rate": round(win_rate, 1),
        "realized_total": round(realized_total),
        "unrealized_total": round(unrealized_total),
        "total_pnl": round(realized_total + unrealized_total),
        "sl_total": round(sl_total),
        "nan_skipped": nan_skipped,
        "daily_realized_pnl": dict(sorted(daily_realized_pnl.items())),
        "details": details,
    }


def build_chart_png(summary: dict) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor("white")

    daily = summary["daily_realized_pnl"]
    if daily:
        dates = [d[5:] if len(d) >= 10 else d for d in daily.keys()]
        vals = list(daily.values())
        cum_vals = []
        running = 0.0
        for v in vals:
            running += v
            cum_vals.append(running)

        bar_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in vals]
        ax1.bar(dates, vals, color=bar_colors, alpha=0.85, label="Realized Daily PnL", width=0.55)
        ax1.plot(dates, cum_vals, color="#2563eb", marker="o", linewidth=2, markersize=4, label="Cumulative Realized")
        ax1.axhline(0, color="#94a3b8", linewidth=0.8, linestyle="--")
        ax1.tick_params(axis="x", rotation=45, labelsize=7)
        ax1.tick_params(axis="y", labelsize=8)
        ax1.legend(loc="upper left", fontsize=7)
        ax1.grid(axis="y", linestyle=":", alpha=0.5)
    else:
        ax1.text(0.5, 0.5, "No Realized Trades Yet", ha="center", va="center", color="#64748b")
    ax1.set_title("Realized PnL (JPY)", fontsize=10, fontweight="bold", pad=10)

    labels = ["Unfilled / Waiting", "Open Position", "Take Profit (Win)", "Stop Loss (Loss)"]
    counts = [
        summary["unfilled_count"],
        summary["open_count"],
        summary["tp_count"],
        summary["sl_count"],
    ]
    colors = ["#94a3b8", "#2563eb", "#16a34a", "#dc2626"]
    bars = ax2.barh(labels, counts, color=colors, height=0.55)
    for bar, c in zip(bars, counts):
        ax2.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            str(c),
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#334155",
        )
    ax2.set_xlim(0, max(counts + [1]) * 1.18)
    ax2.tick_params(axis="x", labelsize=8)
    ax2.tick_params(axis="y", labelsize=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.set_title("Trade Outcome Breakdown (Count)", fontsize=10, fontweight="bold", pad=10)

    plt.tight_layout(pad=2.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def generate_advice(summary: dict, current_cfg: dict) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "（GEMINI_API_KEY未設定のためAI改善提案をスキップ）"

    client = genai.Client(api_key=api_key)
    prompt = f"""
あなたは日米株トレードシステムの改善アナリストです。
以下の集計結果と現行パラメータを踏まえ、未決済ポジションによる見かけ上の勝率・損益バイアスを厳密に排除したうえで、来週のチューニング案を簡潔に3点以内で提示してください。
特に決済件数（TP/SL）が少ない場合やSLが0件の場合は、「統計的信頼性が低い」と明記したうえで改善案を出してください。

【現行パラメータ】
{current_cfg}

【集計サマリー（確定損益を主指標・含み損益は参考）】
- 対象シグナル件数: {summary["total_rows"]}件
- 決済確定件数（TP/SL/実績）: {summary["closed_count"]}件（利確: {summary["tp_count"]}件 / 損切り: {summary["sl_count"]}件）
- 未決済保有中（参考・未確定）: {summary["open_count"]}件
- 確定損益合計: {summary["realized_total"]:,}円
- 損切り(SL)合計: {summary["sl_total"]:,}円
- 確定勝率（TP/SL）: {summary["win_rate"]}%
- 未決済含み損益合計（参考・評価対象外）: {summary["unrealized_total"]:,}円
- データ欠損除外件数: {summary["nan_skipped"]}件
"""
    res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return (res.text or "").strip()


def build_html_report(today_str: str, fx_rate: float, summary: dict, advice: str) -> str:
    advice_html = (
        advice.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )
    realized_color = "#4ade80" if summary["realized_total"] >= 0 else "#f87171"

    rows_html = ""
    for d in summary["details"][-25:]:
        entry_s = "-" if d["entry"] is None else f"{d['entry']}"
        tp_s = "-" if d["tp"] is None else f"{d['tp']}"
        sl_s = "-" if d["sl"] is None else f"{d['sl']}"
        pnl_color = "#4ade80" if d["pnl_jpy"] >= 0 else "#f87171"
        pnl_label = _format_jpy(d["pnl_jpy"], show_plus=True) if d["is_realized"] else f"({_format_jpy(d['pnl_jpy'], show_plus=True)})"
        rows_html += f"""
        <tr style="border-bottom:1px solid #334155;">
          <td style="padding:8px 6px;font-size:12px;color:#cbd5e1;">{d['date']}</td>
          <td style="padding:8px 6px;font-size:12px;color:#f8fafc;">{d['name']} ({d['code']})</td>
          <td style="padding:8px 6px;font-size:12px;color:#94a3b8;">{entry_s} / {tp_s} / {sl_s}</td>
          <td style="padding:8px 6px;font-size:12px;color:#cbd5e1;">{d['status']}</td>
          <td style="padding:8px 6px;font-size:12px;color:{pnl_color};text-align:right;font-weight:bold;">{pnl_label}</td>
        </tr>"""

    return f"""
    <html>
    <body style="margin:0;padding:16px;background-color:#0f172a;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
      <div style="max-width:680px;margin:0 auto;background:#1e293b;border-radius:12px;padding:24px;border:1px solid #334155;">
        <h1 style="margin:0 0 8px 0;font-size:22px;color:#f8fafc;">📊 日米株AIトレード 週次振り返り＆改善レポート</h1>
        <p style="margin:0 0 18px 0;font-size:13px;color:#94a3b8;">
          ロジック評価は<strong>確定損益（TP/SL・実績）</strong>を基準としています。<br>
          作成日: {today_str}｜参考為替: 1USD={fx_rate}円｜未決済含み損益（参考・評価外）: {_format_jpy(summary['unrealized_total'], show_plus=True)}（保有中 {summary['open_count']}件）
        </p>

        <table style="width:100%;border-collapse:separate;border-spacing:8px 0;margin-bottom:20px;">
          <tr>
            <td style="width:28%;background:#0f172a;border:1px solid #334155;border-radius:10px;padding:14px 8px;text-align:center;">
              <div style="font-size:11px;color:#94a3b8;margin-bottom:6px;">確定損益合計</div>
              <div style="font-size:18px;font-weight:bold;color:{realized_color};">{_format_jpy(summary['realized_total'], show_plus=True)}</div>
            </td>
            <td style="width:28%;background:#2b1517;border:1px solid #7f1d1d;border-radius:10px;padding:14px 8px;text-align:center;">
              <div style="font-size:11px;color:#fca5a5;margin-bottom:6px;">合計損失額（SL合計）</div>
              <div style="font-size:18px;font-weight:bold;color:#f87171;">{_format_jpy(summary['sl_total'])}</div>
            </td>
            <td style="width:24%;background:#0f172a;border:1px solid #334155;border-radius:10px;padding:14px 8px;text-align:center;">
              <div style="font-size:11px;color:#94a3b8;margin-bottom:6px;">確定勝率（TP/SL）</div>
              <div style="font-size:18px;font-weight:bold;color:#f8fafc;">{summary['win_rate']}%</div>
            </td>
            <td style="width:20%;background:#0f172a;border:1px solid #334155;border-radius:10px;padding:14px 8px;text-align:center;">
              <div style="font-size:11px;color:#94a3b8;margin-bottom:6px;">決済確定/総候補</div>
              <div style="font-size:18px;font-weight:bold;color:#f8fafc;">{summary['closed_count']} / {summary['total_rows']}件</div>
            </td>
          </tr>
        </table>

        <div style="background:#ffffff;border-radius:10px;padding:8px;margin-bottom:20px;text-align:center;">
          <img src="cid:weekly_chart" alt="Weekly Realized PnL & Breakdown Chart" style="width:100%;height:auto;border-radius:6px;display:block;">
        </div>

        <div style="background:#0f172a;border:1px solid #334155;border-radius:10px;padding:16px;margin-bottom:20px;">
          <h2 style="margin:0 0 10px 0;font-size:16px;color:#60a5fa;">🤖 AIロジック改善提案（来週のチューニング案）</h2>
          <div style="font-size:13px;line-height:1.65;color:#e2e8f0;">{advice_html}</div>
        </div>

        <h2 style="margin:0 0 10px 0;font-size:15px;color:#f8fafc;">📋 直近シグナル（最新25件・未決済損益はカッコ表記）</h2>
        <div style="overflow-x:auto;">
          <table style="width:100%;border-collapse:collapse;background:#0f172a;border-radius:8px;overflow:hidden;">
            <thead>
              <tr style="background:#334155;color:#e2e8f0;font-size:11px;">
                <th style="padding:8px 6px;text-align:left;">日付</th>
                <th style="padding:8px 6px;text-align:left;">銘柄</th>
                <th style="padding:8px 6px;text-align:left;">指値/TP/SL</th>
                <th style="padding:8px 6px;text-align:left;">状態</th>
                <th style="padding:8px 6px;text-align:right;">損益</th>
              </tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
      </div>
    </body>
    </html>
    """


def send_gmail_html(subject: str, text_body: str, html_body: str, chart_png: bytes) -> None:
    sender = os.environ.get("GMAIL_SENDER")
    app_password = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("GMAIL_RECIPIENT") or sender
    if not sender or not app_password:
        raise RuntimeError("GMAIL_SENDER / GMAIL_APP_PASSWORD が未設定です。")

    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = formatdate(localtime=True)

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(text_body, "plain", "utf-8"))
    alt.attach(MIMEText(html_body, "html", "utf-8"))
    msg.attach(alt)

    img = MIMEImage(chart_png, _subtype="png")
    img.add_header("Content-ID", "<weekly_chart>")
    img.add_header("Content-Disposition", "inline", filename="weekly_chart.png")
    msg.attach(img)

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
    chart_png = build_chart_png(summary)

    lines = [
        "📊 日米株AIトレード 週次振り返り＆改善レポート（確定損益基準）",
        f"作成日: {today_str}｜参考為替: 1USD={fx_rate}円",
        f"・確定損益合計: {_format_jpy(summary['realized_total'], show_plus=True)}",
        f"・損切り(SL)合計: {_format_jpy(summary['sl_total'])}",
        f"・確定勝率（TP/SL）: {summary['win_rate']}%（決済確定 {summary['closed_count']} / 総件数 {summary['total_rows']}）",
        f"・未決済含み損益（参考・評価外）: {_format_jpy(summary['unrealized_total'], show_plus=True)}（保有中 {summary['open_count']}件）",
        f"・データ欠損除外: {summary['nan_skipped']}件",
        "",
        "🤖 AIロジック改善提案",
        advice,
    ]
    text_body = "\n".join(lines)
    html_body = build_html_report(today_str, fx_rate, summary, advice)

    print(text_body)
    send_gmail_html(
        subject=f"【AI株週次レビュー】{today_str} 確定損益・勝率レポート＆ロジック改善案",
        text_body=text_body,
        html_body=html_body,
        chart_png=chart_png,
    )


if __name__ == "__main__":
    main()