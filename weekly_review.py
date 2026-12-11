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

            results.append({**normalized, "status": status, "pnl": pnl, "exit_date": exit_date})
        except Exception:
            results.append({**normalized, "status": "取得エラー", "pnl": 0.0, "exit_date": "-"})

    return pd.DataFrame(results)


def generate_review_chart(eval_df: pd.DataFrame) -> bytes:
    """日別損益・累計損益推移とトレード結果内訳のグラフ画像を生成する"""
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    daily = eval_df.groupby("通知日", as_index=False)["pnl"].sum().sort_values("通知日")
    daily["cum_pnl"] = daily["pnl"].cumsum()
    dates = [str(d)[5:] for d in daily["通知日"]]
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in daily["pnl"]]

    ax1.bar(dates, daily["pnl"], color=colors, alpha=0.75, width=0.5, label="Daily PnL (JPY)")
    ax1.plot(dates, daily["cum_pnl"], color="#1d4ed8", marker="o", linewidth=2.2, label="Cumulative PnL")
    ax1.axhline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax1.set_title("Daily & Cumulative PnL (JPY)", fontsize=11, fontweight="bold", pad=10)
    ax1.tick_params(axis="x", rotation=35, labelsize=8)
    ax1.tick_params(axis="y", labelsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8)

    def map_en_status(s: str) -> str:
        if "利確" in s:
            return "Take Profit (Win)"
        if "損切" in s:
            return "Stop Loss (Loss)"
        if "保有中" in s:
            return "Open Position"
        return "Unfilled / Waiting"

    status_series = eval_df["status"].apply(map_en_status).value_counts()
    palette = {
        "Take Profit (Win)": "#16a34a",
        "Stop Loss (Loss)": "#dc2626",
        "Open Position": "#2563eb",
        "Unfilled / Waiting": "#94a3b8",
    }
    bar_colors = [palette.get(k, "#64748b") for k in status_series.index]

    bars = ax2.barh(status_series.index, status_series.values, color=bar_colors, height=0.55)
    ax2.set_title("Trade Outcome Breakdown (Count)", fontsize=11, fontweight="bold", pad=10)
    ax2.tick_params(axis="both", labelsize=8.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.set_xlim(0, max(status_series.values) + 1.5)
    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def generate_ai_improvement_advice(eval_df: pd.DataFrame, metrics: dict) -> str:
    """実績データと損失傾向をもとにGeminiからロジック改善提案を生成する（503時はリトライ・フォールバック）"""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "<ul><li>GEMINI_API_KEY 未設定のためAI改善提案をスキップしました。</li></ul>"

    client = genai.Client(api_key=api_key)
    records_summary = eval_df[[
        "通知日", "銘柄コード", "銘柄名", "status", "pnl",
        "RSI14", "出来高5日比", "ATR14", "トレンド判定"
    ]].tail(30).to_dict(orient="records")

    prompt = f"""
あなたは日米スイングトレードシステムの「定量改善アナリスト」です。
以下の週次シミュレーション実績と現在の設定パラメータを分析し、ロジック改善のための具体的な提案をHTMLの箇条書き（<ul><li>...</li></ul>）のみで出力してください（Markdownの ```html は不要）。

【現在のパラメータ】
{CURRENT_CONFIG}

【集計サマリー】
{metrics}

【直近のトレード履歴（最大30件）】
{records_summary}

【分析してほしいポイント】
1. 損失・損切り（SL）が発生した銘柄の共通点（ATR倍率が狭すぎてノイズで刈られていないか、RSIが高すぎる高値掴みがないか、トレンド判定の甘さなど）
2. 未約定が多い場合、指値条件（終値指値 vs 翌営業日成行・逆指値ブレイク）の見直し案
3. 来週 `stock_agent.py` で調整すべき具体的な数値変更案（例：ATR_MULTIPLIER を 1.5 → 1.8 に変更、RSI上限 68 追加など）を2〜3個
"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            text = (response.text or "").strip()
            text = text.replace("```html", "").replace("```", "").strip()
            if text:
                return text
        except Exception as e:
            print(f"[WARN] Gemini改善提案の生成でリトライ({attempt + 1}/3): {e}")
            time.sleep(3 * (attempt + 1))

    return "<ul><li>現在Gemini APIが一時的に混み合っているため、AI改善提案は次回レポートに持ち越します（KPI・グラフ・検証一覧は正常集計済みです）。</li></ul>"


def build_html_email(eval_df: pd.DataFrame, metrics: dict, ai_advice_html: str) -> str:
    """見やすい表とグラフ付きのHTMLメール本文を組み立てる"""
    rows_html = ""
    for _, r in eval_df.iloc[::-1].head(25).iterrows():
        pnl = float(r["pnl"])
        pnl_color = "#16a34a" if pnl > 0 else ("#dc2626" if pnl < 0 else "#475569")
        pnl_str = f"{pnl:+,.0f}円" if pnl != 0 else "0円"

        entry_val = float(r["新規指値"])
        tp_val = float(r["利確指値"])
        sl_val = float(r["損切逆指値"])
        us_flag = is_us_ticker(r["銘柄コード"])
        unit = "$" if us_flag else "円"
        entry_fmt = f"{entry_val:,.2f}{unit}" if us_flag else f"{int(entry_val):,}{unit}"
        tp_fmt = f"{tp_val:,.2f}" if us_flag else f"{int(tp_val):,}"
        sl_fmt = f"{sl_val:,.2f}" if us_flag else f"{int(sl_val):,}"

        status = str(r["status"])
        if "利確" in status:
            badge_bg, badge_fg = "#dcfce7", "#166534"
        elif "損切" in status:
            badge_bg, badge_fg = "#fee2e2", "#991b1b"
        elif "保有中" in status:
            badge_bg, badge_fg = "#dbeafe", "#1e40af"
        else:
            badge_bg, badge_fg = "#f1f5f9", "#475569"

        rows_html += f"""
        <tr style="border-bottom:1px solid #e2e8f0;">
          <td style="padding:8px; font-size:12px;">{r['通知日']}</td>
          <td style="padding:8px; font-size:12px;"><strong>{r['銘柄名']}</strong><br><span style="color:#64748b;">{r['銘柄コード']}</span></td>
          <td style="padding:8px; font-size:12px; text-align:right;">{entry_fmt}<br><span style="color:#64748b; font-size:11px;">TP:{tp_fmt} / SL:{sl_fmt}</span></td>
          <td style="padding:8px; font-size:12px; text-align:center;">
            <span style="background:{badge_bg}; color:{badge_fg}; padding:3px 7px; border-radius:4px; font-weight:bold; font-size:11px;">{status}</span>
          </td>
          <td style="padding:8px; font-size:12px; text-align:right; font-weight:bold; color:{pnl_color};">{pnl_str}</td>
        </tr>
        """

    net_color = "#16a34a" if metrics["net_pnl"] >= 0 else "#dc2626"

    return f"""
    <html>
    <body style="font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color:#1e293b; background:#f8fafc; margin:0; padding:16px;">
      <div style="max-width:680px; margin:0 auto; background:#ffffff; border-radius:10px; border:1px solid #e2e8f0; padding:20px;">
        <h2 style="margin-top:0; color:#0f172a; border-bottom:2px solid #2563eb; padding-bottom:8px;">
          📊 日米株AIトレード 週次振り返り＆改善レポート
        </h2>
        <p style="font-size:13px; color:#475569;">
          蓄積されたシグナル履歴（全{metrics['total_signals']}件）と実際の市場価格を自動照合したシミュレーション結果です。
        </p>

        <table style="width:100%; border-collapse:separate; border-spacing:8px; margin:12px 0;">
          <tr>
            <td style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; width:25%; text-align:center;">
              <div style="font-size:11px; color:#64748b;">累計損益（確定+含み）</div>
              <div style="font-size:17px; font-weight:bold; color:{net_color}; margin-top:4px;">{metrics['net_pnl']:+,.0f}円</div>
            </td>
            <td style="background:#fef2f2; border:1px solid #fecaca; border-radius:8px; padding:12px; width:25%; text-align:center;">
              <div style="font-size:11px; color:#991b1b;">合計損失額（SL合計）</div>
              <div style="font-size:17px; font-weight:bold; color:#dc2626; margin-top:4px;">{metrics['total_loss']:,.0f}円</div>
            </td>
            <td style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; width:25%; text-align:center;">
              <div style="font-size:11px; color:#64748b;">確定勝率（TP/SL）</div>
              <div style="font-size:17px; font-weight:bold; color:#0f172a; margin-top:4px;">{metrics['win_rate']:.1f}%</div>
            </td>
            <td style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; width:25%; text-align:center;">
              <div style="font-size:11px; color:#64748b;">約定件数 / 総候補</div>
              <div style="font-size:17px; font-weight:bold; color:#0f172a; margin-top:4px;">{metrics['entered_count']} / {metrics['total_signals']}件</div>
            </td>
          </tr>
        </table>

        <div style="text-align:center; margin:18px 0;">
          <img src="cid:review_chart" alt="損益推移と結果内訳グラフ" style="max-width:100%; border:1px solid #e2e8f0; border-radius:8px;" />
        </div>

        <div style="background:#eff6ff; border-left:4px solid #2563eb; padding:14px 16px; border-radius:6px; margin:18px 0;">
          <h3 style="margin-top:0; font-size:15px; color:#1e3a8a;">🤖 AIロジック改善提案（来週のチューニング案）</h3>
          <div style="font-size:13px; line-height:1.6; color:#1e293b;">
            {ai_advice_html}
          </div>
        </div>

        <h3 style="font-size:15px; color:#0f172a; margin-top:22px;">📋 直近シグナルの検証一覧（最新25件）</h3>
        <table style="width:100%; border-collapse:collapse; margin-top:8px;">
          <thead>
            <tr style="background:#f1f5f9; border-bottom:2px solid #cbd5e1;">
              <th style="padding:8px; font-size:12px; text-align:left;">通知日</th>
              <th style="padding:8px; font-size:12px; text-align:left;">銘柄</th>
              <th style="padding:8px; font-size:12px; text-align:right;">指値 / TP・SL</th>
              <th style="padding:8px; font-size:12px; text-align:center;">判定結果</th>
              <th style="padding:8px; font-size:12px; text-align:right;">損益額</th>
            </tr>
          </thead>
          <tbody>
            {rows_html}
          </tbody>
        </table>

        <p style="font-size:11px; color:#94a3b8; margin-top:20px;">
          ※本レポートは <code>trade_history.csv</code> のシグナル価格と日足四本値（始値・高値・安値・終値）に基づく自動検証結果です。手動の実損益を反映したい場合は CSV の <code>実績損益</code> 列に金額を入力してください。
        </p>
      </div>
    </body>
    </html>
    """


def send_html_gmail(subject: str, html_body: str, chart_png: bytes) -> None:
    sender = os.environ.get("GMAIL_SENDER")
    app_password = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("GMAIL_RECIPIENT") or sender
    if not sender or not app_password:
        raise RuntimeError("環境変数 GMAIL_SENDER または GMAIL_APP_PASSWORD が設定されていません。")

    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = formatdate(localtime=True)

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText("HTML対応メールクライアントでご覧ください。", "plain", "utf-8"))
    alt.attach(MIMEText(html_body, "html", "utf-8"))
    msg.attach(alt)

    img = MIMEImage(chart_png, _subtype="png")
    img.add_header("Content-ID", "<review_chart>")
    img.add_header("Content-Disposition", "inline", filename="review_chart.png")
    msg.attach(img)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)


def main():
    if not os.path.exists(HISTORY_CSV):
        print("trade_history.csv がまだ存在しないため、週次レビューをスキップします。")
        return

    df = pd.read_csv(HISTORY_CSV)
    if df.empty:
        print("履歴データが0件のためスキップします。")
        return

    eval_df = evaluate_trades(df)

    wins = eval_df[eval_df["status"].str.contains("利確")]
    losses = eval_df[eval_df["status"].str.contains("損切")]
    closed_count = len(wins) + len(losses)
    entered_df = eval_df[~eval_df["status"].str.contains("未約定|待機中|エラー|データ不備")]

    metrics = {
        "total_signals": len(eval_df),
        "entered_count": len(entered_df),
        "win_count": len(wins),
        "loss_count": len(losses),
        "win_rate": (len(wins) / closed_count * 100) if closed_count > 0 else 0.0,
        "total_profit": float(wins["pnl"].sum()) if not wins.empty else 0.0,
        "total_loss": float(losses["pnl"].sum()) if not losses.empty else 0.0,
        "net_pnl": float(eval_df["pnl"].sum()),
    }

    chart_png = generate_review_chart(eval_df)
    ai_advice_html = generate_ai_improvement_advice(eval_df, metrics)
    html_body = build_html_email(eval_df, metrics, ai_advice_html)

    jst = timezone(timedelta(hours=9))
    today_str = datetime.now(jst).strftime("%Y-%m-%d")
    send_html_gmail(
        subject=f"【AI株週次レビュー】{today_str} 損失・勝率レポート＆ロジック改善案",
        html_body=html_body,
        chart_png=chart_png,
    )
    print("=== 週次レビューHTMLメール送信完了 ===")


if __name__ == "__main__":
    main()
