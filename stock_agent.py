import os
import csv
import smtplib
from email.mime.text import MIMEText
from email.utils import formatdate
from datetime import datetime, timezone, timedelta
import math
import pandas as pd
import yfinance as yf
from google import genai

# ==========================================
# 1. 資金・リスク管理ルール（必要に応じて変更）
# ==========================================
MAX_RISK_PER_TRADE = 10000      # 1トレードあたりの最大許容損失額（円）
MAX_POSITION_AMOUNT = 300000    # 1銘柄あたりの最大投資上限額（円）
RR_RATIO = 2.0                  # 目標リスクリワード比（損切り幅 : 利確幅 = 1 : 2.0）
ATR_MULTIPLIER = 1.5            # 損切り幅の目安（ATR14 × 倍率）
MAX_CANDIDATES = 3              # 通知する最大銘柄数
HISTORY_CSV = "trade_history.csv"

WATCHLIST = [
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
]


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


def build_candidate_data() -> tuple[list[dict], list[str]]:
    candidates = []
    skipped_logs = []

    for item in WATCHLIST:
        ticker = item["code"]
        name = item["name"]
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

            latest_close = round(float(close_series.iloc[-1]), 1)
            prev_close = round(float(close_series.iloc[-2]), 1)
            close_5d_ago = round(float(close_series.iloc[-6]), 1)

            ma5 = round(float(close_series.rolling(5).mean().iloc[-1]), 1)
            ma25 = round(float(close_series.rolling(25).mean().iloc[-1]), 1)
            ma75 = round(float(close_series.rolling(75).mean().iloc[-1]), 1)

            vol_latest = int(vol_series.iloc[-1])
            vol_avg5 = float(vol_series.rolling(5).mean().iloc[-1])
            vol_ratio_5d = round(vol_latest / vol_avg5, 2) if vol_avg5 > 0 else 0.0

            atr14 = calc_atr14(df)
            rsi14 = calc_rsi14(close_series)
            if atr14 is None or latest_close <= 0:
                continue

            entry_price = math.floor(latest_close)
            risk_per_share = max(1, math.ceil(atr14 * ATR_MULTIPLIER))
            stop_price = max(1, entry_price - risk_per_share)
            actual_risk_per_share = entry_price - stop_price
            if actual_risk_per_share <= 0:
                continue

            raw_shares = MAX_RISK_PER_TRADE / actual_risk_per_share
            shares = math.floor(raw_shares / 100) * 100
            if shares * entry_price > MAX_POSITION_AMOUNT:
                shares = math.floor((MAX_POSITION_AMOUNT / entry_price) / 100) * 100

            if shares < 100:
                min_100_risk = actual_risk_per_share * 100
                skipped_logs.append(f"{name}: 100株損失({min_100_risk:,}円)が上限超過")
                continue

            reward_per_share = round(actual_risk_per_share * RR_RATIO)
            take_profit_price = entry_price + reward_per_share
            est_loss = shares * actual_risk_per_share
            est_profit = shares * reward_per_share

            change_1d_pct = round(((latest_close - prev_close) / prev_close) * 100, 2)
            change_5d_pct = round(((latest_close - close_5d_ago) / close_5d_ago) * 100, 2)
            dev_ma25_pct = round(((latest_close - ma25) / ma25) * 100, 2)

            if latest_close > ma5 > ma25 > ma75:
                trend_status = "強い上昇トレンド（パーフェクトオーダー）"
            elif latest_close > ma25 and ma25 > ma75:
                trend_status = "上昇基調（25日線・75日線上）"
            elif latest_close > ma25:
                trend_status = "短期反発（25日線上抜け）"
            else:
                trend_status = "調整・25日線下推移"

            score = 0
            if latest_close > ma25:
                score += 2
            if ma25 > ma75:
                score += 1
            if 45 <= (rsi14 or 50) <= 68:
                score += 2
            if vol_ratio_5d >= 1.1:
                score += 1

            candidates.append({
                "code": ticker,
                "name": name,
                "score": score,
                "close": latest_close,
                "change_1d_pct": change_1d_pct,
                "change_5d_pct": change_5d_pct,
                "ma5": ma5,
                "ma25": ma25,
                "ma75": ma75,
                "dev_ma25_pct": dev_ma25_pct,
                "trend_status": trend_status,
                "rsi14": rsi14,
                "vol_latest": vol_latest,
                "vol_ratio_5d": vol_ratio_5d,
                "atr14": round(atr14, 1),
                "atr_pct": round((atr14 / latest_close) * 100, 2),
                "entry_price": entry_price,
                "stop_price": stop_price,
                "take_profit_price": take_profit_price,
                "shares": shares,
                "position_amount": shares * entry_price,
                "est_loss": est_loss,
                "est_profit": est_profit,
            })
        except Exception as e:
            skipped_logs.append(f"{name}: 取得エラー({e})")

    candidates.sort(key=lambda x: (x["score"], x["vol_ratio_5d"]), reverse=True)
    return candidates, skipped_logs


def save_candidates_to_csv(selected: list[dict], date_str: str) -> None:
    """日次の抽出候補をCSVに追記保存する（週次レビューの自動照合用）"""
    file_exists = os.path.exists(HISTORY_CSV)
    fieldnames = [
        "signal_date", "code", "name", "shares", "entry_price",
        "take_profit_price", "stop_price", "est_profit", "est_loss",
        "rsi14", "vol_ratio_5d", "atr14", "trend_status",
        "actual_traded", "manual_pnl"
    ]

    existing_keys = set()
    if file_exists:
        with open(HISTORY_CSV, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_keys.add((row.get("signal_date"), row.get("code")))

    with open(HISTORY_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for c in selected:
            if (date_str, c["code"]) in existing_keys:
                continue
            writer.writerow({
                "signal_date": date_str,
                "code": c["code"],
                "name": c["name"],
                "shares": c["shares"],
                "entry_price": c["entry_price"],
                "take_profit_price": c["take_profit_price"],
                "stop_price": c["stop_price"],
                "est_profit": c["est_profit"],
                "est_loss": c["est_loss"],
                "rsi14": c["rsi14"],
                "vol_ratio_5d": c["vol_ratio_5d"],
                "atr14": c["atr14"],
                "trend_status": c["trend_status"],
                "actual_traded": "",
                "manual_pnl": "",
            })


def analyze_with_gemini(top_candidates: list[dict], total_in_budget: int, skipped_logs: list[str], today_str: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません。")

    client = genai.Client(api_key=api_key)

    prompt = f"""
あなたは日本株スイングトレード向けの「定量分析・注文設計アシスタント」です。
以下のPython計算済み上位候補データ（最大{MAX_CANDIDATES}銘柄）について、スマホからIFDOCO注文を入力しやすい定型メール本文を作成してください。

【厳守ルール】
1. 数値（株価・株数・利確・損切り・想定損益・各指標値）は提供データの値をそのまま使い、勝手に再計算・改変しないこと。
2. 候補が0件の場合は「本日は資金管理・テクニカル条件に合致する候補なし（見送り）」と出力すること。
3. 各銘柄について、どの指標を根拠に選んだのか、また懸念点（高値掴みリスクや25日線割れ等）がある場合はそれも明記すること。
4. 投資助言ではなく、事前定義ルール（許容損失{MAX_RISK_PER_TRADE:,}円・投資上限{MAX_POSITION_AMOUNT:,}円・RR比1:{RR_RATIO}）に基づく機械的スクリーニング結果であることを末尾に明記すること。

【抽出済み上位候補データ】
{top_candidates}

【資金管理枠外などで除外された銘柄ログ】
{skipped_logs}

【出力フォーマット】
対象日：{today_str}（監視{len(WATCHLIST)}銘柄 → 枠内対象{total_in_budget}銘柄 → 抽出{len(top_candidates)}銘柄）

■ 候補X：[name]（[code]）
【IFDOCO注文値】
・推奨株数：[shares]株（必要資金：[position_amount]円）
① 新規買い（指値）：[entry_price]円
② 利確売り（指値）：[take_profit_price]円（想定利益：+[est_profit]円）
③ 損切り売り（逆指値）：[stop_price]円以下で成行（想定損失：-[est_loss]円）

【判断材料（テクニカル・ボラティリティ指標）】
・トレンド判定：[trend_status]
・移動平均線：5日線 [ma5]円 / 25日線 [ma25]円（乖離率 [dev_ma25_pct]%） / 75日線 [ma75]円
・騰落率・RSI：前日比 [change_1d_pct]% / 5日比 [change_5d_pct]% / RSI(14日) [rsi14]
・出来高・値動き幅：出来高5日平均比 [vol_ratio_5d]倍 / ATR(14日) [atr14]円（株価の[atr_pct]%）
・選定理由と注意点：[指標に基づいた具体的な解説を2〜3行で]
---

【本日のスクリーニング総括】
・全体の相場傾向と注意点（発注前に直近5営業日以内の決算発表予定がないか必ず確認してください）
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text.strip()


def send_gmail(subject: str, body: str) -> None:
    sender = os.environ.get("GMAIL_SENDER")
    app_password = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("GMAIL_RECIPIENT") or sender
    if not sender or not app_password:
        raise RuntimeError("環境変数 GMAIL_SENDER または GMAIL_APP_PASSWORD が設定されていません。")

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = formatdate(localtime=True)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)


def main():
    jst = timezone(timedelta(hours=9))
    today_str = datetime.now(jst).strftime("%Y-%m-%d")

    candidates, skipped_logs = build_candidate_data()
    top_candidates = candidates[:MAX_CANDIDATES]

    save_candidates_to_csv(top_candidates, today_str)
    report = analyze_with_gemini(top_candidates, len(candidates), skipped_logs, today_str)

    print("=== 生成された通知内容 ===")
    print(report)
    send_gmail(subject=f"【AI株通知】{today_str} IFDOCO注文候補", body=report)
    print("=== メール送信完了 ===")


if __name__ == "__main__":
    main()
