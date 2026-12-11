import os
import smtplib
from email.mime.text import MIMEText
from email.utils import formatdate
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

# 監視銘柄リスト（例：東証プライムの主要銘柄。必要に応じて追加・変更）
WATCHLIST = [
    {"code": "7203.T", "name": "トヨタ自動車"},
    {"code": "6758.T", "name": "ソニーグループ"},
    {"code": "8306.T", "name": "三菱UFJフィナンシャル・グループ"},
    {"code": "9984.T", "name": "ソフトバンクグループ"},
    {"code": "6857.T", "name": "アドバンテスト"},
    {"code": "8035.T", "name": "東京エレクトロン"},
    {"code": "4063.T", "name": "信越化学工業"},
    {"code": "9432.T", "name": "日本電信電話"},
]


def calc_atr14(df: pd.DataFrame) -> float | None:
    """直近14日間のATR（Average True Range）を計算する"""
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


def build_candidate_data() -> list[dict]:
    """株価・ATRを取得し、100株単位のIFDOCO計算用データを生成する"""
    candidates = []

    for item in WATCHLIST:
        ticker = item["code"]
        name = item["name"]
        try:
            df = yf.download(ticker, period="3mo", interval="1d", progress=False, auto_adjust=False)
            if df is None or df.empty or len(df) < 26:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            close_series = df["Close"].dropna()
            vol_series = df["Volume"].dropna()
            if len(close_series) < 26 or len(vol_series) < 5:
                continue

            latest_close = round(float(close_series.iloc[-1]), 1)
            ma25 = round(float(close_series.rolling(25).mean().iloc[-1]), 1)
            vol_latest = int(vol_series.iloc[-1])
            vol_avg5 = float(vol_series.rolling(5).mean().iloc[-1])
            atr14 = calc_atr14(df)

            if atr14 is None or latest_close <= 0:
                continue

            # エントリー基準と損切り・利確の試算（Python側で厳密計算）
            entry_price = math.floor(latest_close)
            risk_per_share = max(1, math.ceil(atr14 * ATR_MULTIPLIER))
            stop_price = max(1, entry_price - risk_per_share)
            actual_risk_per_share = entry_price - stop_price
            if actual_risk_per_share <= 0:
                continue

            # 100株単位での推奨株数算出
            raw_shares = MAX_RISK_PER_TRADE / actual_risk_per_share
            shares = math.floor(raw_shares / 100) * 100

            # 最大投資上限額を超えないよう調整
            if shares * entry_price > MAX_POSITION_AMOUNT:
                shares = math.floor((MAX_POSITION_AMOUNT / entry_price) / 100) * 100

            if shares < 100:
                continue

            reward_per_share = round(actual_risk_per_share * RR_RATIO)
            take_profit_price = entry_price + reward_per_share
            est_loss = shares * actual_risk_per_share
            est_profit = shares * reward_per_share

            candidates.append({
                "code": ticker,
                "name": name,
                "close": latest_close,
                "ma25": ma25,
                "above_ma25": latest_close >= ma25,
                "vol_latest": vol_latest,
                "vol_ratio_5d": round(vol_latest / vol_avg5, 2) if vol_avg5 > 0 else 0.0,
                "atr14": round(atr14, 1),
                "entry_price": entry_price,
                "stop_price": stop_price,
                "take_profit_price": take_profit_price,
                "shares": shares,
                "est_loss": est_loss,
                "est_profit": est_profit,
            })
        except Exception as e:
            print(f"[WARN] {ticker} の取得でエラー: {e}")

    return candidates


def analyze_with_gemini(candidates: list[dict]) -> str:
    """計算済みデータをもとにGeminiで候補を絞り込み、通知文面を作成する"""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません。")

    client = genai.Client(api_key=api_key)

    prompt = f"""
あなたは日本株スイングトレード向けの「注文設計・通知整形アシスタント」です。
以下のPython計算済み候補データから、テクニカル・出来高バランスが良いものを最大{MAX_CANDIDATES}銘柄選び、
スマホからIFDOCO注文を入力しやすい定型メール本文を作成してください。

【厳守ルール】
1. 数値（株価・株数・利確・損切り・想定損益）は提供データの値をそのまま使い、勝手に計算し直さないこと。
2. 該当候補が0件の場合は「本日は条件に合致する候補なし（見送り）」と出力すること。
3. 決算発表直前の可能性がある銘柄については、発注前に各自で決算日を確認するよう注意書きを入れること。
4. 投資助言ではなく、事前定義ルールに基づく機械的スクリーニング案であることを明記すること。

【候補データ】
{candidates}

【出力フォーマット】
件名案：[日付] 日本株 IFDOCO注文候補（最大{MAX_CANDIDATES}件）

■ 候補X：[銘柄名]（[コード]）
・現在値 / 25日線：[終値]円 / [25日線]円（出来高比：[出来高比]倍）
・推奨株数：[株数]株（必要資金目安：[金額]円）
① 新規買い（指値）：[entry_price]円
② 利確売り（指値）：[take_profit_price]円（想定利益：+[est_profit]円）
③ 損切り売り（逆指値）：[stop_price]円以下で成行（想定損失：-[est_loss]円）
・メモ：[簡潔なコメント]
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text.strip()


def send_gmail(subject: str, body: str) -> None:
    """Gmail（SMTP + アプリパスワード）で自分宛に通知メールを送信する"""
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
    candidates = build_candidate_data()
    report = analyze_with_gemini(candidates)
    print("=== 生成された通知内容 ===")
    print(report)
    send_gmail(subject="【AI株通知】本日のIFDOCO注文候補", body=report)
    print("=== メール送信完了 ===")


if __name__ == "__main__":
    main()
