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

            if rsi14 is not None and rsi14 > cfg["rsi_upper_limit"]:
                skipped_logs.append(f"{name}: RSI({rsi14})が上限({cfg['rsi_upper_limit']})超過")
                continue

            qual = get_qualitative_info(ticker, today_jst, cfg["earnings_alert_days"])
            if qual["upcoming_earnings"]:
                skipped_logs.append(
                    f"{name}: 決算発表が{qual['earnings_days_left']}日後({qual['earnings_date']})のため自動除外"
                )
                continue

            if is_jp:
                entry_price = float(math.floor(latest_close))
                risk_per_share = float(max(1, math.ceil(atr14 * cfg["atr_multiplier"])))
                stop_price = float(max(1, entry_price - risk_per_share))
                actual_risk_per_share = entry_price - stop_price
                reward_per_share = float(round(actual_risk_per_share * cfg["rr_ratio"]))
                take_profit_price = entry_price + reward_per_share
            else:
                entry_price = round(latest_close, 2)
                risk_per_share = round(max(0.05, atr14 * cfg["atr_multiplier"]), 2)
                stop_price = round(max(0.05, entry_price - risk_per_share), 2)
                actual_risk_per_share = round(entry_price - stop_price, 2)
                reward_per_share = round(actual_risk_per_share * cfg["rr_ratio"], 2)
                take_profit_price = round(entry_price + reward_per_share, 2)

            if actual_risk_per_share <= 0:
                continue

            risk_per_share_jpy = actual_risk_per_share * effective_fx
            price_per_share_jpy = entry_price * effective_fx

            raw_shares = cfg["max_risk_jpy"] / risk_per_share_jpy
            shares = math.floor(raw_shares / unit_shares) * unit_shares

            if shares * price_per_share_jpy > cfg["max_pos_jpy"]:
                shares = math.floor((cfg["max_pos_jpy"] / price_per_share_jpy) / unit_shares) * unit_shares

            if shares < unit_shares:
                min_unit_risk_jpy = round(risk_per_share_jpy * unit_shares)
                skipped_logs.append(f"{name}: 最小単元({unit_shares}株)損失約{min_unit_risk_jpy:,}円が上限超過")
                continue

            est_loss_jpy = round(shares * actual_risk_per_share * effective_fx)
            est_profit_jpy = round(shares * reward_per_share * effective_fx)
            position_amount_jpy = round(shares * entry_price * effective_fx)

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
            if 45 <= (rsi14 or 50) <= cfg["rsi_upper_limit"]:
                score += 2
            if vol_ratio_5d >= 1.1:
                score += 1

            candidates.append({
                "market": market,
                "currency": "JPY" if is_jp else "USD",
                "fx_rate": effective_fx,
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
                "atr14": round(atr14, decimals),
                "atr_pct": round((atr14 / latest_close) * 100, 2),
                "entry_price": int(entry_price) if is_jp else entry_price,
                "stop_price": int(stop_price) if is_jp else stop_price,
                "take_profit_price": int(take_profit_price) if is_jp else take_profit_price,
                "shares": shares,
                "position_amount_jpy": position_amount_jpy,
                "est_loss_jpy": est_loss_jpy,
                "est_profit_jpy": est_profit_jpy,
                "earnings_date": qual["earnings_date"] or "取得なし",
                "earnings_days_left": qual["earnings_days_left"],
                "news_headlines": qual["news_headlines"],
            })
        except Exception as e:
            skipped_logs.append(f"{name}: 取得エラー({e})")

    candidates.sort(key=lambda x: (x["score"], x["vol_ratio_5d"]), reverse=True)
    return candidates, skipped_logs


def save_candidates_to_csv(selected: list[dict], date_str: str) -> None:
    file_exists = os.path.exists(HISTORY_CSV)
    fieldnames = [
        "通知日", "銘柄コード", "銘柄名", "推奨株数", "新規指値",
        "利確指値", "損切逆指値", "想定利益", "想定損失",
        "RSI14", "出来高5日比", "ATR14", "トレンド判定",
        "実発注有無", "実績損益"
    ]

    existing_keys = set()
    if file_exists:
        with open(HISTORY_CSV, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_keys.add((row.get("通知日"), row.get("銘柄コード")))

    with open(HISTORY_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for c in selected:
            if (date_str, c["code"]) in existing_keys:
                continue
            writer.writerow({
                "通知日": date_str,
                "銘柄コード": c["code"],
                "銘柄名": c["name"],
                "推奨株数": c["shares"],
                "新規指値": c["entry_price"],
                "利確指値": c["take_profit_price"],
                "損切逆指値": c["stop_price"],
                "想定利益": c["est_profit_jpy"],
                "想定損失": c["est_loss_jpy"],
                "RSI14": c["rsi14"],
                "出来高5日比": c["vol_ratio_5d"],
                "ATR14": c["atr14"],
                "トレンド判定": c["trend_status"],
                "実発注有無": "",
                "実績損益": "",
            })


def analyze_with_gemini(top_candidates: list[dict], total_in_budget: int, skipped_logs: list[str], today_str: str, market: str, fx_rate: float, cfg: dict) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません。")

    client = genai.Client(api_key=api_key)
    is_jp = (market == "JP")
    market_label = "日本株（30銘柄監視・100株単位）" if is_jp else f"米国株（20銘柄監視・1株単位・参考為替 1USD={fx_rate}円）"
    unit_str = "円" if is_jp else "ドル"
    total_watch = len(WATCHLIST_JP) if is_jp else len(WATCHLIST_US)

    prompt = f"""
あなたはスイングトレード向けの「定量＋定性分析・注文設計アシスタント」です。
対象市場：{market_label}
以下のPython計算済み上位候補データ（最大{cfg["max_candidates"]}銘柄・決算{cfg["earnings_alert_days"]}日以内・RSI>{cfg["rsi_upper_limit"]}・直近{cfg["cooldown_days"]}日未決済は除外済み）について、スマホからIFDOCO注文を入力しやすい定型メール本文を作成してください。

【厳守ルール】
1. 数値（株価・株数・利確・損切り・想定損益・各指標値）は提供データの値をそのまま使い、勝手に再計算・改変しないこと。
2. 通貨単位は、株価・指値・TP・SL・MA・ATRは「{unit_str}」、必要資金・想定利益・想定損失は「円（円換算済み）」として記載すること。
3. 候補が0件の場合は「本日は資金管理・テクニカル・定性条件に合致する候補なし（見送り）」と出力すること。
4. 各銘柄について、次回決算予定日（earnings_date）および直近ニュース見出し（news_headlines）を必ず記載すること。空または取得不可の場合は「取得なし」と明記し、省略しないこと。
5. 明確な悪材料（不祥事・下方修正・公募増資等）がある場合は見送り注意を促すこと。
6. 投資助言ではなく、事前定義ルール（許容損失{cfg["max_risk_jpy"]:,}円・投資上限{cfg["max_pos_jpy"]:,}円・ATR倍率{cfg["atr_multiplier"]}・RR比1:{cfg["rr_ratio"]}・RSI上限{cfg["rsi_upper_limit"]}・決算{cfg["earnings_alert_days"]}日以内除外・クールダウン{cfg["cooldown_days"]}日）に基づく機械的スクリーニング結果であることを末尾に明記すること。

【抽出済み上位候補データ（定性情報含む）】
{top_candidates}

【除外された銘柄ログ】
{skipped_logs}

【出力フォーマット】
対象日：{today_str}｜市場：{market_label}（監視{total_watch}銘柄 → 条件通過{total_in_budget}銘柄 → 抽出{len(top_candidates)}銘柄）

■ 候補X：[name]（[code]）
【IFDOCO注文値】
・推奨株数：[shares]株（必要資金：約[position_amount_jpy]円）
① 新規買い（指値）：[entry_price]{unit_str}
② 利確売り（指値）：[take_profit_price]{unit_str}（想定利益：約+[est_profit_jpy]円）
③ 損切り売り（逆指値）：[stop_price]{unit_str}以下で成行（想定損失：約-[est_loss_jpy]円）

【判断材料（テクニカル・ボラティリティ・定性情報）】
・トレンド判定：[trend_status]
・移動平均線：5日線 [ma5]{unit_str} / 25日線 [ma25]{unit_str}（乖離率 [dev_ma25_pct]%） / 75日線 [ma75]{unit_str}
・騰落率・RSI：前日比 [change_1d_pct]% / 5日比 [change_5d_pct]% / RSI(14日) [rsi14]
・出来高・値動き幅：出来高5日平均比 [vol_ratio_5d]倍 / ATR(14日) [atr14]{unit_str}（株価の[atr_pct]%）
・決算予定：[earnings_date]
・直近ニュース：[news_headlinesの見出しを要約または列挙。空なら「取得なし」と明記]
・選定理由と注意点：[テクニカル指標と直近ニュース・イベントを踏まえた具体的な解説を2〜4行で]
---

【本日のスクリーニング総括】
・全体の相場傾向と注意点（除外された銘柄の主な理由や、発注前の最終確認ポイント）
"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            text = (response.text or "").strip()
            if text:
                return text
        except Exception as e:
            print(f"[WARN] Gemini生成リトライ({attempt + 1}/3): {e}")
            time.sleep(3 * (attempt + 1))

    raise RuntimeError("Gemini APIの応答取得に3回失敗しました。")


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
    parser = argparse.ArgumentParser(description="日米スイングトレード候補通知エージェント")
    parser.add_argument("--market", choices=["JP", "US"], default="JP", help="対象市場 (JP または US)")
    parser.add_argument("--rr-ratio", type=float, default=RR_RATIO, help="目標リスクリワード比")
    parser.add_argument("--atr-multiplier", type=float, default=ATR_MULTIPLIER, help="ATR倍率")
    parser.add_argument("--rsi-upper", type=float, default=RSI_UPPER_LIMIT, help="RSI上限フィルター")
    parser.add_argument("--earnings-days", type=int, default=EARNINGS_ALERT_DAYS, help="決算前除外日数")
    parser.add_argument("--cooldown-days", type=int, default=COOLDOWN_DAYS, help="未決済クールダウン日数")
    parser.add_argument("--max-risk-jpy", type=int, default=MAX_RISK_PER_TRADE_JPY, help="許容損失額(円)")
    parser.add_argument("--max-pos-jpy", type=int, default=MAX_POSITION_AMOUNT_JPY, help="投資上限額(円)")
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES, help="抽出最大銘柄数")
    args = parser.parse_args()

    cfg = {
        "rr_ratio": args.rr_ratio,
        "atr_multiplier": args.atr_multiplier,
        "rsi_upper_limit": args.rsi_upper,
        "earnings_alert_days": args.earnings_days,
        "cooldown_days": args.cooldown_days,
        "max_risk_jpy": args.max_risk_jpy,
        "max_pos_jpy": args.max_pos_jpy,
        "max_candidates": args.max_candidates,
    }

    jst = timezone(timedelta(hours=9))
    today_str = datetime.now(jst).strftime("%Y-%m-%d")

    fx_rate = 1.0 if args.market == "JP" else get_usdjpy_rate()
    candidates, skipped_logs = build_candidate_data(market=args.market, fx_rate=fx_rate, cfg=cfg)
    top_candidates = candidates[:cfg["max_candidates"]]

    save_candidates_to_csv(top_candidates, today_str)
    report = analyze_with_gemini(top_candidates, len(candidates), skipped_logs, today_str, args.market, fx_rate, cfg)

    market_tag = "日本株30" if args.market == "JP" else "米国株20"
    print("=== 生成された通知内容 ===")
    print(report)
    send_gmail(subject=f"【AI株通知・{market_tag}】{today_str} IFDOCO注文候補", body=report)
    print("=== メール送信完了 ===")


if __name__ == "__main__":
    main()
