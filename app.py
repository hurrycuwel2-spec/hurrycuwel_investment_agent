import os
import json
import base64
import urllib.request
import urllib.error
import pandas as pd
import streamlit as st

CONFIG_PATH = os.environ.get("CONFIG_PATH", "config.json")
HISTORY_CSV = os.environ.get("HISTORY_CSV", "trade_history.csv")

DEFAULT_CONFIG = {
    "risk": {
        "MAX_RISK_PER_TRADE_JPY": 10000,
        "MAX_POSITION_AMOUNT_JPY": 300000,
        "RR_RATIO": 1.8,
        "ATR_MULTIPLIER": 1.5,
        "RSI_UPPER_LIMIT": 65.0,
        "EARNINGS_ALERT_DAYS": 7,
        "COOLDOWN_DAYS": 3,
        "MAX_CANDIDATES": 3,
    },
    "review": {
        "DEDUP_SAME_DAY_TICKER": True,
        "ONLY_ORDERED": False,
    },
    "watchlist_jp": [],
    "watchlist_us": [],
}

CSV_COLUMNS = [
    "通知日", "銘柄コード", "銘柄名", "推奨株数", "新規指値",
    "利確指値", "損切逆指値", "想定利益", "想定損失",
    "RSI14", "出来高5日比", "ATR14", "トレンド判定",
    "実発注有無", "実績損益",
]


def load_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        return json.loads(json.dumps(DEFAULT_CONFIG))
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    merged["risk"].update(data.get("risk", {}))
    merged["review"].update(data.get("review", {}))
    merged["watchlist_jp"] = data.get("watchlist_jp", [])
    merged["watchlist_us"] = data.get("watchlist_us", [])
    return merged


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def load_history_df() -> pd.DataFrame:
    if not os.path.exists(HISTORY_CSV):
        return pd.DataFrame(columns=CSV_COLUMNS)
    df = pd.read_csv(HISTORY_CSV, dtype=str).fillna("")
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[CSV_COLUMNS]


def save_history_df(df: pd.DataFrame) -> None:
    df[CSV_COLUMNS].to_csv(HISTORY_CSV, index=False, encoding="utf-8")


def push_file_to_github(path: str, message: str, branch: str = "main") -> tuple[bool, str]:
    token = st.secrets.get("GITHUB_TOKEN", os.environ.get("GITHUB_TOKEN", ""))
    repo = st.secrets.get("GITHUB_REPO", os.environ.get("GITHUB_REPO", ""))
    if not token or not repo:
        return False, "GITHUB_TOKEN または GITHUB_REPO が未設定です（ローカル保存のみ完了）。"

    api_url = f"https://api.github.com/repos/{repo}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
    }

    sha = None
    try:
        req = urllib.request.Request(f"{api_url}?ref={branch}", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            sha = meta.get("sha")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            return False, f"SHA取得エラー: HTTP {e.code}"

    with open(path, "rb") as f:
        content_b64 = base64.b64encode(f.read()).decode("ascii")

    payload = {"message": message, "content": content_b64, "branch": branch}
    if sha:
        payload["sha"] = sha

    try:
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status in (200, 201):
                return True, f"GitHubへ反映しました（{path}）。"
            return False, f"GitHub反映に失敗しました: HTTP {resp.status}"
    except Exception as e:
        return False, f"GitHub反映エラー: {e}"


def compute_metrics(df: pd.DataFrame, dedup: bool, only_ordered: bool) -> dict:
    if df.empty:
        return {
            "count": 0, "closed_count": 0, "win_rate": 0.0,
            "realized_total": 0.0, "sl_total": 0.0, "filtered_df": df,
        }

    work = df.copy()
    if only_ordered:
        work = work[work["実発注有無"].str.strip() != ""]
    if dedup:
        work = work.drop_duplicates(subset=["通知日", "銘柄コード"], keep="last")

    pnl_num = pd.to_numeric(work["実績損益"].str.replace(",", "").str.strip(), errors="coerce")
    realized = pnl_num.dropna()
    wins = realized[realized >= 0]
    losses = realized[realized < 0]

    closed_count = len(realized)
    win_rate = (len(wins) / closed_count * 100.0) if closed_count > 0 else 0.0

    work = work.copy()
    work["_pnl_num"] = pnl_num
    return {
        "count": len(work),
        "closed_count": closed_count,
        "win_rate": round(win_rate, 1),
        "realized_total": float(realized.sum()) if closed_count > 0 else 0.0,
        "sl_total": float(losses.sum()) if len(losses) > 0 else 0.0,
        "filtered_df": work,
    }


def main():
    st.set_page_config(page_title="AI株トレード管理ダッシュボード", layout="wide")
    st.title("AI株トレード 管理・レビューダッシュボード")

    cfg = load_config()
    df = load_history_df()

    with st.sidebar:
        st.header("集計フィルター")
        dedup = st.checkbox("同日・同一銘柄の重複を除外", value=bool(cfg["review"].get("DEDUP_SAME_DAY_TICKER", True)))
        only_ordered = st.checkbox("実発注あり（実発注有無 記入済）のみ", value=bool(cfg["review"].get("ONLY_ORDERED", False)))
        branch = st.text_input("GitHub ブランチ", value="main")

    tab_dash, tab_hist, tab_cfg = st.tabs(["ダッシュボード", "履歴・実績入力", "設定・監視銘柄管理"])

    with tab_dash:
        m = compute_metrics(df, dedup=dedup, only_ordered=only_ordered)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("確定損益合計", f"{int(round(m['realized_total'])):+,}円")
        c2.metric("損切り(SL)合計", f"{int(round(m['sl_total'])):,}円")
        c3.metric("確定勝率", f"{m['win_rate']}%", help=f"実績入力済み {m['closed_count']} / 対象 {m['count']}件")
        c4.metric("対象シグナル数", f"{m['count']}件")

        st.caption("※ 未決済の仮想含み損益は過大表示防止のため確定損益と分離しています。")

        work = m["filtered_df"]
        if not work.empty and work["_pnl_num"].notna().any():
            chart_df = work.dropna(subset=["_pnl_num"]).sort_values("通知日").copy()
            chart_df["累積確定損益"] = chart_df["_pnl_num"].cumsum()
            st.subheader("累積確定損益推移")
            st.line_chart(chart_df.set_index("通知日")["累積確定損益"])
        else:
            st.info("実績損益が入力されると累積確定損益グラフが表示されます。")

    with tab_hist:
        st.subheader("trade_history.csv 編集（実発注有無・実績損益）")
        edited_df = st.data_editor(
            df,
            num_rows="dynamic",
            use_container_width=True,
            height=460,
            key="history_editor",
        )
        col_s1, col_s2 = st.columns(2)
        if col_s1.button("CSVをローカル保存", type="primary"):
            save_history_df(edited_df)
            st.success(f"{HISTORY_CSV} を保存しました。")
        if col_s2.button("CSVを保存してGitHubへ反映"):
            save_history_df(edited_df)
            ok, msg = push_file_to_github(HISTORY_CSV, "chore: update trade_history.csv from dashboard", branch=branch)
            (st.success if ok else st.warning)(msg)

    with tab_cfg:
        st.subheader("リスク・スクリーニングパラメータ")
        risk = cfg["risk"]
        r1, r2, r3, r4 = st.columns(4)
        risk["MAX_RISK_PER_TRADE_JPY"] = int(r1.number_input("1トレード許容損失(円)", min_value=1000, step=1000, value=int(risk["MAX_RISK_PER_TRADE_JPY"])))
        risk["MAX_POSITION_AMOUNT_JPY"] = int(r2.number_input("1銘柄投資上限(円)", min_value=50000, step=50000, value=int(risk["MAX_POSITION_AMOUNT_JPY"])))
        risk["RR_RATIO"] = float(r3.number_input("目標RR比", min_value=0.5, max_value=5.0, step=0.1, value=float(risk["RR_RATIO"])))
        risk["ATR_MULTIPLIER"] = float(r4.number_input("ATR倍率", min_value=0.5, max_value=4.0, step=0.1, value=float(risk["ATR_MULTIPLIER"])))

        p1, p2, p3, p4 = st.columns(4)
        risk["RSI_UPPER_LIMIT"] = float(p1.number_input("RSI上限", min_value=40.0, max_value=90.0, step=1.0, value=float(risk["RSI_UPPER_LIMIT"])))
        risk["EARNINGS_ALERT_DAYS"] = int(p2.number_input("決算前除外日数", min_value=0, max_value=30, step=1, value=int(risk["EARNINGS_ALERT_DAYS"])))
        risk["COOLDOWN_DAYS"] = int(p3.number_input("クールダウン日数", min_value=0, max_value=30, step=1, value=int(risk["COOLDOWN_DAYS"])))
        risk["MAX_CANDIDATES"] = int(p4.number_input("抽出最大銘柄数", min_value=1, max_value=10, step=1, value=int(risk["MAX_CANDIDATES"])))

        cfg["review"]["DEDUP_SAME_DAY_TICKER"] = dedup
        cfg["review"]["ONLY_ORDERED"] = only_ordered

        st.subheader("日本株ウォッチリスト（enabledでON/OFF・追加）")
        jp_df = pd.DataFrame(cfg["watchlist_jp"] or [{"code": "", "name": "", "enabled": True}])
        jp_edited = st.data_editor(jp_df, num_rows="dynamic", use_container_width=True, height=320, key="jp_editor")

        st.subheader("米国株ウォッチリスト（enabledでON/OFF・追加）")
        us_df = pd.DataFrame(cfg["watchlist_us"] or [{"code": "", "name": "", "enabled": True}])
        us_edited = st.data_editor(us_df, num_rows="dynamic", use_container_width=True, height=240, key="us_editor")

        c_cfg1, c_cfg2 = st.columns(2)
        if c_cfg1.button("設定を保存（config.json）", type="primary"):
            cfg["watchlist_jp"] = [r for r in jp_edited.to_dict(orient="records") if str(r.get("code", "")).strip()]
            cfg["watchlist_us"] = [r for r in us_edited.to_dict(orient="records") if str(r.get("code", "")).strip()]
            save_config(cfg)
            st.success(f"{CONFIG_PATH} を保存しました（日本株 {len(cfg['watchlist_jp'])} / 米国株 {len(cfg['watchlist_us'])}）。")
        if c_cfg2.button("設定を保存してGitHubへ反映"):
            cfg["watchlist_jp"] = [r for r in jp_edited.to_dict(orient="records") if str(r.get("code", "")).strip()]
            cfg["watchlist_us"] = [r for r in us_edited.to_dict(orient="records") if str(r.get("code", "")).strip()]
            save_config(cfg)
            ok, msg = push_file_to_github(CONFIG_PATH, "chore: update config.json from dashboard", branch=branch)
            (st.success if ok else st.warning)(msg)


if __name__ == "__main__":
    main()
