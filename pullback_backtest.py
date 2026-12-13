"""月線回測轉強策略 回測器  (streamlit run pullback_backtest.py)"""
import numpy as np
import pandas as pd
import requests
import streamlit as st

API = "https://api.finmindtrade.com/api/v4/data"
FILTERS = {"trend": "月線上彎", "wave": "前波夠強", "vol": "回檔量縮",
           "nth": "第1~2次回測", "market": "大盤在月線上", "rr": "前高空間≥N倍停損"}


# ---------- 資料 ----------
@st.cache_data(ttl=3600, show_spinner=False)
def finmind(dataset, stock_id, start, end, token):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(API, params={"dataset": dataset, "data_id": stock_id,
                                  "start_date": start, "end_date": end},
                     headers=headers, timeout=30)
    try:
        body = r.json()
    except ValueError:
        r.raise_for_status()
        raise RuntimeError("FinMind 回傳格式錯誤")
    if r.status_code != 200:
        raise RuntimeError(body.get("msg", f"HTTP {r.status_code}"))
    return pd.DataFrame(body.get("data", []))


def load_price(stock_id, start, end, token):
    raw = finmind("TaiwanStockPrice", stock_id, start, end, token)
    if raw.empty:
        return raw
    df = raw.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume"})
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df.sort_values("date").reset_index(drop=True)


def adjust_dividend(df, div):
    """用除權息前後參考價做向前還原（不含減資、分割）"""
    df = df.copy()
    cols = ["open", "high", "low", "close"]
    df[cols] = df[cols].astype(float)
    if div.empty:
        return df
    for _, d in div.iterrows():
        before, after = float(d["before_price"]), float(d["after_price"])
        if before > 0 and after > 0:
            df.loc[df["date"] < pd.to_datetime(d["date"]), cols] *= after / before
    return df


# ---------- 訊號 ----------
def add_indicators(df, market):
    d = df.copy()
    d["ma10"] = d["close"].rolling(10).mean()
    d["ma20"] = d["close"].rolling(20).mean()
    if market is None or market.empty:
        d["mkt_ok"] = True
    else:
        m = market.set_index("date")["close"]
        ok = m > m.rolling(20).mean()
        d["mkt_ok"] = ok.reindex(d["date"]).fillna(False).to_numpy(dtype=bool)
    return d


def find_signals(d, p, use, log=None):
    """第 t 根收盤後判斷，只用 t 以前的資料"""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    ma = d["ma20"].to_numpy(float)
    mkt = d["mkt_ok"].to_numpy(bool)
    out, base_hist = [], []
    for t in range(80, len(d)):
        # 基本型：回測碰到月線 + 紅K站回 + 收盤過昨高
        if not (c[t] > ma[t] and c[t] > o[t] and c[t] > h[t - 1]):
            continue
        start = t - p["peak_window"]
        peak = start + int(np.argmax(h[start:t]))
        days = t - peak                       # 前高距今天數
        date = d["date"].iat[t].date()
        near = (l[t - 5:t + 1] <= ma[t - 5:t + 1] * (1 + p["touch"])).any()

        def block(why):
            if log is not None and near:       # 只記錄近期有碰月線的轉強日
                log[t] = {"日期": date, "結果": "未進場", "原因": why}

        if not (p["pb_min"] <= days <= p["pb_max"]):
            block(f"前高距今 {days} 天（限 {p['pb_min']}~{p['pb_max']}）")
            continue
        pb = slice(peak + 1, t + 1)
        if not (l[pb] <= ma[pb] * (1 + p["touch"])).any():
            block("回檔沒碰到月線")
            continue
        worst = (c[pb] / ma[pb] - 1).min()
        if worst < -p["deep"]:
            block(f"收盤跌破月線 {-worst:.1%}（上限 {p['deep']:.0%}）")
            continue
        nth = 1 + sum(1 for x in base_hist if t - x <= 60)
        base_hist.append(t)
        wave_low = l[max(0, peak - 30):peak + 1].min()
        ok = {
            "trend": c[t] > c[t - 20],
            "wave": h[peak] >= h[peak - 59:peak + 1].max()
                    and h[peak] / wave_low - 1 >= p["wave_gain"],
            "vol": v[peak + 1:t].mean() < v[peak - 4:peak + 1].mean() * p["vol_ratio"],
            "nth": nth <= 2,
            "market": mkt[t],
        }
        fail = [FILTERS[k] for k in use if k in ok and not ok[k]]
        if fail:
            block("濾網未過：" + "、".join(fail))
        else:
            out.append({"i": t, "stop": l[pb].min(), "target": h[peak], "nth": nth})
    return out


def find_breaks(d, p, use, log=None):
    """跌破月線後站回：收盤站上月線，且過「破線段最低那根K」的高點"""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    ma = d["ma20"].to_numpy(float)
    mkt = d["mkt_ok"].to_numpy(bool)
    out, base_hist, used = [], [], set()
    for t in range(80, len(d)):
        below = [j for j in range(t - p["wait"], t) if c[j] < ma[j]]
        if not below:
            continue
        j = below[-1]                          # 最近一次收在月線下
        first = j
        while c[first - 1] < ma[first - 1]:    # 往回找這段破線的起點
            first -= 1
        k = first + int(np.argmin(l[first:t]))  # 低點K
        if k in used or not (c[t] > ma[t] and c[t] > o[t] and c[t] > h[k]):
            continue
        used.add(k)                            # 同一個低點只算第一次站上
        date = d["date"].iat[t].date()

        def block(why):
            if log is not None:
                log[t] = {"日期": date, "結果": "未進場", "原因": why}

        length = j - first + 1
        if length > p["max_below"]:
            block(f"月線下待了 {length} 天（上限 {p['max_below']}）")
            continue
        worst = (c[first:j + 1] / ma[first:j + 1] - 1).min()
        if worst < -p["deep"]:
            block(f"收盤跌破月線 {-worst:.1%}（上限 {p['deep']:.0%}）")
            continue
        nth = 1 + sum(1 for x in base_hist if t - x <= 60)
        base_hist.append(t)
        start = first - p["peak_window"]
        peak = start + int(np.argmax(h[start:first]))
        wave_low = l[max(0, peak - 30):peak + 1].min()
        ok = {
            "trend": c[t] > c[t - 20],
            "wave": h[peak] >= h[peak - 59:peak + 1].max()
                    and h[peak] / wave_low - 1 >= p["wave_gain"],
            "vol": v[first:t].mean() < v[peak - 4:peak + 1].mean() * p["vol_ratio"],
            "nth": nth <= 2,
            "market": mkt[t],
        }
        fail = [FILTERS[x] for x in use if x in ok and not ok[x]]
        if fail:
            block("濾網未過：" + "、".join(fail))
        else:
            out.append({"i": t, "stop": l[k], "target": h[peak], "nth": nth})
    return out


def signals_for(d, p, use, log=None):
    fn = find_breaks if p.get("pattern", "break") == "break" else find_signals
    return fn(d, p, use, log)


# ---------- 交易模擬 ----------
def simulate(d, signals, p, use, mode, log=None):
    """
    隔日開盤進場；收盤跌破停損 -> 隔日開盤出。
    mode A：到前高賣一半、停損移到成本，剩下跌破 MA10 出。
    mode B：不設目標，獲利後跌破 MA10 出。
    """
    o, h, c = (d[k].to_numpy(float) for k in ["open", "high", "close"])
    ma10 = d["ma10"].to_numpy(float)
    dates = d["date"].to_numpy()
    n, trades, busy_until = len(d), [], -1
    buy_cost = p["fee"] + p["slip"]
    sell_cost = p["fee"] + p["slip"] + p["tax"]

    for s in signals:
        at_close = p.get("entry") == "close"
        e = s["i"] if at_close else s["i"] + 1

        def note(result, why=""):
            if log is not None:
                log[s["i"]] = {"日期": pd.Timestamp(dates[s["i"]]).date(), "結果": result, "原因": why}

        if e >= n:
            note("未進場", "還沒有隔日資料")
            continue
        if e <= busy_until:
            note("未進場", "前一筆還在持有")
            continue
        entry, stop0, target = (c if at_close else o)[e], s["stop"], s["target"]
        if entry >= c[e - 1] * 1.095:          # 近漲停，視為買不到
            note("未進場", "進場價近漲停")
            continue
        risk = entry - stop0
        if risk <= 0:
            note("未進場", "進場價已低於停損價")
            continue
        if risk / entry > p["max_stop"]:
            note("未進場", f"停損距離 {risk / entry:.1%}（上限 {p['max_stop']:.0%}）")
            continue
        if "rr" in use and (target - entry) / risk < p["rr"]:
            note("未進場", f"前高空間只有停損的 {(target - entry) / risk:.1f} 倍")
            continue
        note("進場")

        stop, half_px, exit_px, exit_i, reason = stop0, None, None, None, None
        for i in range(e + 1 if at_close else e, n):
            if mode == "A" and half_px is None and target > entry and h[i] >= target:
                half_px = max(o[i], target)
                stop = max(stop, entry)
            why = None
            if c[i] < stop:
                why = "停損" if stop == stop0 else "保本"
            elif c[i] < ma10[i] and (half_px is not None or c[i] > entry):
                why = "跌破MA10"
            elif i - e >= p["max_hold"]:
                why = "時間到"
            if why and i + 1 < n:
                exit_px, exit_i, reason = o[i + 1], i + 1, why
                break
        closed = exit_px is not None
        if not closed:
            exit_px, exit_i, reason = c[-1], n - 1, "未平倉"

        avg_exit = exit_px if half_px is None else (half_px + exit_px) / 2
        ret = avg_exit * (1 - sell_cost) / (entry * (1 + buy_cost)) - 1
        trades.append({
            "訊號日": pd.Timestamp(dates[s["i"]]).date(),
            "進場日": pd.Timestamp(dates[e]).date(),
            "出場日": pd.Timestamp(dates[exit_i]).date(),
            "進場": round(entry, 2), "停損": round(stop0, 2), "前高": round(target, 2),
            "均出場": round(avg_exit, 2), "出場原因": reason,
            "報酬%": round(ret * 100, 2), "R": round(ret / (risk / entry), 2),
            "closed": closed,
        })
        busy_until = exit_i - 1
    return trades


def stats(t):
    if t.empty or not t["closed"].any():
        return {"交易數": 0}
    t = t[t["closed"]].sort_values("出場日")
    win, loss = t.loc[t["報酬%"] > 0, "報酬%"], t.loc[t["報酬%"] <= 0, "報酬%"]
    cum = np.r_[0.0, t["R"].cumsum().to_numpy()]
    streak = worst = 0
    for r in t["報酬%"]:
        streak = streak + 1 if r <= 0 else 0
        worst = max(worst, streak)
    return {
        "交易數": len(t),
        "勝率%": round(len(win) / len(t) * 100, 1),
        "平均報酬%": round(t["報酬%"].mean(), 2),
        "賺賠比": round(win.mean() / abs(loss.mean()), 2) if len(win) and loss.mean() < 0 else np.nan,
        "獲利因子": round(win.sum() / abs(loss.sum()), 2) if loss.sum() < 0 else np.nan,
        "平均R": round(t["R"].mean(), 2),
        "累積R最大回落": round(float((np.maximum.accumulate(cum) - cum).max()), 1),
        "最長連虧": worst,
    }


def run(data, p, use, mode):
    rows = []
    for sid, d in data.items():
        for tr in simulate(d, signals_for(d, p, use), p, use, mode):
            rows.append({"股票": sid, **tr})
    return pd.DataFrame(rows)


# ---------- 介面 ----------
def main():
    st.set_page_config(page_title="月線回測策略", layout="wide")
    st.title("月線回測轉強策略 回測")
    sb = st.sidebar
    token = sb.text_input("FinMind Token（可空白）", type="password")
    ids = sb.text_area("股票代號（逗號分隔）", "2330,2317,2454,2308,2382,3231,2603,1519,3017,2379")
    start = sb.date_input("開始日", pd.Timestamp("2019-01-01"))
    end = sb.date_input("結束日", pd.Timestamp.today())
    split = sb.date_input("樣本外起始日", pd.Timestamp("2024-01-01"))
    pattern = sb.radio("進場型態", ["break", "touch"], format_func=lambda m: {
        "break": "跌破月線後站回（過低點K高點）", "touch": "碰月線轉強（過昨高）"}[m])
    entry_at = sb.radio("進場價", ["close", "open"], format_func=lambda m: {
        "close": "訊號日收盤", "open": "隔日開盤"}[m])
    mode = sb.radio("出場方式", ["A", "B"], format_func=lambda m: {
        "A": "A：前高出一半 + MA10", "B": "B：不設目標，只用 MA10"}[m])
    use = [k for k, label in FILTERS.items() if sb.checkbox(label, value=k in ("trend", "market"), key=k)]
    with sb.expander("參數"):
        p = {
            "wait": st.number_input("破線後幾天內要站回", 1, 10, 3),
            "max_below": st.number_input("月線下最多幾天", 1, 20, 5),
            "peak_window": st.number_input("找前高天數", 5, 40, 15),
            "pb_min": st.number_input("回檔最少天數", 2, 20, 3),
            "pb_max": st.number_input("回檔最多天數", 3, 40, 12),
            "touch": st.number_input("觸及月線容許 %", 0.0, 10.0, 2.0) / 100,
            "deep": st.number_input("收盤最多跌破月線 %", 0.0, 15.0, 6.0) / 100,
            "wave_gain": st.number_input("前波最小漲幅 %", 0.0, 100.0, 10.0) / 100,
            "vol_ratio": st.number_input("回檔量 / 上漲量", 0.1, 2.0, 0.7),
            "rr": st.number_input("空間 / 停損 倍數", 0.0, 5.0, 1.5),
            "max_stop": st.number_input("最大停損 %", 1.0, 20.0, 10.0) / 100,
            "max_hold": st.number_input("最長持有天數", 5, 200, 40),
            "fee": st.number_input("手續費 %（單邊）", 0.0, 0.1425, 0.1425, format="%.4f") / 100,
            "tax": st.number_input("證交稅 %", 0.0, 0.3, 0.3) / 100,
            "slip": st.number_input("滑價 %（單邊）", 0.0, 1.0, 0.1) / 100,
        }
    p.update(pattern=pattern, entry=entry_at)
    if not sb.button("開始回測", type="primary"):
        st.info("左側設定好後按「開始回測」。")
        return

    s, e = str(start), str(end)
    try:
        market = load_price("TAIEX", s, e, token)
    except Exception as ex:
        st.error(f"大盤資料讀取失敗：{ex}")
        return
    if market.empty:
        st.error("抓不到大盤資料，請檢查日期或 Token。")
        return

    data, failed = {}, []
    codes = list(dict.fromkeys(x.strip() for x in ids.replace("，", ",").split(",") if x.strip()))
    bar = st.progress(0.0)
    for n, sid in enumerate(codes, 1):
        try:
            px = load_price(sid, s, e, token)
            if len(px) <= 100:
                failed.append(f"{sid}（資料不足）")
            else:
                div = finmind("TaiwanStockDividendResult", sid, s, e, token)
                data[sid] = add_indicators(adjust_dividend(px, div), market)
        except Exception as ex:
            failed.append(f"{sid}（{ex}）")
        bar.progress(n / len(codes))
    if failed:
        st.warning("略過：" + "、".join(failed))
    if not data:
        return

    trades = run(data, p, use, mode)
    st.subheader("目前設定的結果")
    if trades.empty:
        st.warning("沒有任何交易，請放寬條件或增加股票。")
    else:
        parts = {"全期間": trades,
                 "樣本內": trades[trades["訊號日"] < split],
                 "樣本外": trades[trades["訊號日"] >= split]}
        st.dataframe(pd.DataFrame({k: stats(v) for k, v in parts.items()}).T, width="stretch")

    st.subheader("濾網效果比較（樣本內）")
    st.caption("用樣本內挑條件，樣本外只拿來驗收。")
    combos = {"基準：只有型態": []}
    combos.update({f"基準 + {v}": [k] for k, v in FILTERS.items()})
    combos["全部濾網"] = list(FILTERS)
    table = {}
    for name, u in combos.items():
        t = run(data, p, u, mode)
        table[name] = stats(t[t["訊號日"] < split] if not t.empty else t)
    st.dataframe(pd.DataFrame(table).T, width="stretch")

    st.subheader("訊號檢查：為什麼這天沒進場")
    st.caption("列出型態出現的日子，以及進場或被擋掉的原因。沒列出的日子代表型態本身不成立。")
    checks = []
    for sid, d in data.items():
        log = {}
        simulate(d, signals_for(d, p, use, log), p, use, mode, log)
        checks += [{"股票": sid, **log[i]} for i in sorted(log, reverse=True)]
    st.dataframe(pd.DataFrame(checks), width="stretch", hide_index=True)

    if not trades.empty:
        st.subheader("累積 R（已平倉）")
        closed = trades[trades["closed"]].sort_values("出場日")
        st.line_chart(closed.groupby("出場日")["R"].sum().cumsum())
        st.subheader("交易明細")
        show = trades.drop(columns="closed")
        st.dataframe(show, width="stretch", hide_index=True)
        st.download_button("下載 CSV", show.to_csv(index=False).encode("utf-8-sig"), "trades.csv")


if __name__ == "__main__":
    main()
