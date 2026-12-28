"""동적 팩터 가중치 모델 - 데이터 단계 (2~4)

2. 월말 8개 팩터 값 (코스피200 구성종목, 시점 기준 재무)
3. 팩터 성과 정답(y): 섹터 내 백분위 상위 30% 동일가중 21영업일 수익률 - 같은 종목 집합 평균
   (견고성 확인용: 상위 30% - 하위 30% 롱숏)
4. 시장 입력(X): 방법론 v2 5.1~5.3 규칙

설계: Notion STAT 12/21 「동적 팩터 가중치 모델 학습 방법론 v2」
실행: python build_data.py   (출력: output/)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PF = ROOT.parent
# 입력은 data/ Parquet을 풀어 놓은 build/input (python -m collect.materialize). 경로는 환경변수로 바꿀 수 있다.
CSV = Path(os.getenv("FM_CSV", PF / "build" / "input" / "csv"))
MACRO = Path(os.getenv("FM_MACRO", PF / "build" / "input" / "macro"))
EXTRA = Path(os.getenv("FM_EXTRA", PF / "build" / "input" / "extra"))
OUT = Path(os.getenv("FM_OUT", PF / "build" / "output"))
OUT.mkdir(parents=True, exist_ok=True)

START_DATE = "20160101"          # 모든 단계가 이 값 하나를 읽는다 (v2 8.1)
HOLD_DAYS = 21                   # 정답 기간 (영업일)
TOP_Q = 0.30
FIN_SECTOR = "코스피 200 금융"
STALE_DAYS = 460                 # 재무 기준 분기말이 이보다 오래되면 사용하지 않음

FACTORS = ["roe", "op_growth", "ep", "netdebt_ebitda", "vol60", "ret3m", "foreign20", "ocf_assets"]
FACTOR_KR = {
    "roe": "ROE", "op_growth": "영업이익 증가율", "ep": "E/P",
    "netdebt_ebitda": "순차입금/EBITDA(영업이익 대체)", "vol60": "60일 변동성",
    "ret3m": "3개월 수익률", "foreign20": "외국인 순매수 20일", "ocf_assets": "영업CF/총자산",
}
HIGHER_BETTER = {"roe": True, "op_growth": True, "ep": True, "netdebt_ebitda": False,
                 "vol60": False, "ret3m": True, "foreign20": True, "ocf_assets": True}
NONFIN_ONLY = {"netdebt_ebitda", "ocf_assets"}


def read(name, **kw):
    return pd.read_csv(CSV / name, encoding="utf-8-sig", **kw)


# ---------------------------------------------------------------- 공통 자료
def load_market():
    cal = read("07_거래일달력.csv", dtype=str)["거래일"].sort_values().tolist()
    px = read("07_일별주가시총.csv", dtype={"종목코드": str, "일자": str},
              usecols=["일자", "종목코드", "수정종가", "시가총액"])
    px = px.drop_duplicates(["일자", "종목코드"], keep="last")
    adj = px.pivot(index="일자", columns="종목코드", values="수정종가").sort_index()
    cap = px.pivot(index="일자", columns="종목코드", values="시가총액").sort_index()
    fl = read("10_종목별투자자순매수.csv", dtype={"종목코드": str, "일자": str},
              usecols=["일자", "종목코드", "외국인순매수금액"])
    fl = fl.drop_duplicates(["일자", "종목코드"], keep="last")
    fx = fl.pivot(index="일자", columns="종목코드", values="외국인순매수금액").sort_index()
    cal = [d for d in cal if d in adj.index]
    adj, cap = adj.reindex(cal), cap.reindex(cal)
    fx = fx.reindex(cal)
    return cal, adj, cap, fx


def load_universe():
    c = read("01_코스피200구성이력_자동.csv", dtype={"기준일": str, "종목코드": str})
    s = read("02_코스피200섹터_자동.csv", dtype={"기준일": str, "종목코드": str})
    s = s.drop_duplicates(["기준일", "종목코드"], keep="first")
    u = c[["기준일", "종목코드"]].merge(s[["기준일", "종목코드", "섹터"]], on=["기준일", "종목코드"], how="left")
    u["섹터"] = u["섹터"].fillna("미분류")
    u = u[u["기준일"] >= START_DATE]
    return u.rename(columns={"기준일": "date", "종목코드": "code", "섹터": "sector"})


# ---------------------------------------------------------------- 재무 (시점 기준)
def build_fundamentals():
    w = read("06_팩터계정_wide.csv", dtype={"stock_code": str, "available_date": "Int64"})
    w = w.rename(columns={"stock_code": "code"}).sort_values(["code", "year", "quarter"])
    w = w.drop_duplicates(["code", "year", "quarter"], keep="first")
    w["pidx"] = w["year"] * 4 + w["quarter"] - 1

    def quarterly(df, col):
        """Q1~Q3 = 분기값, Q4 = 연간값 - (Q1+Q2+Q3)."""
        v = df[col]
        out = v.where(df["quarter"] < 4)
        s = df.set_index("pidx")[col]
        q4 = df["quarter"] == 4
        prev3 = df.loc[q4, "pidx"].map(lambda p: s.reindex([p - 1, p - 2, p - 3]).sum(min_count=3))
        out.loc[q4] = v[q4] - prev3
        return out

    def ttm(df, qcol, annual_col):
        s = df.set_index("pidx")[qcol]
        r = df["pidx"].map(lambda p: s.reindex([p, p - 1, p - 2, p - 3]).sum(min_count=4))
        if annual_col is not None:   # Q4는 연간값이 곧 최근 4개 분기 합
            r = r.where(~((df["quarter"] == 4) & df[annual_col].notna()), df[annual_col])
        return r

    rows = []
    for code, df in w.groupby("code", sort=False):
        df = df.copy().reset_index(drop=True)
        # 지배주주 순이익: 없으면 연결 당기순이익으로 대체
        df["ni_ctrl_ann"] = df["지배주주순이익"].fillna(df["당기순이익"])
        df["q_ni_ctrl"] = quarterly(df, "지배주주순이익").fillna(quarterly(df, "당기순이익"))
        df["q_ni"] = quarterly(df, "당기순이익")
        df["q_op"] = quarterly(df, "영업이익")
        # 영업현금흐름은 연초부터 누적
        s = df.set_index("pidx")["영업현금흐름"]
        prev = df["pidx"].map(lambda p: s.get(p - 1, np.nan))
        df["q_ocf"] = np.where(df["quarter"] == 1, df["영업현금흐름"], df["영업현금흐름"] - prev)
        df["ttm_ni_ctrl"] = ttm(df, "q_ni_ctrl", "ni_ctrl_ann")
        df["ttm_op"] = ttm(df, "q_op", "영업이익")
        df["ttm_ocf"] = ttm(df, "q_ocf", "영업현금흐름")
        eq = df["지배주주지분"].fillna(df["자산총계"] - df["부채총계"])
        df["equity"] = eq
        se, sa = df.set_index("pidx")["equity"], df.set_index("pidx")["자산총계"]
        e4 = df["pidx"].map(lambda p: se.get(p - 4, np.nan))
        a4 = df["pidx"].map(lambda p: sa.get(p - 4, np.nan))
        df["avg_equity"] = np.where(e4.notna(), (eq + e4) / 2, eq)
        df["avg_assets"] = np.where(a4.notna(), (df["자산총계"] + a4) / 2, df["자산총계"])
        sop = df.set_index("pidx")["q_op"]
        op4 = df["pidx"].map(lambda p: sop.get(p - 4, np.nan))
        df["op_growth"] = (df["q_op"] - op4) / op4.abs().replace(0, np.nan)
        # 순차입금: 리스부채 제외(IFRS16 전후 기준 통일)
        debt = df[["단기차입금", "유동성장기부채", "사채", "장기차입금"]].sum(axis=1, min_count=1).fillna(0)
        cash = df[["현금및현금성자산", "단기금융상품"]].sum(axis=1, min_count=1).fillna(0)
        df["net_debt"] = debt - cash
        rows.append(df)
    f = pd.concat(rows, ignore_index=True)
    f["roe"] = f["ttm_ni_ctrl"] / f["avg_equity"].where(f["avg_equity"] > 0)
    f["ocf_assets"] = f["ttm_ocf"] / f["avg_assets"]
    # 순차입금/영업이익(TTM): 영업이익 <= 0 이면 가장 나쁜 값으로 둠
    f["netdebt_ebitda"] = np.where(f["ttm_op"] > 0, f["net_debt"] / f["ttm_op"], np.inf)
    f.loc[f["ttm_op"].isna(), "netdebt_ebitda"] = np.nan
    f["period_end"] = pd.to_datetime(f["year"].astype(str) + "-" + (f["quarter"] * 3).astype(str) + "-01") + pd.offsets.MonthEnd(0)
    f["avail"] = f["available_date"].astype("string")
    keep = ["code", "year", "quarter", "pidx", "period_end", "avail", "fs_div", "ttm_ni_ctrl", "ttm_op", "ttm_ocf",
            "equity", "avg_equity", "avg_assets", "net_debt", "roe", "op_growth", "ocf_assets", "netdebt_ebitda"]
    f = f[keep]
    f.to_csv(OUT / "fundamentals_quarterly.csv", index=False, encoding="utf-8-sig")
    return f


def pit_snapshot(f, date, col):
    """date 시점까지 공시된 분기 중 가장 최근 것에서 col 값을 가진 값 (분기별 최초 공시 기준)."""
    g = f[(f["avail"] <= date) & f[col].notna()]
    g = g[g["period_end"] >= pd.Timestamp(date) - pd.Timedelta(days=STALE_DAYS)]
    g = g.sort_values("pidx").groupby("code").tail(1)
    return g.set_index("code")[col]


# ---------------------------------------------------------------- 2. 월말 팩터 값
def build_factor_values(cal, adj, cap, fx, uni, f):
    logret = np.log(adj).diff()
    months = sorted(uni["date"].unique())
    pos = {d: i for i, d in enumerate(cal)}
    out = []
    for d in months:
        if d not in pos:
            continue
        i = pos[d]
        mem = uni[uni["date"] == d].set_index("code")
        df = pd.DataFrame(index=mem.index)
        df["sector"] = mem["sector"]
        # 재무 팩터
        for col in ["roe", "op_growth", "ocf_assets", "netdebt_ebitda", "ttm_ni_ctrl"]:
            df[col] = pit_snapshot(f, d, col).reindex(df.index)
        mc = cap.iloc[i].reindex(df.index)
        df["mktcap"] = mc
        df["ep"] = df["ttm_ni_ctrl"] / mc
        # 가격·수급 팩터
        win = logret.iloc[max(0, i - 59): i + 1].reindex(columns=df.index)
        df["vol60"] = win.std().where(win.count() >= 40)
        t3 = pd.Timestamp(d) - pd.DateOffset(months=3)
        j = max(k for k in range(i + 1) if pd.Timestamp(cal[k]) <= t3) if pd.Timestamp(cal[0]) <= t3 else None
        df["ret3m"] = (adj.iloc[i] / adj.iloc[j] - 1).reindex(df.index) if j is not None else np.nan
        fw = fx.iloc[max(0, i - 19): i + 1].reindex(columns=df.index)
        df["foreign20"] = (fw.sum(min_count=15) / mc).where(fw.count() >= 15)
        # 정답용 21영업일 수익률 (상장폐지 등은 마지막 가격)
        if i + HOLD_DAYS < len(cal):
            seg = adj.iloc[i: i + HOLD_DAYS + 1].reindex(columns=df.index)
            last = seg.iloc[1:].ffill().iloc[-1]
            df["fwd_ret"] = (last / seg.iloc[0] - 1)
            df["fwd_end"] = cal[i + HOLD_DAYS]
        else:
            df["fwd_ret"] = np.nan
            df["fwd_end"] = None
        # 금융 섹터는 4·8번 제외
        fin = df["sector"] == FIN_SECTOR
        for c in NONFIN_ONLY:
            df[f"{c}_all"] = df[c]           # 운영 점수는 WICS 기준으로 금융을 다시 가린다(score_equal_weight.py)
            df.loc[fin, c] = np.nan
        df["date"] = d
        out.append(df.reset_index())
    fv = pd.concat(out, ignore_index=True)
    # 영업이익 증가율 상하위 1% 절단 (월별 횡단면)
    q = fv.groupby("date")["op_growth"].transform
    fv["op_growth"] = fv["op_growth"].clip(q(lambda s: s.quantile(0.01)), q(lambda s: s.quantile(0.99)))
    fv.to_csv(OUT / "factor_values_monthly.csv", index=False, encoding="utf-8-sig")
    return fv


# ---------------------------------------------------------------- 3. 정답
def sector_pct(fv, col, higher=True):
    v = fv[col].replace([np.inf], np.nan if higher else np.inf)
    v = v if higher else -v
    return v.groupby([fv["date"], fv["sector"]]).rank(pct=True, method="average")


def build_targets(fv, momentum_direction=+1):
    recs = []
    for fac in FACTORS:
        higher = HIGHER_BETTER[fac]
        if fac == "ret3m" and momentum_direction < 0:
            higher = not higher
        raw = fv[fac]
        if fac == "netdebt_ebitda":
            raw = raw.replace(np.inf, 1e9)   # 영업적자 = 최하위
        sgn = 1 if higher else -1
        tmp = fv[["date", "code", "sector", "fwd_ret"]].copy()
        tmp["v"] = sgn * raw
        tmp["pct"] = tmp.groupby(["date", "sector"])["v"].rank(pct=True, method="average")
        tmp["gpct"] = tmp.groupby("date")["v"].rank(pct=True)          # 동점 정리용
        if fac in NONFIN_ONLY:
            tmp = tmp[tmp["sector"] != FIN_SECTOR]
        for d, g in tmp.groupby("date"):
            g = g[g["fwd_ret"].notna()]
            s = g[g["pct"].notna()].sort_values(["pct", "gpct"], ascending=False)
            n = int(round(TOP_Q * len(s)))
            if n < 10 or len(s) < 0.5 * len(g):
                continue
            top, bot = s.head(n), s.tail(n)
            recs.append({"date": d, "factor": fac, "n_valid": len(s), "n_top": n,
                         "top_ret": top["fwd_ret"].mean(), "avg_ret": g["fwd_ret"].mean(),
                         "bot_ret": bot["fwd_ret"].mean()})
    y = pd.DataFrame(recs)
    y["y_top_avg"] = (y["top_ret"] - y["avg_ret"]) * 100   # % 단위
    y["y_long_short"] = (y["top_ret"] - y["bot_ret"]) * 100
    return y


# ---------------------------------------------------------------- 4. 시장 입력
def _read_fred(name):
    d = pd.read_csv(MACRO / "fred_csv" / f"{name}.csv", encoding="utf-8-sig", na_values=["."])
    d["date"] = pd.to_datetime(d["date"])
    return d.set_index("date")["value"].dropna()


def _read_ecos(name):
    d = pd.read_csv(MACRO / "ecos_csv" / f"{name}.csv", encoding="utf-8-sig")
    key = "date" if "date" in d else "observation_month"
    d["date"] = pd.to_datetime(d[key])
    return d.set_index("date")["value"].dropna()


def _asof(series, avail_index, cal_idx):
    s = pd.Series(series.values, index=avail_index).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(cal_idx)).ffill().reindex(cal_idx)


def _slope(x, n):
    t = np.arange(n) - (n - 1) / 2
    def f(w):
        if np.isnan(w).any():
            return np.nan
        return (t * (w - w.mean())).sum() / (t * t).sum()
    return x.rolling(n).apply(f, raw=True)


def build_macro(cal):
    cidx = pd.DatetimeIndex(pd.to_datetime(cal))
    one = pd.Timedelta(days=1)
    d = {}
    # 국내 일별: 당일 / 미국 일별: 하루 늦춤
    for k, n in [("ktb3", "raw_treasury_3yr"), ("ktb10", "raw_treasury_10yr"), ("base", "raw_base_rate"), ("usdkrw", "raw_usdkrw")]:
        s = _read_ecos(n); d[k] = _asof(s, s.index, cidx)
    for k, n in [("ust2", "DGS2"), ("ust10", "DGS10"), ("tips10", "DFII10"), ("dff", "DFF"), ("vix", "VIXCLS"), ("wti", "DCOILWTICO")]:
        s = _read_fred(n); d[k] = _asof(s, s.index + one, cidx)
    X = pd.DataFrame(d, index=cidx)
    X["sp_kr10_3"] = X["ktb10"] - X["ktb3"]
    X["sp_us10_2"] = X["ust10"] - X["ust2"]
    X["sp_krus10"] = X["ktb10"] - X["ust10"]
    X["sp_policy"] = X["base"] - X["dff"]

    F = pd.DataFrame(index=cidx)
    rel = lambda s, n: _slope(s, n) * n / s.abs().rolling(n).mean()     # 양수 지표: 기울기/평균절댓값
    abs_ = lambda s, n: _slope(s, n) * n                                  # 0을 지나는 지표: %p 변화폭
    for k in ["ktb3", "ktb10", "ust2", "ust10", "vix"]:
        F[f"{k}_lv"] = X[k]; F[f"{k}_t20"] = rel(X[k], 20); F[f"{k}_t60"] = rel(X[k], 60)
    for k in ["tips10", "sp_kr10_3", "sp_us10_2", "sp_krus10"]:
        F[f"{k}_lv"] = X[k]; F[f"{k}_d20"] = abs_(X[k], 20); F[f"{k}_d60"] = abs_(X[k], 60)
    for k in ["base", "dff", "sp_policy"]:
        F[f"{k}_lv"] = X[k]; F[f"{k}_c60"] = X[k] - X[k].shift(60)
    for k, trend in [("usdkrw", rel), ("wti", abs_)]:
        m, sd = X[k].rolling(756, min_periods=500).mean(), X[k].rolling(756, min_periods=500).std()
        F[f"{k}_z36"] = (X[k] - m) / sd
        F[f"{k}_{'t' if trend is rel else 'd'}20"] = trend(X[k], 20)
        F[f"{k}_{'t' if trend is rel else 'd'}60"] = trend(X[k], 60)
    # 월간 지표: 이용 가능일 규칙 (ESI 당월 말, 미국 CPI 다음 달 15일, 산업생산 다음 달 18일)
    esi = _read_ecos("raw_esi")
    esi_av = esi.index + pd.offsets.MonthEnd(0)
    F["esi_lv"] = _asof(esi, esi_av, cidx)
    F["esi_c3"] = _asof(esi - esi.shift(3), esi_av, cidx)
    cpi = _read_fred("CPIAUCSL").asfreq("MS")          # 2025-10 결측은 그대로 (보간 안 함)
    cpi_av = cpi.index + pd.DateOffset(months=1, days=14)
    F["cpi_yoy"] = _asof((cpi / cpi.shift(12) - 1) * 100, cpi_av, cidx)
    F["cpi_3m_ann"] = _asof(((cpi / cpi.shift(3)) ** 4 - 1) * 100, cpi_av, cidx)
    ip = _read_fred("INDPRO").asfreq("MS")
    ip_av = ip.index + pd.DateOffset(months=1, days=17)
    F["ip_yoy"] = _asof((ip / ip.shift(12) - 1) * 100, ip_av, cidx)
    F["ip_c3"] = _asof((ip / ip.shift(3) - 1) * 100, ip_av, cidx)
    F.index = [x.strftime("%Y%m%d") for x in F.index]
    # 최신 값 날짜 기록
    last = {k: str(v.index.max().date()) for k, v in X.items() if hasattr(v, "index")}
    return F, X


def main():
    cal, adj, cap, fx = load_market()
    uni = load_universe()
    print("universe months", uni["date"].nunique(), "stocks", uni["code"].nunique())
    f = build_fundamentals()
    print("fundamentals", f.shape)
    fv = build_factor_values(cal, adj, cap, fx, uni, f)
    print("factor values", fv.shape)
    cov = fv.groupby(fv["date"].str[:4])[FACTORS].apply(lambda g: g.notna().mean()).round(2)
    cov.to_csv(OUT / "factor_coverage_by_year.csv", encoding="utf-8-sig")
    print(cov)

    # 3개월 수익률 방향: 2016~2019 학습 구간에서만 정하고 고정 (v2 3.2)
    y_mom = build_targets(fv, +1)
    m = y_mom[(y_mom["factor"] == "ret3m") & (y_mom["date"] <= "20191231")]["y_top_avg"].mean()
    direction = +1 if m >= 0 else -1
    y = build_targets(fv, direction) if direction < 0 else y_mom
    print("ret3m 2016-2019 mean (momentum)", round(m, 3), "-> direction", direction)
    y.to_csv(OUT / "targets_long.csv", index=False, encoding="utf-8-sig")

    F, X = build_macro(cal)
    me = sorted(uni["date"].unique())
    Fm = F.reindex(me)
    Fm.index.name = "date"
    Fm.to_csv(OUT / "macro_features_monthly.csv", encoding="utf-8-sig")
    Xm = X.copy(); Xm.index = [x.strftime("%Y%m%d") for x in Xm.index]
    Xm.reindex(me).to_csv(OUT / "macro_levels_monthly.csv", encoding="utf-8-sig")
    meta = {"START_DATE": START_DATE, "HOLD_DAYS": HOLD_DAYS, "TOP_Q": TOP_Q, "ret3m_direction": direction,
            "ret3m_2016_2019_mean_momentum_pct": round(float(m), 4),
            "months": len(me), "first_month": me[0], "last_month": me[-1],
            "n_features": Fm.shape[1]}
    json.dump(meta, open(OUT / "data_meta.json", "w"), ensure_ascii=False, indent=1)
    print(meta)


if __name__ == "__main__":
    main()
