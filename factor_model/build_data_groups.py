"""입력 묶음 확장 (실험 v3_groups): 가진 데이터로 만들 수 있는 입력을 8개 묶음으로 정리

공통 묶음 (모든 팩터에 같은 값)
  macro        기존 시장 지표 45열 (v2 5.1~5.3)
  rates_extra  국고 30-10년, 미국 30-10년, 국고3년-CD91일 (수준·60일 변화폭)
  market       코스피200 20·60일 수익률·60일 변동성, 중소형-코스피200 20·60일 상대수익률, TOP10-코스피200 60일
  credit       회사채 AA- − 국고 3년 (수준·20·60일), BBB- − AA- (수준·60일)   [KRX 장외 채권수익률]
  flow         코스피200 전체 외국인·기관·개인 순매수 20·60일 합 ÷ 시가총액 합
  event        최근 3개월 공시 건수 ÷ 구성종목 수: 자기주식취득·처분, 유상증자, 현금·현물배당, 합병·분할
팩터별 묶음 (팩터마다 다른 값)
  factor_feat  팩터 모멘텀 fm1·fm3·fm12, 팩터 간 상대 모멘텀(fm3 − 8개 평균), 최근 12개월 팩터 성과 변동성
  factor_flow  팩터 상위 30% 묶음의 외국인·기관 20일 순매수 비율 − 전체 평균
모두 t 월말에 알 수 있는 값만 사용. 실행: python build_data_groups.py (build_data.py, build_data_ext.py 다음)
"""
import json

import numpy as np
import pandas as pd

from build_data import (EXTRA, CSV, FACTORS, FIN_SECTOR, HIGHER_BETTER, NONFIN_ONLY, OUT, ROOT, TOP_Q, _asof, _read_ecos,
                        _read_fred, _slope, load_market)

GROUPS_SHARED = ["macro", "rates_extra", "market", "credit", "flow", "event"]
GROUPS_FACTOR = ["factor_feat", "factor_flow"]


def top_sets(fv, direction):
    """build_targets와 같은 규칙으로 (월말, 팩터)별 상위 30% 종목 집합."""
    out = {}
    for fac in FACTORS:
        higher = HIGHER_BETTER[fac]
        if fac == "ret3m" and direction < 0:
            higher = not higher
        raw = fv[fac].replace(np.inf, 1e9) if fac == "netdebt_ebitda" else fv[fac]
        tmp = fv[["date", "code", "sector"]].copy()
        tmp["v"] = (1 if higher else -1) * raw
        tmp["pct"] = tmp.groupby(["date", "sector"])["v"].rank(pct=True, method="average")
        tmp["gpct"] = tmp.groupby("date")["v"].rank(pct=True)
        if fac in NONFIN_ONLY:
            tmp = tmp[tmp["sector"] != FIN_SECTOR]
        for d, g in tmp[tmp["pct"].notna()].groupby("date"):
            g = g.sort_values(["pct", "gpct"], ascending=False)
            out[(d, fac)] = set(g.head(int(round(TOP_Q * len(g))))["code"])
    return out


def main():
    meta = json.load(open(OUT / "data_meta.json"))
    cal, adj, cap, fx = load_market()
    cidx = pd.DatetimeIndex(pd.to_datetime(cal))
    fv = pd.read_csv(OUT / "factor_values_monthly.csv", dtype={"code": str, "date": str})
    X = pd.read_csv(OUT / "macro_features_monthly.csv", dtype={"date": str}).set_index("date")
    months = list(X.index)
    pos = {d: i for i, d in enumerate(cal)}
    asof_pos = lambda d: max(i for i, c in enumerate(cal) if c <= d)
    shared = {"macro": X}

    # rates_extra
    one = pd.Timedelta(days=1)
    s30 = _read_ecos("raw_treasury_30yr"); s10 = _read_ecos("raw_treasury_10yr")
    u30 = _read_fred("DGS30"); u10 = _read_fred("DGS10")
    bd = pd.read_csv(EXTRA / "krx_bond_yields.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    R = pd.DataFrame(index=cidx)
    R["kr30_10"] = _asof(s30, s30.index, cidx) - _asof(s10, s10.index, cidx)
    R["us30_10"] = _asof(u30, u30.index + one, cidx) - _asof(u10, u10.index + one, cidx)
    R["kr3_cd"] = _asof(bd["국고채3년"].dropna(), bd["국고채3년"].dropna().index, cidx) - _asof(bd["CD"].dropna(), bd["CD"].dropna().index, cidx)
    G = pd.DataFrame(index=cidx)
    for c in R:
        G[f"{c}_lv"] = R[c]; G[f"{c}_d60"] = _slope(R[c], 60) * 60
    G.index = cal
    shared["rates_extra"] = G

    # market
    ix = pd.read_csv(CSV / "11_코스피200지수일별.csv", encoding="utf-8-sig", dtype={"BAS_DD": str})
    def idx(name):
        s = ix[ix["IDX_NM"] == name].drop_duplicates("BAS_DD").set_index("BAS_DD")["CLSPRC_IDX"]
        return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").reindex(cal).ffill()
    k, small, top10 = idx("코스피 200"), idx("코스피 200 중소형주"), idx("코스피 200 TOP 10")
    M = pd.DataFrame(index=cal)
    M["k200_r20"] = k / k.shift(20) - 1
    M["k200_r60"] = k / k.shift(60) - 1
    M["k200_vol60"] = np.log(k).diff().rolling(60).std() * np.sqrt(252)
    M["size_rel20"] = (small / small.shift(20)) - (k / k.shift(20))
    M["size_rel60"] = (small / small.shift(60)) - (k / k.shift(60))
    M["top10_rel60"] = (top10 / top10.shift(60)) - (k / k.shift(60))
    shared["market"] = M

    # credit
    aa = (bd["회사채AA"] - bd["국고채3년"]).dropna(); bb = (bd["회사채BBB"] - bd["회사채AA"]).dropna()
    C = pd.DataFrame(index=cidx)
    C["credit_lv"] = _asof(aa, aa.index, cidx)
    C["credit_d20"] = _slope(C["credit_lv"], 20) * 20
    C["credit_d60"] = _slope(C["credit_lv"], 60) * 60
    C["bbb_aa_lv"] = _asof(bb, bb.index, cidx)
    C["bbb_aa_d60"] = _slope(C["bbb_aa_lv"], 60) * 60
    C.index = cal
    shared["credit"] = C

    # flow (시장 전체: 그달 구성종목 기준)
    fl = pd.read_csv(CSV / "10_종목별투자자순매수.csv", encoding="utf-8-sig", dtype={"종목코드": str, "일자": str},
                     usecols=["일자", "종목코드", "외국인순매수금액", "기관순매수금액", "개인순매수금액"])
    fl = fl.drop_duplicates(["일자", "종목코드"], keep="last")
    piv = {c: fl.pivot(index="일자", columns="종목코드", values=c).reindex(cal) for c in ["외국인순매수금액", "기관순매수금액", "개인순매수금액"]}
    mem = fv.groupby("date")["code"].apply(list).to_dict()
    F = pd.DataFrame(index=months, dtype=float)
    stock_flow = {}
    for d in months:
        if d not in mem:
            continue
        i = asof_pos(d); codes = mem[d]
        mc = cap.iloc[i].reindex(codes)
        for c, tag in [("외국인순매수금액", "for"), ("기관순매수금액", "inst"), ("개인순매수금액", "indiv")]:
            for n in (20, 60):
                w = piv[c].iloc[max(0, i - n + 1): i + 1].reindex(columns=codes).sum(min_count=1)
                F.loc[d, f"flow_{tag}{n}"] = w.sum() / mc.sum()
                if n == 20 and tag in ("for", "inst"):
                    stock_flow[(d, tag)] = (w / mc)
    shared["flow"] = F

    # event (최근 3개월 공시 건수 / 구성종목 수)
    ds = pd.read_csv(CSV / "09_전체공시목록.csv", encoding="utf-8-sig", dtype=str)
    pats = {"ev_buyback": "자기주식취득", "ev_treasury_sell": "자기주식처분", "ev_rights": "유상증자",
            "ev_dividend": "현금ㆍ현물배당", "ev_mna": "합병|분할"}
    E = pd.DataFrame(index=months, dtype=float)
    for d in months:
        if d not in mem:
            continue
        lo = (pd.Timestamp(d) - pd.DateOffset(months=3)).strftime("%Y%m%d")
        sub = ds[(ds["rcept_dt"] > lo) & (ds["rcept_dt"] <= d) & ds["stock_code"].isin(mem.get(d, []))]
        sub = sub[~sub["report_nm"].str.contains("기재정정|첨부|철회", regex=True)]
        n = max(len(mem.get(d, [])), 1)
        for c, p in pats.items():
            E.loc[d, c] = sub["report_nm"].str.contains(p, regex=True).sum() / n
    shared["event"] = E

    # factor_feat
    fm = pd.read_csv(OUT / "factor_momentum_monthly.csv", dtype={"date": str})
    ym = pd.read_csv(OUT / "factor_returns_1m_hold.csv", dtype={"date": str})
    per_factor = {}
    for tgt in ["y_top_avg", "y_long_short"]:
        f0 = fm[fm["target"] == tgt]
        P = ym.pivot(index="date", columns="factor", values=tgt).reindex(months)[FACTORS].shift(1)
        fm3 = f0.pivot(index="date", columns="factor", values="fm3").reindex(months)[FACTORS]
        for f in FACTORS:
            g = f0[f0["factor"] == f].set_index("date").reindex(months)[["fm1", "fm3", "fm12"]].copy()
            g["fm3_rel"] = fm3[f] - fm3.mean(axis=1)
            g["fvol12"] = P[f].rolling(12, min_periods=6).std()
            per_factor[(tgt, f)] = g
    # factor_flow
    tops = top_sets(fv, meta["ret3m_direction"])
    FF = {f: pd.DataFrame(index=months, columns=["ff_for20", "ff_inst20"], dtype=float) for f in FACTORS}
    for d in months:
        for tag, col in [("for", "ff_for20"), ("inst", "ff_inst20")]:
            r = stock_flow.get((d, tag))
            if r is None:
                continue
            base = r.mean()
            for f in FACTORS:
                s = tops.get((d, f))
                if s:
                    FF[f].loc[d, col] = r.reindex(list(s)).mean() - base

    # 저장 (long 형식)
    sh = pd.concat({g: shared[g].reindex(months) for g in GROUPS_SHARED}, axis=1)
    sh.index.name = "date"
    sh.to_csv(OUT / "groups_shared_monthly.csv", encoding="utf-8-sig")
    rows = []
    for tgt in ["y_top_avg", "y_long_short"]:
        for f in FACTORS:
            g = pd.concat({"factor_feat": per_factor[(tgt, f)], "factor_flow": FF[f]}, axis=1)
            g.columns = [f"{a}|{b}" for a, b in g.columns]
            g.insert(0, "factor", f); g.insert(0, "target", tgt)
            rows.append(g.reset_index().rename(columns={"index": "date"}))
    pd.concat(rows).to_csv(OUT / "groups_factor_monthly.csv", index=False, encoding="utf-8-sig")
    summary = {g: list(shared[g].columns) for g in GROUPS_SHARED}
    summary |= {"factor_feat": list(per_factor[("y_top_avg", FACTORS[0])].columns), "factor_flow": ["ff_for20", "ff_inst20"]}
    json.dump(summary, open(OUT / "groups_columns.json", "w"), ensure_ascii=False, indent=1)
    print({k: len(v) for k, v in summary.items()})
    print(sh.xs("event", axis=1, level=0).describe().round(3))
    print(sh.xs("flow", axis=1, level=0).describe().round(4))


if __name__ == "__main__":
    main()
