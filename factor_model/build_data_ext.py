"""입력 보완 (실험 v2_ext): 팩터 모멘텀 · 코스피200 · 신용스프레드

- 팩터 모멘텀: 월말 s에 만든 상위 30% 묶음을 다음 월말까지 보유한 성과(같은 정답 정의, 보유기간만 1개월)를
  t 시점에 이미 확정된 값만 사용. fm1 = s=t-1 (t-1월말 → t월말), fm3·fm12 = 최근 3·12개월 평균.
- 코스피200: 20·60거래일 수익률, 60거래일 변동성 (11_코스피200지수일별)
- 신용스프레드: KRX 장외 채권수익률 회사채 AA-(무보증 3년) − 국고채 3년 (pykrx, extra/krx_bond_yields.csv)
실행: python build_data_ext.py   (build_data.py 출력 필요)
"""
import json

import numpy as np
import pandas as pd

from build_data import EXTRA, CSV, FACTORS, OUT, ROOT, _asof, _slope, build_targets, load_market


def main():
    meta = json.load(open(OUT / "data_meta.json"))
    cal, adj, cap, fx = load_market()
    pos = {d: i for i, d in enumerate(cal)}
    fv = pd.read_csv(OUT / "factor_values_monthly.csv", dtype={"code": str, "date": str})
    months = sorted(fv["date"].unique())

    # 1) 1개월 보유 팩터 성과 (월말 s → 다음 월말)
    parts = []
    for a, b in zip(months[:-1], months[1:]):
        g = fv[fv["date"] == a].copy()
        seg = adj.iloc[pos[a]: pos[b] + 1].reindex(columns=g["code"])
        g["fwd_ret"] = (seg.iloc[1:].ffill().iloc[-1] / seg.iloc[0] - 1).values
        parts.append(g)
    fvm = pd.concat(parts, ignore_index=True)
    ym = build_targets(fvm, meta["ret3m_direction"])
    ym.to_csv(OUT / "factor_returns_1m_hold.csv", index=False, encoding="utf-8-sig")

    rows = []
    for tgt in ["y_top_avg", "y_long_short"]:
        P = ym.pivot(index="date", columns="factor", values=tgt).reindex(months)[FACTORS]
        L = P.shift(1)                      # t에 확정된 값: t-1월말 → t월말
        for f in FACTORS:
            rows.append(pd.DataFrame({"date": months, "factor": f, "target": tgt,
                                      "fm1": L[f].values,
                                      "fm3": L[f].rolling(3, min_periods=2).mean().values,
                                      "fm12": L[f].rolling(12, min_periods=6).mean().values}))
    fm = pd.concat(rows, ignore_index=True)
    fm.to_csv(OUT / "factor_momentum_monthly.csv", index=False, encoding="utf-8-sig")

    # 2) 코스피200
    ix = pd.read_csv(CSV / "11_코스피200지수일별.csv", encoding="utf-8-sig", dtype={"BAS_DD": str})
    k = ix[ix["IDX_NM"] == "코스피 200"].drop_duplicates("BAS_DD").set_index("BAS_DD")["CLSPRC_IDX"]
    k = pd.to_numeric(k.astype(str).str.replace(",", ""), errors="coerce").reindex(cal).ffill()
    lr = np.log(k).diff()
    M = pd.DataFrame(index=cal)
    M["k200_r20"] = k / k.shift(20) - 1
    M["k200_r60"] = k / k.shift(60) - 1
    M["k200_vol60"] = lr.rolling(60).std() * np.sqrt(252)

    # 3) 신용스프레드 (KRX, 당일 값)
    bd = pd.read_csv(EXTRA / "krx_bond_yields.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    sp = (bd["회사채AA"] - bd["국고채3년"]).dropna()
    cidx = pd.DatetimeIndex(pd.to_datetime(cal))
    s = _asof(sp, sp.index, cidx)
    s.index = cal
    M["credit_lv"] = s
    M["credit_d20"] = _slope(s, 20) * 20
    M["credit_d60"] = _slope(s, 60) * 60

    X = pd.read_csv(OUT / "macro_features_monthly.csv", dtype={"date": str}).set_index("date")
    Xe = X.join(M.reindex(X.index))
    Xe.index.name = "date"
    Xe.to_csv(OUT / "macro_features_ext_monthly.csv", encoding="utf-8-sig")
    print("ext features", Xe.shape, "factor momentum rows", len(fm))
    print(Xe[[c for c in M.columns]].describe().round(3))


if __name__ == "__main__":
    main()
