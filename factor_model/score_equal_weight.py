"""운영 단계: 8개 팩터 1/8 가중치로 종목·섹터 매력도 산출

- 섹터 = WICS 대분류 10개(wics.py). 학습·그림자 운용은 코스피200 섹터를 그대로 쓴다
- 팩터 점수 = 섹터 안 백분위(0~100, 높을수록 좋음). 방향은 build_data.py와 같음
  (3개월 수익률은 data_meta.json의 ret3m_direction: -1이면 반전 = 낮을수록 좋음)
- 종합 점수 = 점수가 있는 팩터의 가중 평균. 가중치 1/8, 빠진 팩터(금융의 4·8번 등)는 남은 팩터로 다시 나눔
- 섹터 매력도 = 섹터 종목 종합 점수의 시가총액 가중 평균과 단순 평균
실행: python score_equal_weight.py [YYYYMMDD]   (기본: 마지막 월말)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import wics
from build_data import CSV, FACTORS, FACTOR_KR, HIGHER_BETTER, NONFIN_ONLY, OUT

WEIGHTS = {f: 1 / len(FACTORS) for f in FACTORS}   # 운영 가중치 (모델 미채택 → 1/8)


def main():
    meta = json.load(open(OUT / "data_meta.json"))
    fv = pd.read_csv(OUT / "factor_values_monthly.csv", dtype={"code": str, "date": str})
    date = sys.argv[1] if len(sys.argv) > 1 else fv["date"].max()
    g = fv[fv["date"] == date].copy()
    names = pd.read_csv(CSV / "07_일별주가시총.csv",
                        encoding="utf-8-sig", dtype={"종목코드": str, "일자": str}, usecols=["일자", "종목코드", "종목명"])
    names = names[names["일자"] <= date].drop_duplicates("종목코드", keep="last").set_index("종목코드")["종목명"]
    g["name"] = g["code"].map(names)
    g["sector"], g["industry"], missing = wics.assign(g["code"], g["sector"])
    if missing:
        print("WICS 분류가 없어 임시로 배정한 종목(data/wics.csv에 추가 필요):", ", ".join(missing), file=sys.stderr)
    for c in NONFIN_ONLY:                                 # 금융 여부도 WICS로 가린다(예: 카카오페이는 IT)
        g[c] = g[f"{c}_all"].where(g["sector"] != wics.FIN)

    for f in FACTORS:
        higher = HIGHER_BETTER[f]
        if f == "ret3m" and meta.get("ret3m_direction", 1) < 0:
            higher = not higher
        v = g[f].replace(np.inf, 1e18) if f == "netdebt_ebitda" else g[f]
        v = v if higher else -v
        g[f"s_{f}"] = (v.groupby(g["sector"]).rank(pct=True, method="average") * 100).round(1)

    S = g[[f"s_{f}" for f in FACTORS]]
    W = pd.Series({f"s_{f}": WEIGHTS[f] for f in FACTORS})
    mask = S.notna()
    g["n_factors"] = mask.sum(axis=1)
    g["score"] = ((S.fillna(0) * W).sum(axis=1) / (mask * W).sum(axis=1)).round(2)
    g.loc[g["n_factors"] < 4, "score"] = np.nan          # 팩터 4개 미만이면 순위 제외
    g["rank_all"] = g["score"].rank(ascending=False, method="min")
    g["rank_sector"] = g.groupby("sector")["score"].rank(ascending=False, method="min")

    cols = ["date", "code", "name", "sector", "industry", "score", "rank_all", "rank_sector", "n_factors", "mktcap"] + \
           [f"s_{f}" for f in FACTORS] + FACTORS
    stocks = g[cols].sort_values("rank_all")
    stocks.rename(columns={f"s_{f}": f"점수_{FACTOR_KR[f]}" for f in FACTORS}).to_csv(
        OUT / f"attractiveness_stocks_{date}.csv", index=False, encoding="utf-8-sig")

    ok = g[g["score"].notna()]
    sec = ok.groupby("sector").apply(lambda d: pd.Series({
        "종목수": len(d), "시총가중_점수": np.average(d["score"], weights=d["mktcap"].fillna(0) + 1),
        "단순평균_점수": d["score"].mean(),
        "상위3종목": ", ".join(d.sort_values("score", ascending=False)["name"].fillna(d["code"]).head(3))}),
        include_groups=False)
    sec["순위"] = sec["시총가중_점수"].rank(ascending=False, method="min")
    sec = sec.sort_values("순위").round(2)
    sec.to_csv(OUT / f"attractiveness_sectors_{date}.csv", encoding="utf-8-sig")

    pd.DataFrame({"factor": FACTORS, "factor_kr": [FACTOR_KR[f] for f in FACTORS],
                  "weight": [WEIGHTS[f] for f in FACTORS],
                  "basis": "모델 채택 조건 미충족 → 1/8 (학습 결과 2026-12-21)"}).to_csv(
        OUT / "weights_operating.csv", index=False, encoding="utf-8-sig")
    print(date, "stocks", len(stocks), "ranked", ok.shape[0])
    print(stocks[["code", "name", "sector", "score", "n_factors"]].head(10).to_string())
    print(sec.to_string())


if __name__ == "__main__":
    main()
