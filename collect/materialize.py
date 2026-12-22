"""data/ Parquet → factor_model이 읽는 CSV 폴더(build/input/{csv,macro,extra})

factor_model의 고정된 계산 코드를 바꾸지 않으려고 예전 수집기와 같은 파일 이름·열 이름으로 풀어 준다.
실행: python -m collect.materialize [--end YYYYMMDD]
"""
import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from collect import store

BUILD = Path(os.getenv("STAT_BUILD_DIR", store.REPO / "build"))


def adjusted_close(px):
    """collector.adjust_prices와 같은 계산: 종가/기준가(=종가-대비)를 이어 붙여 마지막 거래일 기준으로 맞춘다."""
    px = px.sort_values(["종목코드", "일자"], kind="stable")
    code = px["종목코드"].to_numpy()
    close = px["원종가"].to_numpy(dtype=float)
    diff, rate = px["대비"].to_numpy(dtype=float), px["등락률"].to_numpy(dtype=float)
    base = close - np.abs(diff) * np.where(rate < 0, -1, 1)
    by_rate = np.where(np.isnan(rate), 1.0, 1 + rate / 100)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(base > 0, close / base, by_rate)
    ratio[close == 0] = 1.0
    first = np.r_[True, code[1:] != code[:-1]]
    ratio[first] = 1.0
    level = pd.Series(ratio, index=px.index).groupby(code).cumprod()
    level = level.where(close > 0)
    last_close = px["원종가"].where(px["원종가"] > 0).groupby(code).transform("last")
    last_level = level.groupby(code).transform("last")
    return (level * last_close / last_level).round(4)


def ecos_fallback(ecos, bonds, fred, end):
    """ECOS를 못 받은 구간만 대체: 국고채 3·10년=KRX 장외 수익률, 원/달러=FRED DEXKOUS, 기준금리=마지막 값 유지.

    data/에는 저장하지 않고 계산용 CSV에만 붙인다. 학습 때와 같은 규칙이다.
    """
    b = bonds.set_index("date")
    fx = fred[fred["series"] == "DEXKOUS"].set_index("date")["value"]
    subs = {"treasury_3yr": b.get("국고채3년"), "treasury_10yr": b.get("국고채10년"), "usdkrw": fx}
    add, used = [], []
    for name, s in subs.items():
        last = ecos.loc[ecos["series"] == name, "date"].max()
        if s is None or (pd.Timestamp(end) - pd.Timestamp(last)).days <= 4:
            continue
        s = s.dropna()
        s = s[(s.index > last) & (s.index <= end)]
        if len(s):
            add.append(pd.DataFrame({"series": name, "date": s.index, "value": s.values}))
            used.append(name)
    base = ecos[ecos["series"] == "base_rate"].sort_values("date").iloc[-1]
    if (pd.Timestamp(end) - pd.Timestamp(base["date"])).days > 4:
        days = pd.date_range(pd.Timestamp(base["date"]) + timedelta(days=1), end).strftime("%Y-%m-%d")
        add.append(pd.DataFrame({"series": "base_rate", "date": days, "value": base["value"]}))
        used.append("base_rate(마지막 값 유지)")
    return pd.concat([ecos] + add, ignore_index=True), used


def materialize(end=None, out=None):
    out = Path(out or BUILD / "input")
    csv, macro, extra = out / "csv", out / "macro", out / "extra"
    for d in (csv, macro / "fred_csv", macro / "ecos_csv", extra):
        d.mkdir(parents=True, exist_ok=True)
    cut = lambda df, c: df[df[c] <= end] if end else df
    px = cut(store.read("prices"), "일자")
    px["수정종가"] = adjusted_close(px)
    px[["일자", "종목코드", "종목명", "원종가", "수정종가", "시가총액"]].to_csv(csv / "07_일별주가시총.csv", index=False)
    pd.DataFrame({"거래일": sorted(px["일자"].unique())}).to_csv(csv / "07_거래일달력.csv", index=False)
    end = end or px["일자"].max()
    cut(store.read("flows"), "일자").to_csv(csv / "10_종목별투자자순매수.csv", index=False)
    cut(store.read("index_daily"), "BAS_DD").to_csv(csv / "11_코스피200지수일별.csv", index=False)
    cut(store.read("constituents"), "기준일").to_csv(csv / "01_코스피200구성이력_자동.csv", index=False)
    cut(store.read("sectors"), "기준일").to_csv(csv / "02_코스피200섹터_자동.csv", index=False)
    store.read("financials").to_csv(csv / "06_팩터계정_wide.csv", index=False)
    store.read("archive_disclosures").to_csv(csv / "09_전체공시목록.csv", index=False)

    fred, ecos, bonds = store.read("fred"), store.read("ecos"), store.read("bonds")
    for s, g in fred.groupby("series"):
        g[["date", "value"]].to_csv(macro / "fred_csv" / f"{s}.csv", index=False, na_rep=".")
    ecos, used = ecos_fallback(ecos, bonds, fred, pd.Timestamp(end).strftime("%Y-%m-%d"))
    for s, g in ecos.groupby("series"):
        g = g[["date", "value"]].rename(columns={"date": "observation_month"} if s == "esi" else {})
        g.to_csv(macro / "ecos_csv" / f"raw_{s}.csv", index=False)
    bonds.to_csv(extra / "krx_bond_yields.csv", index=False)
    notes = ["ECOS 대체 사용: " + ", ".join(used)] if used else []
    (out / "notes.json").write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")
    print(f"계산용 CSV: {out} (주가 {len(px):,}행, 마지막 {px['일자'].max()})", *notes, sep="\n  ")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=None)
    materialize(ap.parse_args().end)
