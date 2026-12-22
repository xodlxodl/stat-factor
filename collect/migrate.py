"""최초 1회: 기존 수집 CSV(collect_factor_data/output/csv, STAT_DATA_CSV, extra)를 data/ Parquet으로 옮긴다.

실행: python -m collect.migrate --csv <csv 폴더> --macro <STAT_DATA_CSV> --bonds <krx_bond_yields.csv>
저장하지 않는 열: 수정종가(읽을 때 계산), 출처·collected_at(전 행이 같은 출처).
"""
import argparse
from pathlib import Path

import pandas as pd

from collect import store

PRICE_COLS = ["일자", "종목코드", "종목명", "원종가", "대비", "등락률", "상장주식수", "시가총액", "거래량", "거래대금"]
FLOW_COLS = ["일자", "종목코드", "외국인순매수금액", "기관순매수금액", "개인순매수금액", "기타법인순매수금액"]
INDEX_NUM = ["CLSPRC_IDX", "CMPPREVDD_IDX", "FLUC_RT", "OPNPRC_IDX", "HGPRC_IDX", "LWPRC_IDX", "ACC_TRDVOL",
             "ACC_TRDVAL", "MKTCAP"]
FIN_TEXT = ["stock_code", "fs_div", "first_rcept_no", "api_rcept_dt", "available_date"]


def norm_prices(df):
    df = df[PRICE_COLS].copy()
    for c in ["원종가", "상장주식수", "시가총액", "거래량", "거래대금"]:
        df[c] = pd.to_numeric(df[c]).astype("int64")
    for c in ["대비", "등락률"]:
        df[c] = pd.to_numeric(df[c]).astype("float64")
    return df


def norm_flows(df):
    df = df[FLOW_COLS].copy()
    for c in FLOW_COLS[2:]:
        df[c] = pd.to_numeric(df[c]).round().astype("int64")
    return df


def norm_index(df):
    df = df[["BAS_DD", "IDX_CLSS", "IDX_NM"] + INDEX_NUM].copy()
    for c in INDEX_NUM:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce").astype("float64")
    return df


def norm_financials(df):
    df = df.copy()
    for c in df.columns:
        if c in ("year", "quarter"):
            df[c] = df[c].astype("int64")
        elif c in FIN_TEXT:
            df[c] = [None if pd.isna(v) or v == "" else str(v) for v in df[c]]
        else:
            df[c] = pd.to_numeric(df[c]).astype("float64")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--macro", type=Path, required=True)
    ap.add_argument("--bonds", type=Path, required=True)
    a = ap.parse_args()

    def r(name, **kw):
        return pd.read_csv(a.csv / name, encoding="utf-8-sig", **kw)

    tables = {
        "prices": norm_prices(r("07_일별주가시총.csv", dtype={"일자": str, "종목코드": str})),
        "flows": norm_flows(r("10_종목별투자자순매수.csv", dtype={"일자": str, "종목코드": str})),
        "index_daily": norm_index(r("11_코스피200지수일별.csv", dtype=str)),
        "constituents": r("01_코스피200구성이력_자동.csv", dtype=str)[["기준일", "종목코드"]],
        "sectors": r("02_코스피200섹터_자동.csv", dtype=str)[["기준일", "종목코드", "섹터"]],
        "financials": norm_financials(r("06_팩터계정_wide.csv", dtype=str)),
        "archive_accounts": r("06_필요계정선택.csv", dtype=str).assign(year=lambda d: d["year"].astype("int64")),
        "archive_disclosures": r("09_전체공시목록.csv", dtype=str),
    }
    fred = []
    for p in sorted((a.macro / "fred_csv").glob("*.csv")):
        d = pd.read_csv(p, encoding="utf-8-sig", dtype=str)
        fred.append(pd.DataFrame({"series": p.stem, "date": d["date"], "value": pd.to_numeric(d["value"], errors="coerce")}))
    tables["fred"] = pd.concat(fred, ignore_index=True)
    ecos = []
    for s in pd.read_csv(a.macro / "ecos_csv" / "codebook_verified.csv", encoding="utf-8-sig")["series"]:
        d = pd.read_csv(a.macro / "ecos_csv" / f"raw_{s}.csv", encoding="utf-8-sig", dtype=str)
        ecos.append(pd.DataFrame({"series": s, "date": d.iloc[:, 0], "value": pd.to_numeric(d["value"])}))
    tables["ecos"] = pd.concat(ecos, ignore_index=True)
    tables["bonds"] = pd.read_csv(a.bonds, encoding="utf-8-sig")

    for name, df in tables.items():
        n, df = len(df), store.tidy(name, df)
        for y, g in df.groupby(df[store.DATASETS[name].date].astype(str).str[:4]):
            store.write(store.DATA / name / f"{y}.parquet", g.reset_index(drop=True))
        size = sum(p.stat().st_size for p in store.files(name))
        print(f"{name}: {n:,}행 → {len(df):,}행, {size / 1e6:.1f}MB")
    corp = r("04_DART고유번호.csv", dtype=str)[["stock_code", "corp_code", "corp_name"]].sort_values("stock_code")
    store.write(store.DATA / "corp_codes.parquet", corp.reset_index(drop=True))
    state = store.load_state()
    state.setdefault("dart", {"checked_through": "20261130", "pending": {}})
    store.save_state(state)


if __name__ == "__main__":
    main()
