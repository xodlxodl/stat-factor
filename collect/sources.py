"""외부 자료원 접속: KRX OpenAPI, KRX 정보데이터시스템(pykrx), DART, FRED, ECOS

HTTP 재시도·한도·키 처리는 기존 수집기(collect_factor_data_2016.Collector)를 그대로 쓴다.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import time
import types

import pandas as pd
import requests

from collect import collect_factor_data_2016 as cfd

SECRET_NAMES = ["DART_API_KEY", "KRX_API_KEY", "KRX_ID", "KRX_PW", "ECOS_API_KEY", "FRED_API_KEY"]
REQUIRED = SECRET_NAMES[:5]
KOSPI200 = "1028"
SECTOR_INDEX = {}        # 섹터지수 코드 → 이름. sector_indexes()가 채운다
INVESTORS = ["외국인", "기타외국인", "기관합계", "개인", "기타법인"]
BOND_KINDS = ["회사채AA", "국고채3년", "회사채BBB", "국고채1년", "CD", "국고채10년"]
FRED_SERIES = ["CPIAUCSL", "DCOILWTICO", "DFF", "DFII10", "DGS10", "DGS2", "DGS3", "DGS30", "INDPRO", "VIXCLS", "DEXKOUS"]
ECOS_SERIES = {       # 이름: (통계표, 항목, 주기)
    "treasury_3yr": ("817Y002", "010200000", "D"), "treasury_10yr": ("817Y002", "010210000", "D"),
    "treasury_30yr": ("817Y002", "010230000", "D"), "base_rate": ("722Y001", "0101000", "D"),
    "usdkrw": ("731Y001", "0000001", "D"), "esi": ("513Y001", "E1000", "M"),
}


def redact(e):
    """오류 문구에 인증키가 섞이면(요청 주소 등) 가린다. 로그와 state.json에 남기 때문이다."""
    msg = f"{type(e).__name__}: {e}" if isinstance(e, BaseException) else str(e)
    for n in SECRET_NAMES:
        v = (os.getenv(n) or "").strip()
        if len(v) >= 4:
            msg = msg.replace(v, "***")
    return msg[:300]


def retry(fn, tries=4, wait=5):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(wait * 2 ** i)


def collector(tmp):
    args = types.SimpleNamespace(include_optional=False, targets=None, refresh=False, xlsx=False, stage="daily", shard=None)
    return cfd.Collector(tmp, args)


# ------------------------------------------------------------------ KRX 정보데이터시스템 (pykrx)
_KRX = None


def pykrx():
    """pykrx는 import하면서 로그인한다. 로그인 응답이 가끔 깨져서 다시 시도하고, 로그인 ID 출력은 감춘다."""
    global _KRX
    if _KRX is None:
        if not (os.getenv("KRX_ID") and os.getenv("KRX_PW")):
            raise RuntimeError("KRX_ID/KRX_PW가 없음")

        def load():
            for m in [m for m in sys.modules if m == "pykrx" or m.startswith("pykrx.")]:
                del sys.modules[m]
            with contextlib.redirect_stdout(io.StringIO()):
                from pykrx import bond, stock
            return stock, bond
        _KRX = retry(load)
    return _KRX


def trading_days(start, end):
    """코스피200 지수가 나온 날 = 실제 거래일."""
    d = retry(lambda: pykrx()[0].get_index_ohlcv(start, end, KOSPI200))
    return [x.strftime("%Y%m%d") for x in d.index]


def index_members(index, day):
    def get():
        codes = list(pykrx()[0].get_index_portfolio_deposit_file(index, day))
        if not codes:
            raise RuntimeError(f"지수 {index} 구성종목이 비어 있음({day})")
        return [cfd.code6(c) for c in codes]
    time.sleep(cfd.PYKRX_INTERVAL_SECONDS)
    return retry(get)


def sector_indexes(day):
    """코스피200 섹터지수 11개의 코드와 이름."""
    if not SECTOR_INDEX:
        stock, _ = pykrx()
        for code in stock.get_index_ticker_list(day, market="KOSPI"):
            name = stock.get_index_ticker_name(code)
            compact = name.replace(" ", "")
            if compact.startswith("코스피200") and any(w in compact for w in cfd.KOSPI200_SECTOR_WORDS) \
                    and not re.search("레버리지|인버스|TR|동일가중|커버드|선물", compact):
                SECTOR_INDEX[code] = name
    if len(SECTOR_INDEX) != len(cfd.KOSPI200_SECTOR_WORDS):
        raise RuntimeError(f"섹터지수가 11개가 아님: {sorted(SECTOR_INDEX.values())}")
    return SECTOR_INDEX


# ------------------------------------------------------------------ WICS 업종 분류 (와이즈에프앤)
WICS_URL = "http://www.wiseindex.com/Index/GetIndexComponets"      # 사이트가 https를 지원하지 않는다. 키는 쓰지 않는다
WICS_MAJOR = {"G10": "에너지", "G15": "소재", "G20": "산업재", "G25": "경기관련소비재", "G30": "필수소비재",
              "G35": "건강관리", "G40": "금융", "G45": "IT", "G50": "커뮤니케이션서비스", "G55": "유틸리티"}
WICS_MIDDLE = ["G1010", "G1510", "G2010", "G2020", "G2030", "G2510", "G2520", "G2530", "G2550", "G2560", "G3010", "G3020",
               "G3030", "G3510", "G3520", "G4010", "G4020", "G4030", "G4040", "G4050", "G4510", "G4520", "G4530", "G4535",
               "G4540", "G5010", "G5020", "G5510"]


def wics_members(code, day):
    """분류 하나의 구성종목 행. 해당 종목이 없으면 빈 목록이다."""
    def get():
        r = requests.get(WICS_URL, params={"ceil_yn": 0, "dt": day, "sec_cd": code}, timeout=30)
        r.raise_for_status()
        return r.json().get("list") or []
    time.sleep(0.5)
    return retry(get)


def wics(day):
    """종목별 WICS 대분류·중분류."""
    rows = [{"기준일": day, "종목코드": cfd.code6(r["CMP_CD"]), "대분류": WICS_MAJOR[mid[:3]],
             "중분류코드": mid, "중분류": r["IDX_NM_KOR"].replace("WICS", "").strip()}
            for mid in WICS_MIDDLE for r in wics_members(mid, day)]
    if not rows:
        raise RuntimeError(f"WICS 구성종목이 비어 있음({day})")
    return pd.DataFrame(rows)


def flows_by_day(day, codes):
    """하루치 전 종목 투자자별 순매수(원). 종목별로 부르지 않아 하루 5번 호출로 끝난다."""
    parts = {}
    for inv in INVESTORS:
        time.sleep(cfd.PYKRX_INTERVAL_SECONDS)
        d = retry(lambda: pykrx()[0].get_market_net_purchases_of_equities_by_ticker(day, day, "KOSPI", inv))
        parts[inv] = d["순매수거래대금"] if len(d) else pd.Series(dtype="int64")
    t = pd.DataFrame(parts).reindex(sorted(codes)).dropna(how="all").fillna(0).astype("int64")
    if t.empty:
        raise RuntimeError(f"{day} 수급 응답이 비어 있음")
    # 투자자 전체의 순매수 합은 0이다. 어긋나면 일부 응답이 빠진 것이므로 저장하지 않는다.
    bad = t.sum(axis=1).abs() > 1000
    if bad.any():
        raise RuntimeError(f"{day} 수급 합계가 0이 아닌 종목 {int(bad.sum())}개")
    return pd.DataFrame({"일자": day, "종목코드": t.index, "외국인순매수금액": (t["외국인"] + t["기타외국인"]).values,
                         "기관순매수금액": t["기관합계"].values, "개인순매수금액": t["개인"].values,
                         "기타법인순매수금액": t["기타법인"].values})


def flows_by_stock(code, start, end):
    """새로 편입된 종목의 과거 수급 (종목 하나, 기간 전체)."""
    time.sleep(cfd.PYKRX_INTERVAL_SECONDS)
    d = retry(lambda: pykrx()[0].get_market_trading_value_by_date(start, end, code))
    if d is None or d.empty:
        return pd.DataFrame()
    return pd.DataFrame({"일자": d.index.strftime("%Y%m%d"), "종목코드": code, "외국인순매수금액": d["외국인합계"].values,
                         "기관순매수금액": d["기관합계"].values, "개인순매수금액": d["개인"].values,
                         "기타법인순매수금액": d["기타법인"].values})


def bond_yields(kind, start, end):
    time.sleep(cfd.PYKRX_INTERVAL_SECONDS)
    d = pykrx()[1].get_otc_treasury_yields(start, end, kind)
    s = d["수익률"] if len(d) else pd.Series(dtype=float)
    s.index = pd.to_datetime(s.index).strftime("%Y-%m-%d")
    return s


# ------------------------------------------------------------------ KRX OpenAPI
def krx_rows(c, endpoint, day):
    return json.loads(c.request("krx", endpoint, {"basDd": day})[0])["OutBlock_1"]


def prices_by_day(c, day, codes):
    """하루치 주가. 아직 올라오지 않은 날(당일 등)은 None."""
    rows = krx_rows(c, "stk_bydd_trd", day)
    if not rows:
        return None
    out = [{"일자": day, "종목코드": r["ISU_CD"], "종목명": r["ISU_NM"], "원종가": cfd.amount(r["TDD_CLSPRC"]),
            "대비": cfd.amount(r["CMPPREVDD_PRC"]), "등락률": cfd.amount(r["FLUC_RT"]),
            "상장주식수": cfd.amount(r["LIST_SHRS"]), "시가총액": cfd.amount(r["MKTCAP"]),
            "거래량": cfd.amount(r["ACC_TRDVOL"]), "거래대금": cfd.amount(r["ACC_TRDVAL"])}
           for r in rows if r["ISU_CD"] in codes]
    return pd.DataFrame(out)


def index_by_day(c, day):
    rows = [r for r in krx_rows(c, "idx/kospi_dd_trd", day) if "200" in r.get("IDX_NM", "")]
    if not any(r["IDX_NM"] == "코스피 200" for r in rows):
        raise RuntimeError(f"{day} 코스피 200 지수가 응답에 없음")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ FRED, ECOS
def fred(series, start):
    """키 없이 받는 CSV 주소를 먼저 쓰고, 실패하면 FRED_API_KEY가 있을 때만 공식 API로 받는다."""
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series, "cosd": start}, timeout=60)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text), dtype=str)
        d.columns = ["date", "value"]
    except Exception:
        key = (os.getenv("FRED_API_KEY") or "").strip()
        if not key:
            raise
        r = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=60, params={
            "series_id": series, "observation_start": start, "api_key": key, "file_type": "json"})
        r.raise_for_status()
        d = pd.DataFrame(r.json()["observations"])[["date", "value"]]
    return pd.DataFrame({"series": series, "date": d["date"], "value": pd.to_numeric(d["value"], errors="coerce")})


def ecos(series, start, end):
    """start, end는 YYYY-MM-DD. 월간 자료의 날짜는 YYYY-MM."""
    table, item, cycle = ECOS_SERIES[series]
    s, e = (x.replace("-", "")[:6 if cycle == "M" else 8] for x in (start, end))
    r = requests.get(f"https://ecos.bok.or.kr/api/StatisticSearch/{os.environ['ECOS_API_KEY'].strip()}/json/kr/1/10000/"
                     f"{table}/{cycle}/{s}/{e}/{item}", timeout=60)
    r.raise_for_status()
    js = r.json()
    if "StatisticSearch" not in js:
        code = js.get("RESULT", {}).get("CODE", "")
        if code == "INFO-200":          # 해당 구간에 자료 없음
            return pd.DataFrame()
        raise RuntimeError("ECOS 응답 코드 " + code)
    rows = js["StatisticSearch"]["row"]
    dates = ["-".join(filter(None, (x["TIME"][:4], x["TIME"][4:6], x["TIME"][6:]))) for x in rows]
    return pd.DataFrame({"series": series, "date": dates, "value": [float(x["DATA_VALUE"]) for x in rows]})
