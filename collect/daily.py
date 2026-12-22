"""매일 증분 수집: 자료별 마지막 날짜 다음 날부터 마지막 거래일까지만 받아 data/에 붙인다.

실행: python -m collect.daily
- 거래일은 코스피200 지수가 실제로 나온 날로 판단하므로 휴장일은 자동으로 건너뛴다.
- KRX OpenAPI는 당일 자료를 다음 날 올린다. 그래서 저녁 6시 실행은 보통 전 거래일까지 채운다.
- 중간에 실패하면 실패한 날 앞까지만 저장하고 멈춘다. 다음 실행이 그날부터 이어받아 빈 날이 생기지 않는다.
- 한 자료가 실패해도 나머지는 계속 받는다. 실패가 있으면 종료 코드 1(저장된 자료는 그대로 커밋).
"""
from __future__ import annotations

import bisect
import os
import re
import sys
import tempfile
from datetime import timedelta

import pandas as pd

from collect import collect_factor_data_2016 as cfd
from collect import migrate, sources, store

REPORT_RE = re.compile(r"(분기보고서|반기보고서|사업보고서)\s*\((\d{4})\.\s*0?(\d{1,2})\)")
BACKFILL_DAYS = 200        # 새 편입 종목: 60일 변동성·3개월 수익률에 필요한 과거 (달력일)
PENDING_DAYS = 60          # 공시는 됐는데 재무 API에 안 올라온 보고서를 기다리는 기간


def log(msg):
    print(f"[{store.now():%H:%M:%S}] {msg}", flush=True)


def plus(day, n=1):
    return (pd.Timestamp(day) + timedelta(days=n)).strftime("%Y%m%d")


def universe():
    """한 번이라도 코스피200에 들었던 종목. 빠진 종목도 계속 받아야 다시 편입될 때 빈 구간이 없다."""
    return set(store.read("constituents")["종목코드"])


# ------------------------------------------------------------------ 1) 주가·지수
def update_prices(c, state, today):
    last = store.last_date("prices")
    yesterday = plus(today, -1)
    days = [d for d in sources.trading_days(plus(last), today) if d > last] if last < today else []
    codes, px, ix, missing, err = universe(), [], [], None, None
    for d in days:
        try:
            p = sources.prices_by_day(c, d, codes)
            if p is None:
                missing = d
                break
            if len(p) < 150:
                raise RuntimeError(f"{d} 대상 종목 주가가 {len(p)}개뿐임")
            i = sources.index_by_day(c, d)
        except Exception as e:
            missing, err = d, e
            break
        px.append(p)
        ix.append(i)
    if px:
        store.upsert("index_daily", migrate.norm_index(pd.concat(ix)))
        store.upsert("prices", migrate.norm_prices(pd.concat(px)))
    # 이 날짜까지는 빠진 거래일이 없다는 표시. 월간 계산이 월말 자료가 다 찼는지 볼 때 쓴다.
    state["prices_complete_through"] = plus(missing, -1) if missing and missing <= yesterday else yesterday
    log(f"주가·지수: +{len(px)}거래일" + (f", {missing}은 아직 없음" if missing else ""))
    if err:
        raise err
    late = [d for d in days if missing and missing <= d <= yesterday]
    if len(late) >= 3:
        raise RuntimeError(f"KRX 주가가 {len(late)}거래일째 올라오지 않음({late[0]}~)")


# ------------------------------------------------------------------ 2) 수급
def update_flows(today):
    last = store.last_date("flows")
    days = [d for d in store.calendar(since=last[:4]) if d > last]
    codes, got = universe(), []
    try:
        for d in days:
            got.append(sources.flows_by_day(d, codes))
    finally:
        if got:
            store.upsert("flows", migrate.norm_flows(pd.concat(got)))
        log(f"수급: +{len(got)}거래일")


# ------------------------------------------------------------------ 3) 월말 구성종목·섹터
def update_constituents(c, state):
    """끝난 달만. 월말은 실제 마지막 거래일(주가가 있는 날)을 쓴다."""
    last = store.last_date("constituents")
    cal = store.calendar(since=last[:4])
    done = state.get("prices_complete_through", "")
    ends = pd.date_range(pd.Timestamp(last) + pd.offsets.MonthBegin(1), pd.Timestamp(done or last), freq="ME")
    for me in ends:
        ym = me.strftime("%Y%m")
        day = max(d for d in cal if d[:6] == ym)
        codes = sources.index_members(sources.KOSPI200, day)
        if not 198 <= len(codes) <= 205:
            raise RuntimeError(f"{day} 코스피200 구성종목이 {len(codes)}개")
        sec = [{"기준일": day, "종목코드": x, "섹터": name}
               for idx, name in sources.sector_indexes(day).items() for x in sources.index_members(idx, day)]
        if len({r["종목코드"] for r in sec} & set(codes)) < 0.95 * len(codes):
            raise RuntimeError(f"{day} 섹터가 붙은 종목이 95% 미만")
        new = sorted(set(codes) - universe())
        if new:
            backfill(c, new, cal[-1])        # 실패하면 구성종목도 저장하지 않고 다음 실행에서 다시 한다
        store.upsert("sectors", pd.DataFrame(sec))
        store.upsert("constituents", pd.DataFrame({"기준일": day, "종목코드": codes}))
        log(f"구성종목 {day}: {len(codes)}개, 처음 편입 {len(new)}개")


def backfill(c, codes, through):
    """처음 편입된 종목의 과거 주가·수급·재무."""
    start = plus(through, -BACKFILL_DAYS)
    days = [d for d in store.calendar(since=start[:4]) if start <= d <= through]
    log(f"새 종목 {codes}: {days[0]}~{days[-1]} 주가·수급·재무를 채움")
    px = [sources.prices_by_day(c, d, set(codes)) for d in days]
    fl = [sources.flows_by_stock(x, days[0], days[-1]) for x in codes]
    store.upsert("prices", migrate.norm_prices(pd.concat([p for p in px if p is not None and len(p)])))
    fl = [f for f in fl if len(f)]
    if fl:
        store.upsert("flows", migrate.norm_flows(pd.concat(fl)))
    corp = corp_codes(c, codes)
    end, todo = store.now().strftime("%Y%m%d"), {}
    for x in codes:
        if x in corp:
            todo.update(first_reports(list_filings(c, plus(end, -1150), end, corp[x]), {x}))
    fetch_financials(c, todo)


def corp_codes(c, need):
    p = store.DATA / "corp_codes.parquet"
    df = pd.read_parquet(p)
    if set(need) - set(df["stock_code"]):
        import io
        import xml.etree.ElementTree as ET
        import zipfile
        with zipfile.ZipFile(io.BytesIO(c.request("dart", "corpCode.xml", binary=True)[0])) as z:
            root = ET.fromstring(z.read(z.namelist()[0]))
        rows = [{k: (e.findtext(k) or "").strip() for k in ("stock_code", "corp_code", "corp_name")} for e in root.findall("list")]
        new = pd.DataFrame([r for r in rows if r["stock_code"]])
        df = pd.concat([df, new]).drop_duplicates("stock_code", keep="last").sort_values("stock_code").reset_index(drop=True)
        store.write(p, df)
    return dict(zip(df["stock_code"], df["corp_code"]))


# ------------------------------------------------------------------ 4) DART 재무
def list_filings(c, start, end, corp=None):
    """정기공시 목록. 회사를 지정하지 않으면 3개월까지만 조회되므로 85일씩 나눈다."""
    out, s, step = [], start, 3000 if corp else 85
    while s <= end:
        e = min(plus(s, step), end)
        page = 1
        while True:
            params = {"bgn_de": s, "end_de": e, "pblntf_ty": "A", "last_reprt_at": "N", "page_count": 100, "page_no": page}
            params.update({"corp_code": corp} if corp else {"corp_cls": "Y"})
            data, _ = c.dart_json("list.json", params)
            out += data.get("list", []) if data.get("status") == "000" else []
            if page >= int(data.get("total_page") or 1):
                break
            page += 1
        s = plus(e)
    return out


def first_reports(filings, codes):
    """종목·분기별 최초 보고서(정정·첨부 제외) → {'005930/2026Q3': {...}}"""
    out = {}
    for d in filings:
        m = REPORT_RE.search(d.get("report_nm", ""))
        if not m or re.search("정정|첨부", d["report_nm"]) or d.get("stock_code") not in codes:
            continue
        year, month = int(m.group(2)), int(m.group(3))
        if month not in (3, 6, 9, 12):
            continue
        k = f"{d['stock_code']}/{year}Q{month // 3}"
        if k not in out or d["rcept_no"] < out[k]["rcept_no"]:
            out[k] = {x: d[x] for x in ("corp_code", "rcept_no", "rcept_dt")}
    return out


def fetch_financials(c, todo):
    """todo의 재무제표를 받아 저장하고, 아직 못 받은 것(대기)을 돌려준다."""
    cal = store.calendar(since=min([v["rcept_dt"] for v in todo.values()], default="2026")[:4])
    rep = dict(cfd.REPORTS)
    selected, wait, err = [], {}, None
    for k, d in sorted(todo.items()):
        stock, y, q = k[:6], int(k[7:11]), int(k[12])
        if err or d["rcept_dt"] >= cal[-1]:       # 공시 다음 거래일이 아직 없다 → 다음 실행에서
            wait[k] = d
            continue
        try:
            for fs in ("CFS", "OFS"):
                data, _ = c.dart_json("fnlttSinglAcntAll.json", {"corp_code": d["corp_code"], "bsns_year": str(y),
                                                               "reprt_code": rep[q], "fs_div": fs})
                if data.get("status") == "000":
                    break
        except Exception as e:
            wait[k], err = d, e
            continue
        rows = data.get("list") or []
        got = str(rows[0].get("rcept_no", ""))[:8] if rows else ""
        pos = bisect.bisect_right(cal, got)
        if not rows or pos >= len(cal):
            wait[k] = d
            continue
        meta = {"stock_code": stock, "year": y, "quarter": q, "fs_div": fs, "first_rcept_no": d["rcept_no"],
                "pit_status": "", "api_rcept_dt": got, "available_date": cal[pos]}
        selected += cfd.choose_accounts([{**r, **meta} for r in rows])[1]
    n = 0
    if selected:
        c.tables = {"06_필요계정선택": cfd.frame(selected)}
        c.build_factor_accounts()
        wide = migrate.norm_financials(c.tables["06_팩터계정_wide"])
        store.upsert("financials", wide)
        n = len(wide)
    log(f"재무: +{n} 종목·분기, 대기 {len(wait)}")
    return wait, err


def update_dart(c, state, today):
    st = state.setdefault("dart", {"checked_through": "20261130", "pending": {}})
    have = {f"{a}/{b}Q{q}" for a, b, q in store.read("financials")[["stock_code", "year", "quarter"]].itertuples(index=False)}
    new = first_reports(list_filings(c, plus(st["checked_through"], -7), today), universe())
    todo = {k: v for k, v in {**new, **st["pending"]}.items() if k not in have}
    old = [k for k, v in todo.items() if v["rcept_dt"] < plus(today, -PENDING_DAYS)]
    for k in old:
        log(f"재무 {k}: 공시 후 {PENDING_DAYS}일이 지나도 API에 없어 포기")
        del todo[k]
    wait, err = fetch_financials(c, todo) if todo else ({}, None)
    st["pending"], st["checked_through"] = wait, today
    if err:
        raise err


# ------------------------------------------------------------------ 5) 채권·거시
def update_bonds(today):
    df, yesterday = store.read("bonds"), plus(today, -1)
    first = "국고채10년" not in df.columns       # ECOS 국고채 10년 대체용. 처음 한 번 2026년분을 채운다
    last = df["date"].max().replace("-", "")
    jobs = {k: plus(last) for k in sources.BOND_KINDS}
    if first:
        jobs["국고채10년"] = "20260101"
    cols = {k: sources.bond_yields(k, s, yesterday) for k, s in jobs.items() if s <= yesterday}
    new = pd.DataFrame(cols).astype(float)
    if first and len(new):                      # 기존 행의 다른 열을 지우지 않게 합친다
        new = new.combine_first(df[df["date"].isin(new.index)].set_index("date"))
    new = new.dropna(how="all")
    if len(new):
        store.upsert("bonds", new.rename_axis("date").reset_index())
    log(f"채권: {len(new)}일")


def update_fred(state):
    old, bad = store.read("fred"), []
    last = old.groupby("series")["date"].max()
    got = []
    for s in sources.FRED_SERIES:
        # 물가·산업생산은 나중에 수정되므로 최근 120일은 다시 받는다
        start = (pd.Timestamp(last[s]) - timedelta(days=120)).strftime("%Y-%m-%d") if s in last else "2006-01-01"
        try:
            got.append(sources.retry(lambda: sources.fred(s, start), tries=3))
        except Exception as e:
            bad.append(f"{s}({sources.redact(e)[:80]})")
    if got:
        store.upsert("fred", pd.concat(got, ignore_index=True))
    log(f"FRED: {len(got)}/{len(sources.FRED_SERIES)}개 시계열")
    if bad:
        raise RuntimeError("FRED 실패: " + ", ".join(bad))


def update_ecos(today):
    last = store.read("ecos").groupby("series")["date"].max()
    end, got, bad = pd.Timestamp(today).strftime("%Y-%m-%d"), [], []
    for s in sources.ECOS_SERIES:
        start = (pd.Timestamp(last[s]) - timedelta(days=100 if s == "esi" else 30)).strftime("%Y-%m-%d")
        try:
            got.append(sources.retry(lambda: sources.ecos(s, start, end), tries=3))
        except Exception as e:
            bad.append(f"{s}({sources.redact(e)[:80]})")
    got = [g for g in got if len(g)]
    if got:
        store.upsert("ecos", pd.concat(got, ignore_index=True))
    log(f"ECOS: {len(got)}/{len(sources.ECOS_SERIES)}개 시계열")
    if bad:
        raise RuntimeError("ECOS 실패: " + ", ".join(bad))


# ------------------------------------------------------------------ 실행
def run():
    missing = [k for k in sources.REQUIRED if not (os.getenv(k) or "").strip()]
    state = store.load_state()
    today = store.now().strftime("%Y%m%d")
    errors = [f"인증키 없음: {', '.join(missing)} (저장소 Settings > Secrets and variables > Actions에 등록)"] if missing else []
    with tempfile.TemporaryDirectory() as tmp:
        c = sources.collector(tmp)
        steps = [("주가·지수", ["KRX_API_KEY", "KRX_ID", "KRX_PW"], lambda: update_prices(c, state, today)),
                 ("수급", ["KRX_ID", "KRX_PW"], lambda: update_flows(today)),
                 ("구성종목", ["KRX_API_KEY", "KRX_ID", "KRX_PW", "DART_API_KEY"], lambda: update_constituents(c, state)),
                 ("재무", ["DART_API_KEY"], lambda: update_dart(c, state, today)),
                 ("채권", ["KRX_ID", "KRX_PW"], lambda: update_bonds(today)),
                 ("FRED", [], lambda: update_fred(state)),
                 ("ECOS", ["ECOS_API_KEY"], lambda: update_ecos(today))]
        for name, keys, fn in steps:
            if set(keys) & set(missing):
                continue
            try:
                fn()
            except Exception as e:
                errors.append(f"{name}: {sources.redact(e)}")
                log("오류 " + errors[-1])
    state["errors"] = errors
    changed = store.save_state(state)
    log(f"끝: 자료 {'갱신' if changed else '변화 없음'}, 오류 {len(errors)}건")
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        lines = ["### 증분 수집", "| 자료 | 마지막 날짜 |", "| --- | --- |"]
        lines += [f"| {k} | {v['last']} |" for k, v in store.load_state()["datasets"].items() if not k.startswith("archive")]
        lines += [""] + [f"- ⚠️ {e}" for e in errors]
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(run())
