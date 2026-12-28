"""네트워크 없이 도는 검사: 저장소 병합 규칙, 수정종가, 월간 실행 조건, 이어받기, 앱 화면"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "factor_model")]

from collect import collect_factor_data_2016 as cfd  # noqa: E402
from collect import daily, materialize, sources, store  # noqa: E402
import monthly  # noqa: E402


def prices(days, codes=("000001", "000002"), close=100):
    return pd.DataFrame([{"일자": d, "종목코드": c, "종목명": c, "원종가": close, "대비": 0.0, "등락률": 0.0, "상장주식수": 1,
                          "시가총액": 1, "거래량": 1, "거래대금": 1} for d in days for c in codes])


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.write(tmp_path / "prices" / "2026.parquet", store.tidy("prices", prices(["20261127", "20261130"])))
    store.upsert("constituents", pd.DataFrame({"기준일": "20261130", "종목코드": ["000001", "000002"]}))
    return tmp_path


def names(name="prices"):
    return [p.name for p in store.files(name)]


def test_new_month_goes_to_month_file_and_is_deduped(data):
    store.upsert("prices", prices(["20261201"]))
    store.upsert("prices", prices(["20261201", "20261202"], close=200))      # 겹치는 날은 새 값
    assert names() == ["2026.parquet", "2026-12.parquet"]
    df = store.read("prices")
    assert len(df) == 8 and (df.loc[df["일자"] == "20261201", "원종가"] == 200).all()
    assert store.last_date("prices") == "20261202"


def test_backfill_of_closed_month_updates_year_file(data):
    store.upsert("prices", prices(["20261127"], codes=("000003",)))
    assert names() == ["2026.parquet"] and len(store.read("prices")) == 5


def test_compact_merges_finished_months_only(data):
    store.upsert("prices", prices(["20261230", "20270104"]))
    before = store.read("prices")
    store.compact("202612")
    assert names() == ["2026.parquet", "2027-01.parquet"]
    pd.testing.assert_frame_equal(before, store.read("prices"))


def test_unchanged_upsert_does_not_rewrite(data):
    assert store.upsert("prices", prices(["20261130"])) == []


def test_state_not_rewritten_without_changes(data):
    assert store.save_state({"errors": []}) is True
    assert store.save_state(store.load_state()) is False


def test_adjusted_close_matches_original_collector():
    rows = [("20160104", 10000, 0, 0.0), ("20160105", 10100, 100, 1.0), ("20160106", 5100, 50, 0.99),   # 1:2 분할
            ("20160107", 0, 0, 0.0), ("20160108", 4590, 510, -10.0), ("20160111", 4600, None, 0.22)]
    df = pd.DataFrame(rows, columns=["일자", "원종가", "대비", "등락률"]).assign(종목코드="000001")
    rec = [{**r, "대비": None if pd.isna(r["대비"]) else r["대비"], "수정종가": None} for r in df.to_dict("records")]
    want = [r["수정종가"] for r in cfd.adjust_prices(rec)]
    got = materialize.adjusted_close(df)
    assert [None if pd.isna(x) else x for x in got] == want


def test_price_collection_stops_at_gap_and_resumes(data, monkeypatch):
    cal = ["20261201", "20261202", "20261203", "20261204"]
    monkeypatch.setattr(sources, "trading_days", lambda s, e: [d for d in cal if s <= d <= e])
    monkeypatch.setattr(sources, "index_by_day", lambda c, d: pd.DataFrame(
        [{"BAS_DD": d, "IDX_CLSS": "KOSPI", "IDX_NM": "코스피 200", **{k: "1" for k in daily.migrate.INDEX_NUM}}]))
    many = tuple(f"{i:06d}" for i in range(200))
    down = {"20261202"}

    def by_day(c, d, codes):
        if d in down:
            raise RuntimeError("KRX HTTP 500")
        return None if d == "20261204" else prices([d], many)
    monkeypatch.setattr(sources, "prices_by_day", by_day)
    state = {}
    with pytest.raises(RuntimeError):
        daily.update_prices(None, state, "20261204")
    assert store.last_date("prices") == "20261201"            # 12/3만 들어와 12/2가 비는 일이 없다
    assert state["prices_complete_through"] == "20261201"
    down.clear()
    daily.update_prices(None, state, "20261204")               # 당일(12/4)은 아직 안 올라와도 정상
    assert store.last_date("prices") == "20261203" and state["prices_complete_through"] == "20261203"


def test_monthly_runs_once_and_only_when_month_is_complete(data):
    store.upsert("flows", pd.DataFrame([{"일자": "20261130", "종목코드": "000001", "외국인순매수금액": 0}]))
    s = {"prices_complete_through": "20261129"}
    assert monthly.due(s, "20261201")[0] is None
    s["prices_complete_through"] = "20261130"
    assert monthly.due(s, "20261201")[0] == "20261130"
    s["errors"] = ["ECOS: 실패"]
    assert monthly.due(s, "20261201")[0] is None and monthly.due(s, "20261208")[0] == "20261130"
    s["monthly"] = {"last_month": "202611"}
    assert monthly.due(s, "20261208")[0] is None and monthly.due(s, "20261208", force=True)[0] == "20261130"


def test_first_reports_skips_corrections():
    base = {"stock_code": "005930", "corp_code": "1", "rcept_dt": "20261114"}
    f = [{**base, "report_nm": "[기재정정]분기보고서 (2026.09)", "rcept_no": "1"},
         {**base, "report_nm": "분기보고서 (2026.09)", "rcept_no": "2"}]
    assert daily.first_reports(f, {"005930"})["005930/2026Q3"]["rcept_no"] == "2"


def test_redact_hides_keys(monkeypatch):
    monkeypatch.setenv("ECOS_API_KEY", "SECRETKEY123")
    assert "SECRETKEY123" not in sources.redact(RuntimeError("https://x/SECRETKEY123/json"))


def test_no_hardcoded_keys_in_repo():
    for p in list(REPO.glob("collect/*.py")) + list(REPO.glob("factor_model/**/*.py")) + list(REPO.glob("app/*.py")):
        found = re.findall(r"[\"']([A-Za-z0-9+/=%]{32,})[\"']", p.read_text(encoding="utf-8"))
        assert not [x for x in found if re.search(r"\d", x)], p


def test_app_page():
    import json
    from streamlit.testing.v1 import AppTest
    for query, expected in [("028050", "028050"), ("</script>", "")]:      # 모르는 코드는 화면에 넣지 않는다
        at = AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=30)
        at.query_params["code"] = query
        at.run()
        assert not at.exception
        html = at.get("iframe")[0].proto.srcdoc
        data = json.loads(re.search(r'id="data">(.*?)</script>', html, re.S).group(1))
        assert data["code"] == expected
    assert len(data["stocks"]) == len(data["index"]["stocks"]) >= 190
    for s in data["stocks"]:
        assert [f["key"] for f in s["factors"]] == list(data["index"]["factor_guide"])
        assert (REPO / "app" / "static" / s["card"]).exists()              # 내려받기 버튼이 가리키는 파일


def test_badge():
    sys.path.insert(0, str(REPO / "factor_model"))
    from publish import badge
    inf, nan = float("inf"), float("nan")
    assert badge("roe", 0.12, 0.1, True)[0] and not badge("roe", 0.12, 0.1, False)[0]
    assert badge("ep", 0.10, 0.05, False)[:2] == (True, "섹터 대비 저평가")
    assert badge("ep", -0.1, 0.05, False)[1] == "적자" and badge("ep", 0.1, -0.01, False) is None
    assert badge("netdebt_ebitda", inf, 1, False)[1] == "영업적자" and badge("netdebt_ebitda", 2, 1, False) is None
    assert badge("vol60", 0.03, 0.02, False) is None and badge("roe", nan, 0.1, False) is None


def test_wics_assign():
    import wics
    table = wics.load()
    assert set(table["대분류"]) == set(wics.MAJORS) and not table.index.duplicated().any()
    assert set(wics.NEAREST.values()) <= set(wics.MAJORS)
    major, middle, missing = wics.assign(pd.Series(["005930", "999999"]), pd.Series(["코스피 200 정보기술", "코스피 200 건설"]))
    assert list(major) == ["IT", "산업재"] and list(middle) == ["반도체와반도체장비", wics.UNKNOWN] and missing == ["999999"]


def test_published_sectors_match_stocks():
    import json
    index = json.loads((REPO / "data" / "publish" / "index.json").read_text(encoding="utf-8"))
    import wics
    assert {s["name"] for s in index["sectors"]} <= set(wics.MAJORS)
    for sec in index["sectors"]:
        for m in sec["industries"]:
            assert m["n"] == sum(s["sector"] == sec["name"] and s["industry"] == m["name"] for s in index["stocks"])
