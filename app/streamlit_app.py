"""종목 매력도 카드 조회 앱

저장소에 커밋된 data/publish의 JSON과 PNG만 보여 준다. 수집도 계산도 하지 않는다.
실행: streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import streamlit as st

PUB = Path(__file__).resolve().parent.parent / "data" / "publish"

st.set_page_config(page_title="코스피200 종목 매력도", page_icon="📊", layout="wide")


@st.cache_data
def load(path, mtime):       # 파일이 바뀌면 mtime도 바뀌어 새로 읽는다
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read(name):
    p = PUB / name
    return load(str(p), p.stat().st_mtime) if p.exists() else None


def stock_view(index):
    stocks = index["stocks"]
    by_code = {s["code"]: s for s in stocks}
    query = st.text_input("종목 코드 또는 이름", value=st.query_params.get("code", "005930"), max_chars=30,
                          placeholder="예: 005930, 삼성전자").strip()
    if not query:
        st.info("종목 코드 6자리나 이름을 입력하세요.")
        return
    if query in by_code:
        hits = [by_code[query]]
    else:
        q = query.upper().replace(" ", "")
        hits = [s for s in stocks if q in s["name"].upper().replace(" ", "") or s["code"].startswith(q)]
    if not hits:
        st.warning(f"'{query}'에 맞는 종목이 없습니다. {index['date_display']} 기준 코스피200 종목만 조회할 수 있습니다.")
        return
    pick = hits[0]
    if len(hits) > 1:
        pick = st.selectbox(f"{len(hits)}개 종목이 맞습니다", hits, format_func=lambda s: f"{s['name']} ({s['code']})")
    d = read(f"stocks/{pick['code']}.json")
    card = PUB / "cards" / f"{pick['code']}.png"
    if d is None or not card.exists():
        st.error("이 종목의 카드 파일이 저장소에 없습니다. Actions의 최근 실행 결과를 확인하세요.")
        return

    left, right = st.columns([5, 6], gap="large")
    with left:
        st.image(str(card), width="stretch")
    with right:
        st.subheader(f"{d['name']} ({d['code']})")
        st.caption(f"{d['sector']} · 종가 {d['close_display']} · 시가총액 {d['mktcap_display']} · {d['date_display']} 기준")
        a, b = st.columns(2)
        a.metric("종합 매력도", d["score_display"])
        b.metric("순위", f"{d['rank_all']}위" if d["rank_all"] else "-")
        st.write(d["rank_all_display"] + (f", {d['rank_sector_display']}" if d["rank_sector_display"] else ""))
        st.write(d["strength_text"])
        st.write(d["weakness_text"])
        st.dataframe([{"팩터": f["label"], "점수": f["score"], "값": f["value_display"]} for f in d["factors"]],
                     hide_index=True, width="stretch",
                     column_config={"점수": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
        st.download_button("카드 이미지 내려받기 (PNG)", card.read_bytes(), file_name=f"{d['name']}_{d['code']}_{index['date']}.png",
                           mime="image/png", type="primary")


def sector_view(index):
    left, right = st.columns([5, 6], gap="large")
    card = PUB / index["sector_card"]
    with left:
        st.image(str(card), width="stretch")
    with right:
        st.dataframe([{"순위": s["rank"], "섹터": s["name"], "점수": s["score"], "종목 수": s["n"], "상위 3종목": s["top3"]}
                      for s in index["sectors"]], hide_index=True, width="stretch")
        st.download_button("섹터 카드 내려받기 (PNG)", card.read_bytes(), file_name=f"섹터_{index['date']}.png", mime="image/png")


def main():
    st.title("코스피200 종목 매력도")
    index = read("index.json")
    if index is None:
        st.info("아직 만들어진 자료가 없습니다. GitHub Actions의 daily 워크플로가 월간 계산을 끝내면 여기에 나타납니다.")
        return
    st.caption(f"{index['date_display']} 기준 · {index['weights']} · 같은 섹터 안에서 비교한 점수이며 투자 권유가 아닙니다.")
    tab1, tab2, tab3 = st.tabs(["종목 조회", "섹터 순위", "전체 순위"])
    with tab1:
        stock_view(index)
    with tab2:
        sector_view(index)
    with tab3:
        st.dataframe([{"순위": s["rank_all"], "코드": s["code"], "종목": s["name"], "섹터": s["sector"], "점수": s["score"],
                       "섹터 내 순위": s["rank_sector"]} for s in index["stocks"]], hide_index=True, width="stretch", height=600)


main()
