"""종목 매력도 카드 조회 앱

저장소에 커밋된 data/publish의 JSON만 보여 준다. 수집도 계산도 하지 않는다.
화면과 내려받는 카드 이미지는 page.html이 그린다. 글꼴(fonts/)은 화면에 끼워 넣어 어디서나 똑같이 보인다.
실행: streamlit run app/streamlit_app.py
"""
import base64
import json
import re
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
PUB = APP.parent / "data" / "publish"
FRAME = """<style>
[data-testid="stHeader"]{display:none}
[data-testid="stMainBlockContainer"]{padding:0;max-width:none}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]{gap:0}
/* 검색창 고정과 분석 창은 iframe 안에서 스크롤해야 하므로 창 전체에 고정한다 */
iframe{position:fixed;inset:0;width:100%!important;height:100%!important}
</style>"""

st.set_page_config(page_title="코스피 200 STAT Factor Model", page_icon="📊", layout="wide")


@st.cache_data
def load(mtime):             # 자료가 바뀌면 index.json의 mtime도 바뀌어 새로 읽는다
    index = json.loads((PUB / "index.json").read_text(encoding="utf-8"))
    stocks = [json.loads((PUB / "stocks" / f"{s['code']}.json").read_text(encoding="utf-8")) for s in index["stocks"]]
    return index, stocks


@st.cache_data
def template(mtime):         # 글꼴 파일 주소를 파일 내용으로 바꾼 page.html
    inline = lambda m: "url(data:font/woff2;base64," + base64.b64encode((APP / m[1]).read_bytes()).decode() + ")"
    return re.sub(r"url\((fonts/[\w-]+\.woff2)\)", inline, (APP / "page.html").read_text(encoding="utf-8"))


def page(code):
    index, stocks = load((PUB / "index.json").stat().st_mtime)
    code = code if code in {s["code"] for s in stocks} else ""      # 주소로 들어온 값은 아는 코드일 때만 쓴다
    data = json.dumps({"index": index, "stocks": stocks, "code": code}, ensure_ascii=False, separators=(",", ":"))
    return template((APP / "page.html").stat().st_mtime).replace("__DATA__", data.replace("<", "\\u003c"))


def main():
    if not (PUB / "index.json").exists():
        st.info("아직 만들어진 자료가 없습니다. GitHub Actions의 daily 워크플로가 월간 계산을 끝내면 여기에 나타납니다.")
        return
    st.html(FRAME)
    st.iframe(page(st.query_params.get("code", "")), height=1, alt="코스피 200 STAT Factor Model")


main()
