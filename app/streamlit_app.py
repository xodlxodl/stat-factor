"""종목 매력도 카드 조회 앱

저장소에 커밋된 data/publish의 JSON과 PNG만 보여 준다. 수집도 계산도 하지 않는다.
화면은 page.html이 그리고, 카드 PNG는 static(data/publish 링크)에서 바로 내려받는다.
실행: streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
PUB = APP.parent / "data" / "publish"
FRAME = """<style>
[data-testid="stHeader"]{display:none}
[data-testid="stMainBlockContainer"]{padding:0;max-width:none}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]{gap:0}
iframe{display:block}
</style>"""

st.set_page_config(page_title="코스피 200 STAT Factor Model", page_icon="📊", layout="wide")


@st.cache_data
def load(mtime):             # 자료가 바뀌면 index.json의 mtime도 바뀌어 새로 읽는다
    index = json.loads((PUB / "index.json").read_text(encoding="utf-8"))
    stocks = [json.loads((PUB / "stocks" / f"{s['code']}.json").read_text(encoding="utf-8")) for s in index["stocks"]]
    return index, stocks


def page(code):
    index, stocks = load((PUB / "index.json").stat().st_mtime)
    code = code if code in {s["code"] for s in stocks} else ""      # 주소로 들어온 값은 아는 코드일 때만 쓴다
    data = json.dumps({"index": index, "stocks": stocks, "code": code}, ensure_ascii=False, separators=(",", ":"))
    return (APP / "page.html").read_text(encoding="utf-8").replace("__DATA__", data.replace("<", "\\u003c"))


def main():
    if not (PUB / "index.json").exists():
        st.info("아직 만들어진 자료가 없습니다. GitHub Actions의 daily 워크플로가 월간 계산을 끝내면 여기에 나타납니다.")
        return
    st.html(FRAME)
    st.iframe(page(st.query_params.get("code", "")), height="content", alt="코스피 200 STAT Factor Model")


main()
