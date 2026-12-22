"""임시: secrets.API_KEY가 어느 기관 키인지 형식을 보고 그 기관에만 물어본다. 값은 출력하지 않는다."""
import os
import re
from datetime import datetime, timedelta

import requests

k = os.getenv("API_KEY", "")
s = k.strip()
d = lambda n: (datetime.now() - timedelta(days=n)).strftime("%Y%m%d")
print("등록 여부:", bool(k), "| 길이:", len(s), "| 줄바꿈·공백·따옴표·등호 포함:", bool(re.search(r"[\s\"'=]", s)))


def ask(name, fn):
    try:
        print(name, "→", fn())
    except Exception as e:
        print(name, "→ 접속 실패", type(e).__name__)


if re.fullmatch(r"[0-9A-Za-z]{40}", s):
    ask("DART", lambda: requests.get("https://opendart.fss.or.kr/api/list.json", timeout=30, params={
        "crtfc_key": s, "bgn_de": d(5), "end_de": d(0), "page_count": 1}).json().get("status"))
    ask("KRX OpenAPI", lambda: requests.get("https://data-dbg.krx.co.kr/svc/apis/sto/stk_bydd_trd", timeout=30,
        headers={"AUTH_KEY": s}, params={"basDd": d(4)}).status_code)
elif re.fullmatch(r"[0-9A-Z]{20}", s):
    ask("ECOS", lambda: list(requests.get(f"https://ecos.bok.or.kr/api/KeyStatisticList/{s}/json/kr/1/1", timeout=30).json()))
elif re.fullmatch(r"[0-9a-z]{32}", s):
    ask("FRED", lambda: requests.get("https://api.stlouisfed.org/fred/series", timeout=30, params={
        "series_id": "DGS10", "api_key": s, "file_type": "json"}).status_code)
elif s:
    print("DART(40자), KRX(40자), ECOS(대문자·숫자 20자), FRED(32자) 어느 형식과도 다름 → 여러 값이 섞였거나 다른 키")
