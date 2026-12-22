"""접속 점검: 이 컴퓨터(러너)에서 각 자료원에 접속되고 키가 유효한지 확인만 한다. 자료는 저장하지 않는다.

실행: python -m collect.check
"""
import os
import sys
import tempfile
from datetime import timedelta

from collect import sources, store


LENGTH = {"DART_API_KEY": 40, "KRX_API_KEY": 40, "ECOS_API_KEY": 20}      # 정상 키의 글자 수


def key_shape(name):
    """값은 보이지 않고, 흔한 등록 실수(다른 키, 따옴표, 공백)만 알려 준다."""
    v = (os.getenv(name) or "").strip()
    if not v:
        return "없음"
    if name in LENGTH and len(v) != LENGTH[name]:
        return f"형식이 다름: {len(v)}자 (정상 {LENGTH[name]}자)"
    if name in LENGTH and not v.isalnum():
        return "형식이 다름: 영문·숫자가 아닌 글자가 섞임"
    same = [k for k in sources.SECRET_NAMES if k != name and (os.getenv(k) or "").strip() == v]
    if same:
        return f"{same[0]}와 같은 값이 들어 있음"
    return "OK 등록됨"


def main():
    end = store.now()
    d = lambda n: (end - timedelta(days=n)).strftime("%Y%m%d")
    iso = lambda n: (end - timedelta(days=n)).strftime("%Y-%m-%d")
    results = [("인증키 " + k, key_shape(k)) for k in sources.REQUIRED]
    with tempfile.TemporaryDirectory() as tmp:
        c = sources.collector(tmp)
        tests = {
            "KRX 로그인(pykrx)": lambda: f"최근 거래일 {sources.trading_days(d(14), d(0))[-1]}",
            "KRX OpenAPI": lambda: f"{max(len(sources.krx_rows(c, 'stk_bydd_trd', d(n))) for n in range(1, 5))}종목",
            "DART": lambda: "응답 코드 " + c.dart_json("list.json", {"bgn_de": d(7), "end_de": d(0), "page_count": 10})[0]["status"],
            "FRED": lambda: f"{len(sources.fred('DGS10', iso(30)))}행",
            "ECOS": lambda: f"{len(sources.ecos('usdkrw', iso(30), iso(0)))}행",
        }
        for name, fn in tests.items():
            try:
                results.append((name, "OK " + fn()))
            except Exception as e:
                results.append((name, "실패 " + sources.redact(e)))
    for r in results:
        print(f"{r[0]}: {r[1]}")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("### 접속 점검\n| 항목 | 결과 |\n| --- | --- |\n" + "".join(f"| {a} | {b} |\n" for a, b in results))
    return 0 if all(r[1].startswith("OK") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
