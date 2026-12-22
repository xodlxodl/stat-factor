"""접속 점검: 이 컴퓨터(러너)에서 각 자료원에 접속되고 키가 유효한지 확인만 한다. 자료는 저장하지 않는다.

실행: python -m collect.check
"""
import os
import sys
import tempfile
from datetime import timedelta

from collect import sources, store


def main():
    end = store.now()
    d = lambda n: (end - timedelta(days=n)).strftime("%Y%m%d")
    iso = lambda n: (end - timedelta(days=n)).strftime("%Y-%m-%d")
    results = [("인증키 " + k, "OK" if (os.getenv(k) or "").strip() else "없음") for k in sources.REQUIRED]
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
