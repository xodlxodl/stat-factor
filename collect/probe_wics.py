import requests, time
from collect import sources
for u, p in [(sources.WICS_URL, {"ceil_yn": 0, "dt": "20261130", "sec_cd": "G10"}), ("http://www.wiseindex.com/", None)]:
    for i in range(2):
        try:
            r = requests.get(u, params=p, timeout=30); print("RES", u, r.status_code, len(r.content), r.text[:300].replace("\n", " "))
            break
        except Exception as e:
            print("RES", u, type(e).__name__, str(e)[:150]); time.sleep(8)
