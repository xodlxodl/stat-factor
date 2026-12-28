import json, requests
from collect import sources, store
r = requests.get("http://www.wiseindex.com/robots.txt", timeout=20); print("robots", r.status_code, r.text[:300].replace("\n", " | "))
day = "20261130"
a = requests.get(sources.WICS_URL, params={"ceil_yn": 0, "dt": day, "sec_cd": "G10"}, timeout=30).json()
print({k: (v if not isinstance(v, list) else v[:2]) for k, v in a.items()})
major = {}
for m in sources.WICS_MAJOR:
    L = sources.wics_members(m, day); print(m, {x["SEC_NM_KOR"] for x in L}, len(L)); major.update({x["CMP_CD"]: m for x in L})
d = sources.wics(day)
print(d.groupby(["중분류코드", "대분류", "중분류"]).size().to_string())
print("major-only", len(set(major) - set(d["종목코드"])), "dup", d["종목코드"].duplicated().sum())
c = store.read("constituents"); c = c[c["기준일"] == day]["종목코드"]
k = d[d["종목코드"].isin(c)]
print("missing", sorted(set(c) - set(d["종목코드"])))
for (a_, b), g in k.groupby(["중분류코드", "중분류"]): print("K200", a_, b, ",".join(g["종목코드"]))
