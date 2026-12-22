"""임시: secrets.API_KEY 안에 어떤 이름이 들어 있는지 보고, 알아낸 키로 접속 점검을 돌린다. 값은 출력하지 않는다."""
import os
import re
import subprocess
import sys

KNOWN = ["DART_API_KEY", "KRX_API_KEY", "KRX_ID", "KRX_PW", "ECOS_API_KEY", "FRED_API_KEY"]
raw = os.getenv("API_KEY", "")
print("등록 여부:", bool(raw), "| 줄 수:", len(raw.strip().splitlines()))
found = {}
for line in raw.splitlines():
    m = re.match(r"\s*(?:export\s+|-\s*)?[\"']?([A-Za-z_ ]+?)[\"']?\s*[=:]\s*(.+)$", line)
    if m:
        name, v = m.group(1).strip().upper().replace(" ", "_"), m.group(2).strip().strip(",").strip().strip("\"'")
        print(f"::add-mask::{v}")
        hit = name if name in KNOWN else None
        print("  이름 있는 줄:", name if hit else "(코드가 쓰지 않는 이름)", "| 값 길이", len(v))
        if hit:
            found[hit] = v
    elif line.strip():
        print("  이름 없는 줄 | 길이", len(line.strip()))
print("찾은 이름:", sorted(found), "| 없는 이름:", [k for k in KNOWN[:5] if k not in found])
sys.stdout.flush()
if found:
    env = {k: v for k, v in os.environ.items() if k != "API_KEY"}
    subprocess.run([sys.executable, "-m", "collect.check"], env={**env, **found})
