"""매월 첫 실행: 지난달 월말 기준 1/8 매력도, v3 그림자 기록, 앱용 JSON, 카드뉴스 PNG

실행: python factor_model/monthly.py [--force]
매일 불러도 된다. 지난달 계산이 끝났거나 월말 자료가 아직 다 차지 않았으면 아무것도 하지 않는다.
실패하면 끝난 것으로 적지 않으므로 다음 날 실행이 다시 시도한다. 운영 가중치는 1/8로 고정이다.
"""
import argparse
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

FM = Path(__file__).resolve().parent
sys.path[:0] = [str(FM.parent), str(FM)]

from collect import materialize, store  # noqa: E402
from publish import publish  # noqa: E402


RETRY_UNTIL = "07"      # 그림자 기록은 처음 값을 고치지 않으므로, 월초 수집 오류는 며칠 기다렸다가 계산한다


def due(state, today, force=False):
    """(계산할 달의 월말 거래일, 이유). 할 일이 없으면 (None, 이유)."""
    month_end = pd.Timestamp(today).replace(day=1) - timedelta(days=1)
    ym = month_end.strftime("%Y%m")
    if state.get("monthly", {}).get("last_month", "") >= ym and not force:
        return None, f"{ym} 계산은 이미 끝남"
    if state.get("prices_complete_through", "") < month_end.strftime("%Y%m%d"):
        return None, f"{ym} 월말 주가가 아직 다 차지 않음"
    days = store.read("constituents", since=ym[:4])["기준일"]
    days = days[days.str[:6] == ym]
    if days.empty:
        raise SystemExit(f"{ym} 월말 구성종목이 없음(수집 실패). 다음 실행에서 다시 시도")
    t = days.max()
    if store.last_date("flows") < t:
        raise SystemExit(f"{t} 수급이 없음(수집 실패). 다음 실행에서 다시 시도")
    if state.get("errors") and today[6:] <= RETRY_UNTIL and not force:
        return None, f"이번 수집에 오류가 있어 미룸({RETRY_UNTIL}일까지는 다시 시도, 이후에는 있는 자료로 계산)"
    return t, "계산 대상"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 끝난 달도 다시 계산")
    a = ap.parse_args()
    state = store.load_state()
    t, why = due(state, store.now().strftime("%Y%m%d"), a.force)
    print(f"월간 계산: {why}" + (f" ({t})" if t else ""), flush=True)
    if not t:
        return
    src = materialize.materialize()
    home = Path(os.getenv("SHADOW_HOME", store.DATA / "shadow"))
    env = {**os.environ, "SHADOW_HOME": str(home), "STAT_BUILD_DIR": str(materialize.BUILD)}
    subprocess.run([sys.executable, str(FM / "shadow" / "shadow_monthly.py"), "--t", t], check=True, env=env)
    publish(t, home / "operating", src / "csv" / "07_일별주가시총.csv", store.DATA / "publish")
    print("월 파일 합치기:", store.compact(t[:6]) or "없음")
    state["monthly"] = {"last_month": t[:6], "t": t, "done_at": store.now().isoformat(timespec="seconds")}
    store.save_state(state)


if __name__ == "__main__":
    main()
