"""방법론 v3 7단계: 그림자 운용 (매월 실행)

운영 가중치는 계속 1/8이다. 이 스크립트는 고정한 v3 모델의 가중치를 "기록만" 하고,
지난달 기록이 실현되면 1/8과 비교한다. 설정은 2016~2019 자료로 고른 뒤 바꾸지 않는다(v3 3.8).

자료 수집은 collect/daily.py가 맡는다. 이 스크립트는 collect/materialize.py가 만든 CSV만 읽는다.
  1) build_data.py · build_data_ext.py를 작업 폴더에 다시 계산, v3 패널 구성
  2) 월말 t의 가중치: 고정 LightGBM(v3) · B3 단순 모멘텀 · B2 과거 평균 · B0 1/8 → shadow_weights.csv에 추가
  3) 실현된 달 평가: 팩터 수준, 종목 수준(매력도 상위 20%, 상위−하위 20%, 비용 후) → shadow_realized.csv
  4) 운영 산출물: 1/8 종목·섹터 매력도 (operating/)
  5) 보고서: reports/shadow_YYYYMM.md, last_run.json

실행: python factor_model/monthly.py 가 부른다. 직접 실행: python factor_model/shadow/shadow_monthly.py --t YYYYMMDD
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FM = Path(__file__).resolve().parent.parent
REPO = FM.parent
SH = Path(os.getenv("SHADOW_HOME", REPO / "data" / "shadow"))            # 기록(커밋 대상). 시험 실행은 다른 폴더로
DATA = Path(os.getenv("STAT_BUILD_DIR", REPO / "build")) / "input"       # collect.materialize 출력
CSVD, MACROD, EXTRAD = DATA / "csv", DATA / "macro", DATA / "extra"
WORK, REP, OPER = DATA.parent / "output", SH / "reports", SH / "operating"
W_LOG, R_LOG = SH / "shadow_weights.csv", SH / "shadow_realized.csv"
KST = timezone(timedelta(hours=9))

SHADOW_START = os.getenv("SHADOW_START", "20261201")   # 첫 기록: 2026-12 월말 가중치(2027-01 보유분)
FROZEN = {"LGB": {"params": {"min_child_samples": 40, "n_estimators": 100}},
          "rule": ("softmax", 2.0, 0.25, 0.3), "decided_by": "train_v3.py 2016~2019 튜닝 (2026-12-22)"}
MODELS = ["LGB", "B3", "B2", "B0"]
NOTES: list[str] = []


def log(msg):
    print(f"[{datetime.now(KST):%H:%M:%S}] {msg}", flush=True)


def note(msg):
    NOTES.append(msg)
    log("NOTE " + msg)


def rcsv(p, **kw):
    return pd.read_csv(p, encoding="utf-8-sig", **kw)


def wcsv(df, p, **kw):
    tmp = Path(str(p) + ".tmp")
    df.to_csv(tmp, encoding="utf-8-sig", **kw)
    os.replace(tmp, p)


# ------------------------------------------------------------------ 1) 다시 계산
def rebuild():
    env = {**os.environ, "FM_CSV": str(CSVD), "FM_MACRO": str(MACROD), "FM_EXTRA": str(EXTRAD), "FM_OUT": str(WORK)}
    for script in ["build_data.py", "build_data_ext.py"]:
        log(f"{script} 실행")
        r = subprocess.run([sys.executable, str(FM / script)], cwd=FM, env=env, capture_output=True, text=True)
        (WORK / f"{script}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        if r.returncode:
            raise RuntimeError(f"{script} 실패: {r.stderr[-1500:]}")


def set_paths():
    os.environ.update({"FM_CSV": str(CSVD), "FM_MACRO": str(MACROD), "FM_EXTRA": str(EXTRAD), "FM_OUT": str(WORK)})
    sys.path.insert(0, str(FM))


# ------------------------------------------------------------------ 2~3) 기록과 평가
def freshness(t):
    """고정 모델 시장 입력 6개의 원자료 마지막 날짜."""
    bd = rcsv(EXTRAD / "krx_bond_yields.csv", parse_dates=["date"]).set_index("date")
    ix = rcsv(CSVD / "11_코스피200지수일별.csv", dtype=str)
    f = lambda n: rcsv(MACROD / "fred_csv" / f"{n}.csv", na_values=["."]).dropna()["date"].max()
    e = lambda n: rcsv(MACROD / "ecos_csv" / f"{n}.csv").dropna()["date"].max()
    src = {"k200_r60": ix["BAS_DD"].max(), "k200_vol60": ix["BAS_DD"].max(),
           "credit_lv": bd["회사채AA"].dropna().index.max().strftime("%Y%m%d"),
           "vix_lv": f("VIXCLS"), "usdkrw_t60": e("raw_usdkrw"),
           "sp_kr10_3_lv": min(e("raw_treasury_10yr"), e("raw_treasury_3yr"))}
    src = {k: str(v).replace("-", "")[:8] for k, v in src.items()}
    # 미국 자료는 하루 늦게 반영하므로 t 전 영업일까지 있으면 최신으로 본다
    stale = [k for k, v in src.items() if v < (pd.Timestamp(t) - pd.Timedelta(days=4)).strftime("%Y%m%d")]
    return src, stale


def run_models(t):
    import build_data as bd
    import train_v3 as v3
    from build_data import FACTORS
    meta = json.load(open(WORK / "data_meta.json"))
    if meta["ret3m_direction"] != -1:
        note("3개월 수익률 방향이 학습 때(-1, 반전)와 다르게 계산됨 → 고정값 -1 사용")
    cal, adj, cap, fx = bd.load_market()
    fv = pd.read_csv(WORK / "factor_values_monthly.csv", dtype={"code": str, "date": str})
    months = sorted(fv["date"].unique())
    if t not in months:
        raise RuntimeError(f"월말 {t} 팩터 값이 없음 (마지막 {months[-1]})")
    S = v3.factor_scores(fv, -1)
    P = v3.build(S, months, cal, adj, v3.stock_flows(fv, cal, cap))
    M = v3.market_state(months)
    P.to_csv(WORK / "v3_panel.csv", index=False, encoding="utf-8-sig")
    Y = P.pivot(index="date", columns="factor", values="y").reindex(months)[FACTORS]
    ts = [m for m in months if v3.EVAL_START <= m <= t]
    live = {}
    for kind in ["LGB", "B3", "B2"]:
        pr = v3.walk(kind, FROZEN["LGB"]["params"] if kind == "LGB" else None, P, M, months, ts)
        piv = pr.pivot(index="date", columns="factor", values="pred")
        avail = {m: [f for f in FACTORS if (pd.notna(Y.loc[m, f]) if m != t else pd.notna(piv.loc[m, f]))
                     and f in piv.columns and pd.notna(piv.loc[m, f])] for m in piv.index}
        W = v3.weight_path(piv, FROZEN["rule"], avail)
        live[kind] = (W.loc[t] if t in W.index else pd.Series(dtype=float), piv.loc[t] if t in piv.index else None)
    x_t = M.loc[t]
    return S, Y, months, live, x_t


def append_weights(t, live, x_t, src, stale):
    from build_data import FACTORS
    now = datetime.now(KST).isoformat(timespec="seconds")
    rows = []
    for kind in MODELS:
        if kind == "B0":
            w = pd.Series(1 / len(FACTORS), index=FACTORS); pred = None
        else:
            w, pred = live[kind]
        for f in FACTORS:
            rows.append({"date": t, "model": kind, "factor": f, "weight": w.get(f, np.nan),
                         "pred": (pred.get(f, np.nan) if pred is not None else np.nan), "run_at": now,
                         "stale_inputs": ";".join(stale)})
    new = pd.DataFrame(rows)
    if W_LOG.exists():
        old = rcsv(W_LOG, dtype={"date": str})
        if (old["date"] == t).any():
            log(f"{t} 가중치는 이미 기록됨 → 처음 기록 유지(덮어쓰지 않음)")
            return old
        new = pd.concat([old, new], ignore_index=True)
    wcsv(new, W_LOG, index=False)
    return new


def evaluate(S, Y, wlog):
    import train_v3 as v3
    import train_eval as te
    from build_data import FACTORS
    out, summ = [], {}
    for kind in MODELS:
        W = wlog[wlog["model"] == kind].pivot(index="date", columns="factor", values="weight").reindex(columns=FACTORS)
        done = [d for d in W.index if d in Y.index and Y.loc[d].notna().sum() >= 6]
        if not done:
            continue
        W = W.loc[done]
        fl = v3.factor_level(W, Y)
        sl = v3.stock_level(W, S)
        d = fl.merge(sl, on="date", how="left").assign(model=kind)
        out.append(d)
    if not out:
        return pd.DataFrame(), {}
    R = pd.concat(out, ignore_index=True)
    eq = R[R["model"] == "B0"].set_index("date")
    for kind in MODELS:
        g = R[R["model"] == kind].set_index("date")
        dtop = g["top_ex_net"] - eq["top_ex_net"].reindex(g.index)
        dls = g["ls_net"] - eq["ls_net"].reindex(g.index)
        summ[kind] = {"months": int(len(g)), "f_excess_net_mean": float(g["excess_net"].mean()),
                      "s_top_net_vs_eq_mean": float(dtop.mean()), "s_top_net_vs_eq_t": float(te.tstat(dtop)) if len(g) > 2 else None,
                      "s_ls_net_vs_eq_mean": float(dls.mean()),
                      "s_top_net_vs_eq_cum": float(dtop.sum())}
    wcsv(R, R_LOG, index=False)
    return R, summ


def operating(t):
    env = {**os.environ}
    r = subprocess.run([sys.executable, str(FM / "score_equal_weight.py"), t], cwd=FM, env=env, capture_output=True, text=True)
    if r.returncode:
        note("1/8 매력도 산출 실패: " + r.stderr[-500:])
        return None
    OPER.mkdir(exist_ok=True)
    for kind in ["stocks", "sectors"]:
        shutil.copy2(WORK / f"attractiveness_{kind}_{t}.csv", OPER / f"attractiveness_{kind}_{t}.csv")
    sec = rcsv(OPER / f"attractiveness_sectors_{t}.csv")
    st = rcsv(OPER / f"attractiveness_stocks_{t}.csv", dtype=str)
    return sec, st


def report(t, live, x_t, src, stale, R, summ, op):
    from build_data import FACTORS, FACTOR_KR
    REP.mkdir(exist_ok=True)
    L = []
    L.append(f"# 그림자 운용 {t[:4]}-{t[4:6]} (월말 {t})\n")
    L.append("운영 가중치: **1/8 유지**. 아래 모델 가중치는 기록만 하고 쓰지 않는다.\n")
    L.append("## 이번 달 가중치 (%)\n")
    L.append("| 팩터 | 고정 LightGBM | B3 단순 모멘텀 | B2 과거 평균 | 1/8 |\n| --- | --- | --- | --- | --- |")
    for f in FACTORS:
        vals = [live[k][0].get(f, np.nan) * 100 for k in ["LGB", "B3", "B2"]]
        L.append(f"| {FACTOR_KR[f]} | " + " | ".join("-" if pd.isna(v) else f"{v:.1f}" for v in vals) + " | 12.5 |")
    L.append("\n## 시장 입력 최신일\n")
    L.append("| 입력 | 값 | 원자료 마지막 날 |\n| --- | --- | --- |")
    for k, v in src.items():
        L.append(f"| {k} | {x_t.get(k, np.nan):.4g} | {v}{' ⚠️ 늦음' if k in stale else ''} |")
    L.append("\n## 실현 성과 (비용 후, 1/8 대비, %p/월)\n")
    if summ:
        L.append("| 모델 | 실현 개월 | 매력도 상위 20% 평균 | t | 누적 | 상위−하위 20% 평균 |\n| --- | --- | --- | --- | --- | --- |")
        for k in ["LGB", "B3", "B2"]:
            s = summ.get(k)
            if s:
                tt = "-" if s["s_top_net_vs_eq_t"] is None else f"{s['s_top_net_vs_eq_t']:.2f}"
                L.append(f"| {k} | {s['months']} | {s['s_top_net_vs_eq_mean']:+.3f} | {tt} | {s['s_top_net_vs_eq_cum']:+.3f} | {s['s_ls_net_vs_eq_mean']:+.3f} |")
        n = summ.get("LGB", {}).get("months", 0)
        L.append(f"\n판정: {n}개월 실현. 12개월 이상 쌓이기 전에는 판정하지 않는다(v3 3.8).")
    else:
        L.append("아직 실현된 달이 없다(첫 기록은 다음 달 실행 때 실현).")
    if op is not None:
        sec, st = op
        L.append("\n## 운영 산출물 (1/8)\n")
        L.append(f"`operating/attractiveness_stocks_{t}.csv`, `attractiveness_sectors_{t}.csv`")
    if NOTES:
        L.append("\n## 확인 사항\n")
        L += [f"- {n}" for n in NOTES]
    (REP / f"shadow_{t[:6]}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return REP / f"shadow_{t[:6]}.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", required=True, help="대상 월말 거래일 YYYYMMDD")
    t = ap.parse_args().t
    t0 = time.time()
    for d in (WORK, REP):
        d.mkdir(parents=True, exist_ok=True)
    for n in json.loads((DATA / "notes.json").read_text(encoding="utf-8")):
        note(n)
    log(f"대상 월말 t = {t}")
    rebuild()
    set_paths()
    S, Y, months, live, x_t = run_models(t)
    src, stale = freshness(t)
    if stale:
        note("시장 입력이 늦음: " + ", ".join(f"{k}({src[k]})" for k in stale))
    record = t >= SHADOW_START[:6] + "01"
    if record:
        wlog = append_weights(t, live, x_t, src, stale)
        R, summ = evaluate(S, Y, wlog)
    else:
        R, summ = pd.DataFrame(), {}
        note(f"그림자 운용 시작({SHADOW_START[:6]}) 전이라 가중치는 기록하지 않음")
    op = operating(t)
    if op is None:
        raise SystemExit("1/8 매력도 산출 실패: " + NOTES[-1])
    path = report(t, live, x_t, src, stale, R, summ, op)
    out = {"t": t, "recorded": record, "report": path.relative_to(SH).as_posix(), "notes": NOTES, "stale_inputs": stale,
           "weights": {k: {f: round(float(v), 4) for f, v in live[k][0].items()} for k in ["LGB", "B3", "B2"]},
           "summary": summ, "runtime_sec": round(time.time() - t0)}
    text = json.dumps(out, ensure_ascii=False, indent=1, default=str)
    (SH / "last_run.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
