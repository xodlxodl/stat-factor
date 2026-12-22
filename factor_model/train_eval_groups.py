"""입력 묶음 선택 실험 (v3_groups)

1. 묶음 고르기 (2016~2019 안에서만): LightGBM 통합(고정 설정 min_child 80, 나무 100)으로
   2018-01~2019-12 내부 워크포워드 R²(과거 평균 대비)를 기준으로 전진 선택. 더 좋아지지 않으면 멈춤.
2. 고른 묶음으로 하이퍼파라미터·τ 재튜닝(같은 격자) 후 2020-02~ 평가, 무작위 확인, 롱숏 견고성.
3. 참고: 8개 묶음 전부 넣은 모델도 같은 방식으로 평가 (선택 없이 "최대한 많은 데이터").
실행: python train_eval_groups.py   (build_data_groups.py 출력 필요)
"""
import json
import time

import numpy as np
import pandas as pd

import train_eval as te
import train_eval_ext as tx            # walk_forward 교체 포함
from build_data_groups import GROUPS_FACTOR, GROUPS_SHARED
from train_eval import FACTORS, OUT

SEL_PARAMS = dict(min_child_samples=80, n_estimators=100)


def load_groups():
    sh = pd.read_csv(OUT / "groups_shared_monthly.csv", header=[0, 1], index_col=0, encoding="utf-8-sig")
    sh.index = sh.index.astype(str)
    gf = pd.read_csv(OUT / "groups_factor_monthly.csv", dtype={"date": str}, encoding="utf-8-sig")
    return sh, gf


def make_inputs(groups, sh, gf, target="y_top_avg"):
    s = [g for g in groups if g in GROUPS_SHARED]
    f = [g for g in groups if g in GROUPS_FACTOR]
    shared = None
    if s:
        shared = pd.concat([sh[g] for g in s], axis=1)
    sub = gf[gf["target"] == target]
    cols = [c for c in sub.columns if c.split("|")[0] in f]
    fmd = {fac: g.set_index("date")[cols] for fac, g in sub.groupby("factor")}
    return tx.Inputs(shared, fmd)


def tune_r2(groups, sh, gf, Y, months, b2, t_tune):
    X = make_inputs(groups, sh, gf)
    pr, _ = tx.walk_forward("LGB_POOL", SEL_PARAMS, Y, X, months, t_tune)
    m = pr.merge(b2, on=["date", "factor"], suffixes=("", "_b2"))
    yv = m.apply(lambda r: Y.loc[r["date"], r["factor"]], axis=1)
    return 1 - ((yv - m["pred"]) ** 2).sum() / ((yv - m["pred_b2"]) ** 2).sum()


def evaluate_set(name, groups, sh, gf, Y, Yls, months, t_eval, lv, log):
    X = make_inputs(groups, sh, gf)
    tl = []
    best = te.tune(Y, X, months, tl)
    log += [dict(r, inputs=name) for r in tl]
    preds, evs, summ = te.run_eval(Y, X, months, best, t_eval, f"{name} · 기본", kinds=("B2", "EN", "LGB_POOL"))
    rng = np.random.default_rng(42)
    Ys = Y.copy(); idx = Y.dropna(how="all").index
    Ys.loc[idx] = Y.loc[rng.permutation(idx)].values
    _, _, ss = te.run_eval(Ys, X, months, best, t_eval, f"{name} · 무작위 확인", kinds=("B2", "EN", "LGB_POOL"))
    _, _, sl = te.run_eval(Yls, make_inputs(groups, sh, gf, "y_long_short"), months, best, t_eval,
                           f"{name} · 견고성(롱숏)", kinds=("B2", "EN", "LGB_POOL"))
    reg = te.regime_table(evs, lv, Y); reg.insert(0, "inputs", name)
    for k, ev in evs.items():
        ev.to_csv(OUT / f"grp_eval_monthly_{name}_{k.replace('+1/8복귀', '_fallback')}.csv", index=False, encoding="utf-8-sig")
    # 마지막 시점 SHAP 묶음 상위 3
    t_now = months[-1]
    _, ex = tx.walk_forward("LGB_POOL", best["LGB_POOL"]["params"], Y, X, months, [t_now], need_shap_last=True)
    sh_now = ex.get(t_now)
    colgrp = {}
    for g in groups:
        if g in GROUPS_SHARED:
            colgrp |= {c: g for c in sh[g].columns}
        else:
            colgrp |= {c: g for c in gf.columns if c.startswith(g + "|")}
    top3 = {}
    if isinstance(sh_now, pd.DataFrame):
        sg = sh_now.drop(columns=["fid"]).T.groupby(lambda c: colgrp.get(c, "기타")).sum().T
        top3 = {f: sg.loc[f].abs().sort_values(ascending=False).head(3).round(4).to_dict() for f in FACTORS}
    meta = {"groups": groups, "best": {k: {"params": v["params"], "tau": v["tau"], "tune_r2": v.get("tune_r2")}
                                       for k, v in best.items()}, "shap_top3_groups_now": top3}
    return pd.concat([summ, ss, sl]), reg, meta


def main():
    t0 = time.time()
    sh, gf = load_groups()
    Y, _, months = te.load("y_top_avg")
    Yls, _, _ = te.load("y_long_short")
    last_y = Y.dropna(how="all").index.max()
    t_eval = [m for m in months if te.EVAL_START <= m <= last_y]
    t_tune = [m for m in months if te.TUNE_START <= m <= te.TUNE_END]
    lv = pd.read_csv(OUT / "macro_levels_monthly.csv", dtype={"Unnamed: 0": str}).rename(
        columns={"Unnamed: 0": "date"}).set_index("date")
    b2, _ = tx.walk_forward("B2", None, Y, None, months, t_tune)

    # 1) 전진 선택 (2016~2019만)
    all_groups = GROUPS_SHARED + GROUPS_FACTOR
    sel, cur, steps = [], -np.inf, []
    while True:
        cand = [(tune_r2(sel + [g], sh, gf, Y, months, b2, t_tune), g) for g in all_groups if g not in sel]
        for r2, g in cand:
            steps.append({"step": len(sel) + 1, "base": "+".join(sel) or "(없음)", "add": g, "tune_r2": r2})
        if not cand:
            break
        r2, g = max(cand)
        if r2 <= cur + 1e-4:
            break
        sel.append(g); cur = r2
        print("select", g, round(r2, 4), round(time.time() - t0))
    pd.DataFrame(steps).to_csv(OUT / "grp_selection_log.csv", index=False, encoding="utf-8-sig")
    r2_all = tune_r2(all_groups, sh, gf, Y, months, b2, t_tune)
    print("selected", sel, round(cur, 4), "| all groups tune r2", round(r2_all, 4))

    # 2) 평가
    log = []
    s1, r1, m1 = evaluate_set("selected", sel, sh, gf, Y, Yls, months, t_eval, lv, log)
    s2, r2_, m2 = evaluate_set("all_groups", all_groups, sh, gf, Y, Yls, months, t_eval, lv, log)
    summ = pd.concat([s1, s2], ignore_index=True)
    summ.to_csv(OUT / "grp_eval_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat([r1, r2_]).to_csv(OUT / "grp_eval_by_regime.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log).to_csv(OUT / "grp_tuning_log.csv", index=False, encoding="utf-8-sig")
    meta = {"selected": m1, "all_groups": m2, "selection_tune_r2": cur, "all_groups_tune_r2": r2_all,
            "selection_attempts": len(steps), "runtime_sec": round(time.time() - t0)}
    json.dump(meta, open(OUT / "grp_train_meta.json", "w"), ensure_ascii=False, indent=1, default=str)
    cols = ["set", "model", "rank_ic", "rank_ic_t", "ic_vs_b2", "ic_vs_b2_t", "oos_r2_vs_b2",
            "excess_vs_eq_pct_m", "excess_t", "excess_net_pct_m", "excess_net_t", "turnover_m", "fallback_share"]
    print(summ[cols].round(3).to_string())
    print(pd.DataFrame(steps).round(4).to_string())
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
