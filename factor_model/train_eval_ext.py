"""입력 보완 실험 (v2_ext): train_eval.py와 같은 정답·검증·채택 규칙, 입력만 다름

입력 세트 (미리 정한 2종):
  ext      = 시장 지표 45열 + 코스피200 3열 + 신용스프레드 3열 + 자기 팩터 모멘텀 3열(fm1·fm3·fm12)
  mom_only = 자기 팩터 모멘텀 3열만
하이퍼파라미터·τ는 입력 세트마다 2016~2019 안에서 다시 고름 (격자는 train_eval.py와 같음).
실행: python train_eval_ext.py   (build_data.py, build_data_ext.py 출력 필요)
"""
import json
import time

import numpy as np
import pandas as pd

import train_eval as te
from train_eval import FACTORS, OUT

FM_COLS = ["fm1", "fm3", "fm12"]


class Inputs:
    """팩터별 입력 = 공통 시장 입력 + 그 팩터의 모멘텀."""
    def __init__(self, shared: pd.DataFrame | None, fm: dict):
        self.shared, self.fm = shared, fm

    def for_factor(self, f, idx):
        parts = [self.fm[f].reindex(idx)]
        if self.shared is not None:
            parts.insert(0, self.shared.reindex(idx))
        return pd.concat(parts, axis=1)


def fit_predict(kind, params, X: Inputs, tr_idx, Ytr, t, need_shap=False):
    pred, expl = {}, {}
    if kind == "B2":
        return Ytr.mean(), expl
    if kind in ("EN", "LGB_PF"):
        for f in FACTORS:
            m = Ytr[f].notna()
            if m.sum() < 12:
                continue
            Xtr = X.for_factor(f, Ytr.index[m])
            xt = X.for_factor(f, [t])
            if kind == "EN":
                mdl = te.en_model(*params).fit(Xtr.values, Ytr.loc[m, f].values)
                pred[f] = float(mdl.predict(xt.values)[0])
                expl[f] = dict(zip(Xtr.columns, np.round(mdl[-1].coef_[: Xtr.shape[1]], 4)))
            else:
                ps = [te.lgb.LGBMRegressor(**te.LGB_BASE, **params, random_state=s).fit(Xtr, Ytr.loc[m, f]).predict(xt)[0]
                      for s in te.SEEDS]
                pred[f] = float(np.mean(ps))
        return pd.Series(pred), expl
    if kind == "LGB_POOL":
        xs, ys, fs = [], [], []
        for f in FACTORS:
            yf = Ytr[f].dropna()
            xs.append(X.for_factor(f, yf.index)); ys.append(yf.values); fs += [f] * len(yf)
        Xl = pd.concat(xs, ignore_index=True)
        long = pd.DataFrame({"y": np.concatenate(ys)})
        Xl["fid"] = pd.Categorical(fs, categories=FACTORS)
        Xp = pd.concat([X.for_factor(f, [t]) for f in FACTORS], ignore_index=True)
        Xp["fid"] = pd.Categorical(FACTORS, categories=FACTORS)
        ps, contrib = [], []
        for s in te.SEEDS:
            mdl = te.lgb.LGBMRegressor(**te.LGB_BASE, **params, random_state=s).fit(Xl, long["y"])
            ps.append(mdl.predict(Xp))
            if need_shap:
                contrib.append(mdl.predict(Xp, pred_contrib=True)[:, :-1])
        if need_shap:
            expl = pd.DataFrame(np.mean(contrib, axis=0), index=FACTORS, columns=list(Xl.columns))
        return pd.Series(np.mean(ps, axis=0), index=FACTORS), expl
    raise ValueError(kind)


def walk_forward(kind, params, Y, X, months, t_list, need_shap_last=False):
    rows, extra = [], {}
    for t in t_list:
        k = months.index(t)
        Ytr = Y.loc[months[: k - 1]].dropna(how="all")
        if len(Ytr) < 12:
            continue
        p, e = fit_predict(kind, params, X, Ytr.index, Ytr, t, need_shap=need_shap_last and t == t_list[-1])
        avail = Y.loc[t].dropna().index if Y.loc[t].notna().any() else p.index
        p = p.reindex([f for f in FACTORS if f in avail and f in p.index])
        rows += [{"date": t, "factor": f, "pred": v} for f, v in p.items()]
        extra[t] = e
    return pd.DataFrame(rows), extra


te.walk_forward = walk_forward       # tune / run_eval 이 이 함수를 쓰도록 교체


def group_of(c):
    if c in FM_COLS:
        return "팩터 모멘텀(시장 지표 아님)"
    if c.startswith("k200_"):
        return "코스피200"
    if c.startswith("credit_"):
        return "신용스프레드"
    return te.group_of(c)


def make_inputs(target, which):
    fm = pd.read_csv(OUT / "factor_momentum_monthly.csv", dtype={"date": str})
    fm = fm[fm["target"] == target]
    fmd = {f: g.set_index("date")[FM_COLS] for f, g in fm.groupby("factor")}
    shared = None
    if which == "ext":
        shared = pd.read_csv(OUT / "macro_features_ext_monthly.csv", dtype={"date": str}).set_index("date")
    return Inputs(shared, fmd)


def main():
    t0 = time.time()
    Y, _, months = te.load("y_top_avg")
    Yls, _, _ = te.load("y_long_short")
    last_y = Y.dropna(how="all").index.max()
    t_eval = [m for m in months if te.EVAL_START <= m <= last_y]
    lv = pd.read_csv(OUT / "macro_levels_monthly.csv", dtype={"Unnamed: 0": str}).rename(
        columns={"Unnamed: 0": "date"}).set_index("date")
    summaries, regimes, metas, logs = [], [], {}, []
    for which in ["ext", "mom_only"]:
        X = make_inputs("y_top_avg", which)
        log = []
        best = te.tune(Y, X, months, log)
        logs += [dict(r, inputs=which) for r in log]
        print(which, {k: (v["params"], v["tau"]) for k, v in best.items()}, round(time.time() - t0))
        preds, evs, summ = te.run_eval(Y, X, months, best, t_eval, f"{which} · 기본(상위30%-평균)")
        rng = np.random.default_rng(42)
        Ys = Y.copy(); idx = Y.dropna(how="all").index
        Ys.loc[idx] = Y.loc[rng.permutation(idx)].values
        _, _, ss = te.run_eval(Ys, X, months, best, t_eval, f"{which} · 무작위 확인", kinds=("B2", "EN", "LGB_POOL"))
        Xls = make_inputs("y_long_short", which)
        _, _, sl = te.run_eval(Yls, Xls, months, best, t_eval, f"{which} · 견고성(롱숏)", kinds=("B2", "EN", "LGB_POOL"))
        summaries += [summ, ss, sl]
        reg = te.regime_table(evs, lv, Y); reg.insert(0, "inputs", which); regimes.append(reg)
        for name, ev in evs.items():
            ev.to_csv(OUT / f"ext_eval_monthly_{which}_{name.replace('+1/8복귀', '_fallback')}.csv",
                      index=False, encoding="utf-8-sig")
        # 마지막 시점 설명: EN 계수, LGB 통합 SHAP 묶음 상위 3
        t_now = months[-1]
        _, en_ex = walk_forward("EN", best["EN"]["params"], Y, X, months, [t_now])
        _, lg_ex = walk_forward("LGB_POOL", best["LGB_POOL"]["params"], Y, X, months, [t_now], need_shap_last=True)
        en_nz = {f: {c: v for c, v in d.items() if v != 0} for f, d in en_ex.get(t_now, {}).items()}
        top3 = {}
        sh = lg_ex.get(t_now)
        if isinstance(sh, pd.DataFrame):
            sg = sh.drop(columns=["fid"]).T.groupby(group_of).sum().T
            top3 = {f: sg.loc[f].abs().sort_values(ascending=False).head(3).round(4).to_dict() for f in FACTORS}
        metas[which] = {"best": {k: {"params": v["params"], "tau": v["tau"], "tune_r2": v.get("tune_r2")} for k, v in best.items()},
                        "en_nonzero_coefs_now": en_nz, "lgb_pool_shap_top3_now": top3}
    allsum = pd.concat(summaries, ignore_index=True)
    allsum.to_csv(OUT / "ext_eval_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(regimes).to_csv(OUT / "ext_eval_by_regime.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(OUT / "ext_tuning_log.csv", index=False, encoding="utf-8-sig")
    metas["runtime_sec"] = round(time.time() - t0)
    json.dump(metas, open(OUT / "ext_train_meta.json", "w"), ensure_ascii=False, indent=1, default=str)
    cols = ["set", "model", "rank_ic", "rank_ic_t", "ic_vs_b2", "ic_vs_b2_t", "oos_r2_vs_b2",
            "excess_vs_eq_pct_m", "excess_t", "excess_net_pct_m", "excess_net_t", "turnover_m", "fallback_share"]
    print(allsum[cols].round(3).to_string())
    print(json.dumps(metas, ensure_ascii=False, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
