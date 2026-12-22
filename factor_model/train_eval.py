"""동적 팩터 가중치 모델 - 학습·평가 단계 (5~6)

- 시간순 확장 창, 예측 달 직전 1개월 비움 (학습 ~t-2월 | t-1월 비움 | t월 예측)
- 하이퍼파라미터·τ는 2016~2019 안에서만 정함 (내부 워크포워드 2018-01~2019-12)
- 평가: 2020-02 ~ 정답이 있는 마지막 달
- 모델: B0 1/8 · B2 과거 평균 · B1 Elastic Net(팩터별, 주 기준) · LightGBM 통합(비교) · LightGBM 팩터별(참고)
실행: python train_eval.py   (build_data.py 출력 필요)
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT = Path(__import__("os").getenv("FM_OUT", ROOT.parent / "build" / "output"))
FACTORS = ["roe", "op_growth", "ep", "netdebt_ebitda", "vol60", "ret3m", "foreign20", "ocf_assets"]
TUNE_START, TUNE_END = "20180101", "20191231"
EVAL_START = "20200201"
SEEDS = [0, 1, 2, 3, 4]
W_MIN, W_MAX = 0.05, 0.40
COST = 0.2      # 편도 0.2% (가중치 변경분 기준 근사)
EN_GRID = [(a, r) for a in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0] for r in [0.1, 0.5, 0.9]]
LGB_BASE = dict(max_depth=2, num_leaves=4, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8,
                subsample_freq=1, reg_lambda=10.0, objective="huber", alpha=1.0, verbose=-1, n_jobs=4)
LGB_GRID = [dict(min_child_samples=m, n_estimators=n) for m in [40, 80] for n in [100, 300]]
LGB_PER_FACTOR = dict(min_child_samples=12, n_estimators=100)
TAU_GRID = [0.5, 1.0, 2.0]
GROUPS = {"ktb3": "국내 금리", "ktb10": "국내 금리", "base": "국내 금리", "sp_kr10_3": "국내 금리",
          "ust2": "미국 금리", "ust10": "미국 금리", "dff": "미국 금리", "sp_us10_2": "미국 금리",
          "tips10": "실질금리", "sp_krus10": "한미 금리차", "sp_policy": "한미 금리차", "usdkrw": "환율",
          "vix": "위험(VIX)", "wti": "원자재", "esi": "경기·물가", "cpi": "경기·물가", "ip": "경기·물가"}


def group_of(col):
    for k in sorted(GROUPS, key=len, reverse=True):
        if col.startswith(k + "_"):
            return GROUPS[k]
    return "기타"


# ---------------------------------------------------------------- 자료
def load(target="y_top_avg"):
    y = pd.read_csv(OUT / "targets_long.csv", dtype={"date": str})
    Y = y.pivot(index="date", columns="factor", values=target)[FACTORS]
    X = pd.read_csv(OUT / "macro_features_monthly.csv", dtype={"date": str}).set_index("date")
    months = sorted(set(X.index))
    return Y.reindex(months), X.reindex(months), months


# ---------------------------------------------------------------- 모델
def en_model(alpha, l1):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         FunctionTransformer(lambda a: np.clip(a, -3, 3)),
                         ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=20000))


def fit_predict(kind, params, Xtr, Ytr, xt, need_shap=False):
    """Xtr: 학습 월 × 지표, Ytr: 학습 월 × 팩터, xt: 예측 월 1행. 반환: 팩터별 예측 (+ 설명)."""
    pred, expl = {}, {}
    if kind == "B2":
        return Ytr.mean(), expl
    if kind == "EN":
        for f in FACTORS:
            m = Ytr[f].notna()
            if m.sum() < 12:
                continue
            mdl = en_model(*params).fit(Xtr[m].values, Ytr.loc[m, f].values)
            pred[f] = float(mdl.predict(xt.values)[0])
            expl[f] = int((mdl[-1].coef_ != 0).sum())
        return pd.Series(pred), expl
    if kind == "LGB_PF":
        for f in FACTORS:
            m = Ytr[f].notna()
            if m.sum() < 12:
                continue
            ps = [lgb.LGBMRegressor(**LGB_BASE, **params, random_state=s).fit(Xtr[m], Ytr.loc[m, f]).predict(xt)[0]
                  for s in SEEDS]
            pred[f] = float(np.mean(ps))
        return pd.Series(pred), expl
    if kind == "LGB_POOL":
        long = Ytr.stack().rename("y").reset_index()
        long.columns = ["date", "factor", "y"]
        Xl = Xtr.loc[long["date"]].reset_index(drop=True)
        Xl["fid"] = pd.Categorical(long["factor"], categories=FACTORS)
        ps, contrib = [], []
        Xp = pd.concat([xt] * len(FACTORS), ignore_index=True)
        Xp["fid"] = pd.Categorical(FACTORS, categories=FACTORS)
        for s in SEEDS:
            mdl = lgb.LGBMRegressor(**LGB_BASE, **params, random_state=s).fit(Xl, long["y"])
            ps.append(mdl.predict(Xp))
            if need_shap:
                contrib.append(mdl.predict(Xp, pred_contrib=True)[:, :-1])
        pred = pd.Series(np.mean(ps, axis=0), index=FACTORS)
        if need_shap:
            c = pd.DataFrame(np.mean(contrib, axis=0), index=FACTORS, columns=list(Xl.columns))
            expl = c
        return pred, expl
    raise ValueError(kind)


def walk_forward(kind, params, Y, X, months, t_list, need_shap_last=False):
    rows, extra = [], {}
    for t in t_list:
        k = months.index(t)
        tr = months[: k - 1]                   # t-1월 비움
        Ytr = Y.loc[tr].dropna(how="all")
        if len(Ytr) < 12:
            continue
        p, e = fit_predict(kind, params, X.loc[Ytr.index], Ytr, X.loc[[t]],
                           need_shap=need_shap_last and t == t_list[-1])
        avail = Y.loc[t].dropna().index if Y.loc[t].notna().any() else p.index
        p = p.reindex([f for f in FACTORS if f in avail and f in p.index])
        for f, v in p.items():
            rows.append({"date": t, "factor": f, "pred": v})
        extra[t] = e
    return pd.DataFrame(rows), extra


# ---------------------------------------------------------------- 가중치·평가
def to_weights(p: pd.Series, tau):
    if len(p) == 0:
        return p
    sd = p.std()
    z = (p - p.mean()) / sd if sd > 0 else p * 0
    w = np.exp(z / tau); w = w / w.sum()
    lo, hi = W_MIN, W_MAX
    fixed = pd.Series(np.nan, index=w.index)
    for _ in range(50):
        free = fixed.isna()
        rem = 1 - fixed.sum(skipna=True)
        wf = w[free] / w[free].sum() * rem
        viol_hi, viol_lo = wf > hi + 1e-12, wf < lo - 1e-12
        if not viol_hi.any() and not viol_lo.any():
            return fixed.fillna(wf)
        fixed[wf[viol_hi].index] = hi
        fixed[wf[viol_lo].index] = lo
    return fixed.fillna(1 / len(w))


def evaluate(pred, b2, Y, tau, fallback=False):
    P = pred.pivot(index="date", columns="factor", values="pred")
    B = b2.pivot(index="date", columns="factor", values="pred")
    recs, prev_w, ic_hist = [], None, []
    for t in P.index:
        y = Y.loc[t].dropna()
        p = P.loc[t].dropna().reindex(y.index).dropna()
        b = B.loc[t].reindex(p.index)
        yy = y[p.index]
        ic = stats.spearmanr(p, yy)[0] if p.std() > 0 else 0.0
        icb = stats.spearmanr(b, yy)[0] if b.std() > 0 else 0.0
        use_eq = fallback and len(ic_hist) >= 25 and np.mean(ic_hist[-25:-1]) <= 0   # t-1월 결과는 아직 미확정
        w = pd.Series(1 / len(p), index=p.index) if use_eq else to_weights(p, tau)
        eq = yy.mean()
        comp = float((w * yy).sum())
        to = 0.5 * (w - prev_w.reindex(w.index).fillna(0)).abs().sum() if prev_w is not None else 0.0
        recs.append({"date": t, "ic": ic, "ic_b2": icb, "sse": ((yy - p) ** 2).sum(), "sse_b2": ((yy - b) ** 2).sum(),
                     "comp": comp, "eq": eq, "excess": comp - eq, "turnover": to,
                     "excess_net": comp - eq - 2 * COST * to, "fallback_eq": use_eq,
                     **{f"w_{f}": w.get(f, np.nan) for f in FACTORS}})
        ic_hist.append(ic)       # 판단에는 결과가 확정된 달만: 다음 달부터 사용
        prev_w = w
    return pd.DataFrame(recs)


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def summarize(ev):
    d = ev
    return {"months": len(d), "rank_ic": d["ic"].mean(), "rank_ic_t": tstat(d["ic"]),
            "ic_vs_b2": (d["ic"] - d["ic_b2"]).mean(), "ic_vs_b2_t": tstat(d["ic"] - d["ic_b2"]),
            "oos_r2_vs_b2": 1 - d["sse"].sum() / d["sse_b2"].sum(),
            "excess_vs_eq_pct_m": d["excess"].mean(), "excess_t": tstat(d["excess"]),
            "excess_net_pct_m": d["excess_net"].mean(), "excess_net_t": tstat(d["excess_net"]),
            "comp_sharpe_ann": d["comp"].mean() / d["comp"].std() * np.sqrt(12),
            "eq_sharpe_ann": d["eq"].mean() / d["eq"].std() * np.sqrt(12),
            "turnover_m": d["turnover"].mean(), "fallback_share": d["fallback_eq"].mean()}


# ---------------------------------------------------------------- 실행
def tune(Y, X, months, log):
    t_tune = [m for m in months if TUNE_START <= m <= TUNE_END]
    b2, _ = walk_forward("B2", None, Y, X, months, t_tune)
    res = {}
    best = {}
    for kind, grid in [("EN", EN_GRID), ("LGB_POOL", LGB_GRID)]:
        scores = []
        for g in grid:
            pr, _ = walk_forward(kind, g, Y, X, months, t_tune)
            m = pr.merge(b2, on=["date", "factor"], suffixes=("", "_b2"))
            yv = m.apply(lambda r: Y.loc[r["date"], r["factor"]], axis=1)
            r2 = 1 - ((yv - m["pred"]) ** 2).sum() / ((yv - m["pred_b2"]) ** 2).sum()
            scores.append((r2, g, pr))
            log.append({"stage": "tune", "model": kind, "params": str(g), "tune_oos_r2_vs_b2": r2})
        r2, g, pr = max(scores, key=lambda s: s[0])
        taus = []
        for tau in TAU_GRID:
            ev = evaluate(pr, b2, Y, tau)
            taus.append((ev["excess"].mean(), tau))
            log.append({"stage": "tune_tau", "model": kind, "params": str(g), "tau": tau,
                        "tune_excess_vs_eq": ev["excess"].mean()})
        best[kind] = {"params": g, "tau": max(taus)[1], "tune_r2": r2}
    best["LGB_PF"] = {"params": LGB_PER_FACTOR, "tau": best["LGB_POOL"]["tau"], "tune_r2": None}
    best["B2"] = {"params": None, "tau": 1.0}
    return best


def run_eval(Y, X, months, best, t_eval, tag, kinds=("B2", "EN", "LGB_POOL", "LGB_PF")):
    preds, summ, evs = {}, [], {}
    for kind in kinds:
        preds[kind], _ = walk_forward(kind, best[kind]["params"], Y, X, months, t_eval)
    for kind in kinds:
        for fb in [False, True]:
            ev = evaluate(preds[kind], preds["B2"], Y, best[kind]["tau"], fallback=fb)
            name = kind + ("+1/8복귀" if fb else "")
            evs[name] = ev
            summ.append({"set": tag, "model": name, **summarize(ev)})
    return preds, evs, pd.DataFrame(summ)


def regime_table(evs, lv, Y):
    rows = []
    for name in ["B2", "EN", "LGB_POOL"]:
        ev = evs[name].copy()
        ev["year"] = ev["date"].str[:4]
        ev["vix_regime"] = np.where(lv.loc[ev["date"], "vix"].values >= 20, "VIX≥20", "VIX<20")
        # 금리 국면: 정답 기간(다음 21영업일) 국고 10년 변화
        nxt = lv["ktb10"].shift(-1)
        ev["rate_regime"] = np.where((nxt - lv["ktb10"]).loc[ev["date"]].values > 0, "국고10년 상승", "국고10년 하락·보합")
        for col in ["year", "vix_regime", "rate_regime"]:
            for k, g in ev.groupby(col):
                rows.append({"model": name, "split": col, "bucket": k, "months": len(g),
                             "rank_ic": g["ic"].mean(), "ic_vs_b2": (g["ic"] - g["ic_b2"]).mean(),
                             "oos_r2_vs_b2": 1 - g["sse"].sum() / g["sse_b2"].sum(),
                             "excess_vs_eq_pct_m": g["excess"].mean()})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    log = []
    Y, X, months = load("y_top_avg")
    last_y = Y.dropna(how="all").index.max()
    t_eval = [m for m in months if EVAL_START <= m <= last_y]
    print("eval months", len(t_eval), t_eval[0], t_eval[-1])

    best = tune(Y, X, months, log)
    print("best", {k: (v["params"], v["tau"]) for k, v in best.items()}, round(time.time() - t0))

    preds, evs, summ = run_eval(Y, X, months, best, t_eval, "기본(상위30%-평균)")
    print(summ.round(3).to_string())

    # 무작위 확인: 정답을 달끼리 섞음 (같은 설정)
    rng = np.random.default_rng(42)
    Ys = Y.copy()
    idx = Y.dropna(how="all").index
    Ys.loc[idx] = Y.loc[rng.permutation(idx)].values
    _, _, summ_s = run_eval(Ys, X, months, best, t_eval, "무작위 확인(정답 섞음)", kinds=("B2", "EN", "LGB_POOL"))

    # 견고성: 롱숏 정답 (상위30% - 하위30%), 같은 설정
    Yls, _, _ = load("y_long_short")
    _, _, summ_ls = run_eval(Yls, X, months, best, t_eval, "견고성(상위30%-하위30%)", kinds=("B2", "EN", "LGB_POOL"))

    allsum = pd.concat([summ, summ_s, summ_ls], ignore_index=True)
    allsum.to_csv(OUT / "eval_summary.csv", index=False, encoding="utf-8-sig")
    print(pd.concat([summ_s, summ_ls]).round(3).to_string())

    lv = pd.read_csv(OUT / "macro_levels_monthly.csv", dtype={"Unnamed: 0": str}).rename(columns={"Unnamed: 0": "date"}).set_index("date")
    reg = regime_table(evs, lv, Y)
    reg.to_csv(OUT / "eval_by_regime.csv", index=False, encoding="utf-8-sig")
    for name, ev in evs.items():
        ev.to_csv(OUT / f"eval_monthly_{name.replace('+1/8복귀', '_fallback')}.csv", index=False, encoding="utf-8-sig")
    allp = pd.concat([p.assign(model=k) for k, p in preds.items()])
    allp.merge(Y.stack().rename("actual").reset_index().rename(columns={"level_1": "factor"}),
               on=["date", "factor"], how="left").to_csv(OUT / "predictions_eval.csv", index=False, encoding="utf-8-sig")

    # 상관: 팩터 정답끼리 (학습 구간 2016~2019)
    Y.loc[: "20191231"].corr().round(3).to_csv(OUT / "target_corr_2016_2019.csv", encoding="utf-8-sig")

    # 이번 달(마지막 월말) 가중치: 전 모델, 가장 최근 시점까지 학습
    t_now = months[-1]
    now = {}
    for kind in ["B2", "EN", "LGB_POOL"]:
        p, e = walk_forward(kind, best[kind]["params"], Y, X, months, [t_now], need_shap_last=(kind == "LGB_POOL"))
        p = p.set_index("factor")["pred"]
        now[kind] = {"pred": p, "w": to_weights(p, best[kind]["tau"]), "expl": e.get(t_now)}
    w_now = pd.DataFrame({f"{k}_pred": v["pred"] for k, v in now.items()} |
                         {f"{k}_weight": v["w"] for k, v in now.items()})
    w_now["equal_weight"] = 1 / len(FACTORS)
    w_now.index.name = "factor"
    w_now.to_csv(OUT / f"weights_{t_now}.csv", encoding="utf-8-sig")
    shap = now["LGB_POOL"]["expl"]
    top3 = {}
    if isinstance(shap, pd.DataFrame):
        sg = shap.drop(columns=["fid"]).T.groupby(lambda c: group_of(c)).sum().T
        for f in FACTORS:
            top3[f] = sg.loc[f].abs().sort_values(ascending=False).head(3).round(4).to_dict()
    # Elastic Net 계수 0이 아닌 개수 (평가 구간 평균)
    _, en_ex = walk_forward("EN", best["EN"]["params"], Y, X, months, t_eval[-1:])
    meta = {"eval_start": t_eval[0], "eval_end": t_eval[-1], "eval_months": len(t_eval),
            "best": {k: {"params": v["params"], "tau": v["tau"], "tune_r2": v.get("tune_r2")} for k, v in best.items()},
            "attempts": {"EN_grid": len(EN_GRID), "LGB_pool_grid": len(LGB_GRID), "tau_grid": len(TAU_GRID),
                         "eval_models": 4, "target_variants": 2, "shuffle_runs": 1},
            "now": t_now, "lgb_pool_shap_top3_groups": top3,
            "en_nonzero_coefs_last": en_ex.get(t_eval[-1]), "runtime_sec": round(time.time() - t0)}
    json.dump(meta, open(OUT / "train_meta.json", "w"), ensure_ascii=False, indent=1, default=str)
    pd.DataFrame(log).to_csv(OUT / "tuning_log.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    print(w_now.round(4))


if __name__ == "__main__":
    main()
