"""방법론 v3 3~4단계 (추가 수집 없이, train_v3.py 출력 v3_panel.csv 사용)

4단계 국지 알파 진단 (DDQM2 2장 방식, 2016~2019 자료로만 구간·순위 결정)
  - 시장 지표 62개(기존 45 + 시장 6 + 신용 5 + 금리 보강 6)를 2016~2019 분포로 4분위 구분
  - (지표, 팩터)별 구간 평균 정답(상위20%−하위20%) → 잠재 최대값 = max_q(구간 평균) − 전체 평균
  - 2020년 이후 같은 구간 경계로 다시 계산해, 학습 구간의 구간 패턴이 유지되는지 확인
3단계 모델 구조 (정답·입력은 train_v3.py와 같음, 하이퍼파라미터·가중치 규칙은 2016~2019 안에서만)
  LGB_IC     interaction_constraints: 시장 지표끼리는 같은 가지에서 만나지 못함(시장 지표 × 팩터 고유 입력만)
  LGB_RANK   목표를 그달 8개 팩터 안 순위(백분위 − 0.5)로
  RANKER     LGBMRanker(lambdarank), 그달 = 한 그룹
  LGB_LOCAL  시장 상태 6개를 4단계 진단 상위 지표 6개로 교체
실행: python train_v3_step34.py
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

import train_eval as te
import train_v3 as v3
from build_data import FACTORS, FACTOR_KR, OUT, load_market

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ 4단계
def market_vars(months):
    X = pd.read_csv(OUT / "macro_features_monthly.csv", dtype={"date": str}).set_index("date")
    sh = pd.read_csv(OUT / "groups_shared_monthly.csv", header=[0, 1], index_col=0, encoding="utf-8-sig")
    sh.index = sh.index.astype(str)
    V = pd.concat([X] + [sh[g] for g in ["market", "credit", "rates_extra"]], axis=1)
    V = V.loc[:, ~V.columns.duplicated()]
    return V.reindex(months)


def local_alpha(Y, V, tune_end="20191231", eval_start="20200201"):
    tr, ev = Y.loc[:tune_end], Y.loc[eval_start:]
    rows = []
    for v in V.columns:
        x = V[v]
        qs = x.loc[:tune_end].dropna().quantile([0.25, 0.5, 0.75]).values
        if len(np.unique(qs)) < 3:
            continue
        bucket = pd.Series(np.digitize(x, qs), index=x.index).where(x.notna())
        for f in FACTORS:
            a, b = tr[f].dropna(), ev[f].dropna()
            mt = a.groupby(bucket.reindex(a.index)).mean().reindex(range(4))
            me = b.groupby(bucket.reindex(b.index)).mean().reindex(range(4))
            ne = b.groupby(bucket.reindex(b.index)).size().reindex(range(4)).fillna(0)
            if mt.isna().any():
                continue
            qbest = int(mt.idxmax())
            rows.append({"var": v, "factor": f, "best_q": qbest + 1, "train_mean": a.mean(),
                         "train_potential": mt.max() - a.mean(),
                         "train_q": mt.round(3).tolist(), "eval_q": me.round(3).tolist(), "eval_n": ne.astype(int).tolist(),
                         "eval_best_q_minus_mean": (me.iloc[qbest] - b.mean()) if ne.iloc[qbest] > 0 else np.nan,
                         "profile_corr": stats.spearmanr(mt, me)[0] if me.notna().all() and me.std() > 0 else np.nan})
    return pd.DataFrame(rows).sort_values("train_potential", ascending=False)


# ------------------------------------------------------------------ 3단계
def make_design(P, M, dates, cols):
    D = P[P["date"].isin(dates)].merge(M[cols], left_on="date", right_index=True, how="left")
    D["fid"] = pd.Categorical(D["factor"], categories=FACTORS)
    return D


def predict(kind, params, P, Mfull, mcols, months, t):
    k = months.index(t)
    D = make_design(P, Mfull, months[: k - 1], mcols).dropna(subset=["y"])
    if D["date"].nunique() < 12:
        return None
    D = D.sort_values(["date", "factor"])
    xt = make_design(P, Mfull, [t], mcols)
    cols = v3.FEAT_F + mcols + ["fid"]
    D["y_dm"] = D["y"] - D.groupby("date")["y"].transform("mean")
    D["y_rk"] = D.groupby("date")["y"].rank(pct=True) - 0.5
    ps = []
    for s in v3.SEEDS:
        if kind in ("LGB_IC", "LGB_RANK", "LGB_LOCAL"):
            extra = {}
            if kind == "LGB_IC":
                fidx = [cols.index(c) for c in v3.FEAT_F + ["fid"]]
                extra["interaction_constraints"] = [fidx] + [fidx + [cols.index(m)] for m in mcols]
            target = D["y_rk"] if kind == "LGB_RANK" else D["y_dm"]
            mdl = lgb.LGBMRegressor(**v3.LGB_BASE, **params, **extra, random_state=s).fit(D[cols], target)
        elif kind == "RANKER":
            lab = (D.groupby("date")["y"].rank(method="first") - 1).astype(int)
            grp = D.groupby("date", sort=True).size().values
            base = {k_: v_ for k_, v_ in v3.LGB_BASE.items() if k_ not in ("objective", "alpha")}
            mdl = lgb.LGBMRanker(**base, **params, objective="lambdarank", label_gain=list(range(9)),
                                 random_state=s).fit(D[cols], lab, group=grp)
        ps.append(mdl.predict(xt[cols]))
    return pd.Series(np.mean(ps, axis=0), index=xt["factor"].values)


def walk(kind, params, P, M, mcols, months, ts):
    rows = []
    for t in ts:
        p = predict(kind, params, P, M, mcols, months, t)
        if p is not None:
            rows += [{"date": t, "factor": f, "pred": v} for f, v in p.dropna().items()]
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    meta = json.load(open(OUT / "data_meta.json"))
    P = pd.read_csv(OUT / "v3_panel.csv", dtype={"date": str})
    months = sorted(P["date"].unique())
    Y = P.pivot(index="date", columns="factor", values="y")[FACTORS]
    avail = {t: list(Y.loc[t].dropna().index) for t in Y.index}
    V = market_vars(months)
    M6 = v3.market_state(months)
    Mall = pd.concat([V, M6[[c for c in M6.columns if c not in V.columns]]], axis=1)

    # ---- 4단계
    la = local_alpha(Y, V)
    la.to_csv(OUT / "v3_local_alpha.csv", index=False, encoding="utf-8-sig")
    top = la.head(30)
    persist = {"top30_eval_best_q_minus_mean_mean": top["eval_best_q_minus_mean"].mean(),
               "top30_share_positive": (top["eval_best_q_minus_mean"] > 0).mean(),
               "all_pairs_profile_corr_mean": la["profile_corr"].mean(),
               "top30_profile_corr_mean": top["profile_corr"].mean(), "n_pairs": len(la)}
    fac_pot = la.groupby("factor")["train_potential"].max().sort_values(ascending=False)
    # 시장 상태 지표 6개: 팩터별 최대 잠재값 기준 상위 지표 (중복 제거)
    local_vars = list(dict.fromkeys(la["var"]))[:6]
    print("persistence", {k: round(v, 3) for k, v in persist.items()}, "local vars", local_vars)

    # ---- 3단계
    t_tune = [m for m in months if v3.TUNE[0] <= m <= v3.TUNE[1]]
    last = Y.dropna(how="all").index.max()
    t_eval = [m for m in months if v3.EVAL_START <= m <= last]
    S = v3.factor_scores(pd.read_csv(OUT / "factor_values_monthly.csv", dtype={"code": str, "date": str}),
                         meta["ret3m_direction"])
    b2_tune = v3.walk("B2", None, P, M6, months, t_tune)
    kinds = {"LGB_IC": v3.MKT, "LGB_RANK": v3.MKT, "RANKER": v3.MKT, "LGB_LOCAL": local_vars}
    log, best = [], {}
    for kind, mcols in kinds.items():
        sc = []
        for g in v3.LGB_GRID:
            pr = walk(kind, g, P, Mall, mcols, months, t_tune)
            m = v3.factor_metrics(pr, Y, b2_tune)
            sc.append((m["rank_ic"], g, pr)); log.append({"stage": "params", "model": kind, "params": str(g), **m})
        _, g, pr = max(sc, key=lambda s: s[0])
        piv = pr.pivot(index="date", columns="factor", values="pred")
        rs = []
        for rule in v3.RULES:
            fl = v3.factor_level(v3.weight_path(piv, rule, avail), Y)
            rs.append((fl["excess_net"].mean(), rule))
            log.append({"stage": "rule", "model": kind, "rule": str(rule), "excess_net": fl["excess_net"].mean()})
        best[kind] = (g, max(rs)[1])
        print(kind, best[kind], round(time.time() - t0))
    pd.DataFrame(log).to_csv(OUT / "v3s34_tuning_log.csv", index=False, encoding="utf-8-sig")

    def run(Yuse, Puse, tag):
        av = {t: list(Yuse.loc[t].dropna().index) for t in Yuse.index}
        b2 = v3.walk("B2", None, Puse, M6, months, t_eval)
        eqW = pd.DataFrame({t: pd.Series(1 / len(av[t]), index=av[t]) for t in t_eval}).T.reindex(columns=FACTORS)
        sl_eq = v3.stock_level(eqW, S)
        res, monthly = [], {}
        for kind, mcols in kinds.items():
            g, rule = best[kind]
            pr = walk(kind, g, Puse, Mall, mcols, months, t_eval)
            W = v3.weight_path(pr.pivot(index="date", columns="factor", values="pred"), rule, av)
            fl = v3.factor_level(W, Yuse)
            sl = v3.stock_level(W, S).merge(sl_eq, on="date", suffixes=("", "_eq"))
            fm = v3.factor_metrics(pr, Yuse, b2)
            d_top, d_ls = sl["top_ex_net"] - sl["top_ex_net_eq"], sl["ls_net"] - sl["ls_net_eq"]
            res.append({"set": tag, "model": kind, "params": str(g), "rule": str(rule), **fm,
                        "f_excess_net": fl["excess_net"].mean(), "f_excess_net_t": te.tstat(fl["excess_net"]),
                        "w_turnover": fl["turnover"].mean(),
                        "s_top_net_vs_eq": d_top.mean(), "s_top_net_vs_eq_t": te.tstat(d_top),
                        "s_ls_net_vs_eq": d_ls.mean(), "s_ls_net_vs_eq_t": te.tstat(d_ls)})
            monthly[kind] = sl.assign(d_top=d_top)
        return pd.DataFrame(res), monthly

    summ, monthly = run(Y, P, "v3 3단계 · 기본")
    rng = np.random.default_rng(42)
    idx = Y.dropna(how="all").index
    perm = dict(zip(idx, rng.permutation(idx)))
    ymap = P.set_index(["date", "factor"])["y"]
    Ps = P.copy(); Ps["y"] = [ymap.get((perm.get(d, d), f), np.nan) for d, f in zip(P["date"], P["factor"])]
    Ys = Ps.pivot(index="date", columns="factor", values="y")[FACTORS]
    summ_s, _ = run(Ys, Ps, "v3 3단계 · 무작위 확인")
    allsum = pd.concat([summ, summ_s], ignore_index=True)
    allsum.to_csv(OUT / "v3s34_eval_summary.csv", index=False, encoding="utf-8-sig")
    yr = pd.DataFrame({k: m.groupby(m["date"].str[:4])["d_top"].mean() for k, m in monthly.items()})
    yr.to_csv(OUT / "v3s34_by_year.csv", encoding="utf-8-sig")
    json.dump({"persistence": persist, "factor_potential_max": fac_pot.round(3).to_dict(), "local_vars": local_vars,
               "best": {k: [str(v[0]), str(v[1])] for k, v in best.items()},
               "attempts": {"models": len(kinds), "lgb_grid": len(v3.LGB_GRID), "rules": len(v3.RULES),
                            "local_alpha_pairs": len(la)}, "runtime_sec": round(time.time() - t0)},
              open(OUT / "v3s34_meta.json", "w"), ensure_ascii=False, indent=1, default=str)
    pd.set_option("display.width", 250)
    print(top[["var", "factor", "best_q", "train_potential", "train_q", "eval_q", "eval_best_q_minus_mean", "profile_corr"]].head(15).to_string())
    print(fac_pot.round(3))
    print(allsum.drop(columns=["params", "rule"]).round(3).to_string())
    print(yr.round(3))


if __name__ == "__main__":
    main()
