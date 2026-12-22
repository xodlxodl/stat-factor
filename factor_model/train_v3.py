"""방법론 v3 1~2단계 (Notion 「동적 팩터 가중치 모델 방법론 v3 제안」)

정답: 섹터 내 백분위 상위 20% − 하위 20% 동일가중 21영업일 수익률 (롱숏, %)  [2026-12-22 결정]
입력(약 15열):
  팩터 고유  fm1·fm3·fm12·fm3_rel·fvol12 (같은 롱숏 정의의 1개월 보유 성과, t에 확정된 값만)
             ep_spread·ep_spread_z (상위 20%와 하위 20%의 E/P 중앙값 차, 36개월 z)
             ff_for20·ff_inst20 (상위 20% − 하위 20%의 20일 외국인·기관 순매수 비율 차)
  시장 상태  k200_r60, k200_vol60, vix_lv, usdkrw_t60, credit_lv, sp_kr10_3_lv
모델: LightGBM 통합(정답을 그달 8개 팩터 평균으로 차감 → 팩터 사이 상대 성과만 학습)
기준선: B0 1/8, B1 Elastic Net(팩터별, 같은 입력), B2 과거 평균, B3 단순 팩터 모멘텀(fm12 순서)
가중치: {소프트맥스 τ1·τ2, 비례(중앙값 초과분)} × 1/8 당김 λ{0.25,0.5,1} × 평활 κ{0.3,0.5,1}, 한도 5~30%
선택: 하이퍼파라미터·가중치 규칙 모두 2018-01~2019-12 내부 워크포워드에서만 (비용 후 1/8 대비 초과)
평가: 2020-02~ (참고용, 이미 여러 번 본 구간) — 팩터 수준 + 종목 수준(매력도 상위 20%, 상위−하위 20%, 비용 후)
실행: python train_v3.py
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

import build_data as bd
import train_eval as te
from build_data import FACTORS, FIN_SECTOR, HIGHER_BETTER, NONFIN_ONLY, OUT, load_market

warnings.filterwarnings("ignore")
Q = 0.20
TUNE = ("20180101", "20191231")
EVAL_START = "20200201"
COST = 0.2
SEEDS = [0, 1, 2, 3, 4]
LGB_BASE = dict(max_depth=2, num_leaves=4, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8,
                subsample_freq=1, reg_lambda=10.0, objective="huber", alpha=1.0, verbose=-1, n_jobs=4)
LGB_GRID = [dict(min_child_samples=m, n_estimators=n) for m in (40, 80) for n in (100, 300)]
RULES = [(kind, tau, lam, kap) for kind, tau in [("softmax", 1.0), ("softmax", 2.0), ("prop", None)]
         for lam in (0.25, 0.5, 1.0) for kap in (0.3, 0.5, 1.0)]
W_MIN, W_MAX = 0.05, 0.30
MKT = ["k200_r60", "k200_vol60", "vix_lv", "usdkrw_t60", "credit_lv", "sp_kr10_3_lv"]


# ------------------------------------------------------------------ 데이터
def factor_scores(fv, direction):
    """(월말, 종목)별 팩터 섹터 백분위 점수(높을수록 좋음)."""
    S = fv[["date", "code", "sector", "fwd_ret", "ep", "foreign20"]].copy()
    for f in FACTORS:
        higher = HIGHER_BETTER[f] if not (f == "ret3m" and direction < 0) else not HIGHER_BETTER[f]
        raw = fv[f].replace(np.inf, 1e9) if f == "netdebt_ebitda" else fv[f]
        v = (1 if higher else -1) * raw
        if f in NONFIN_ONLY:
            v = v.where(fv["sector"] != FIN_SECTOR)
        S[f"s_{f}"] = v.groupby([fv["date"], fv["sector"]]).rank(pct=True, method="average")
        S[f"g_{f}"] = v.groupby(fv["date"]).rank(pct=True)
    return S


def ls_sets(S, d, f):
    g = S[(S["date"] == d) & S[f"s_{f}"].notna()].sort_values([f"s_{f}", f"g_{f}"], ascending=False)
    n = int(round(Q * len(g)))
    return g.head(n), g.tail(n), g


def build(S, months, cal, adj, stock_flow):
    pos = {d: i for i, d in enumerate(cal)}
    rows = []
    for k, d in enumerate(months):
        nxt = months[k + 1] if k + 1 < len(months) else None
        for f in FACTORS:
            top, bot, g = ls_sets(S, d, f)
            if len(top) < 10:
                continue
            r = {"date": d, "factor": f}
            r["y"] = (top["fwd_ret"].mean() - bot["fwd_ret"].mean()) * 100 if g["fwd_ret"].notna().mean() > 0.5 else np.nan
            if nxt is not None:      # 1개월 보유 (월말 → 다음 월말)
                seg = adj.iloc[pos[d]: pos[nxt] + 1]
                rr = seg.iloc[1:].ffill().iloc[-1] / seg.iloc[0] - 1
                r["y1m"] = (rr.reindex(top["code"]).mean() - rr.reindex(bot["code"]).mean()) * 100
            r["ep_spread"] = top["ep"].median() - bot["ep"].median()
            for tag in ("for", "inst"):
                sf = stock_flow.get((d, tag))
                r[f"ff_{tag}20"] = sf.reindex(top["code"]).mean() - sf.reindex(bot["code"]).mean() if sf is not None else np.nan
            rows.append(r)
    L = pd.DataFrame(rows)
    out = []
    Y1 = L.pivot(index="date", columns="factor", values="y1m").reindex(months)[FACTORS].shift(1)  # t에 확정
    fm3_all = Y1.rolling(3, min_periods=2).mean()
    for f in FACTORS:
        g = L[L["factor"] == f].set_index("date").reindex(months)
        h = pd.DataFrame(index=months)
        h["factor"] = f
        h["y"] = g["y"]
        h["fm1"] = Y1[f]
        h["fm3"] = fm3_all[f]
        h["fm12"] = Y1[f].rolling(12, min_periods=6).mean()
        h["fm3_rel"] = fm3_all[f] - fm3_all.mean(axis=1)
        h["fvol12"] = Y1[f].rolling(12, min_periods=6).std()
        h["ep_spread"] = g["ep_spread"]
        m, s = g["ep_spread"].rolling(36, min_periods=12).mean(), g["ep_spread"].rolling(36, min_periods=12).std()
        h["ep_spread_z"] = (g["ep_spread"] - m) / s
        h["ff_for20"], h["ff_inst20"] = g["ff_for20"], g["ff_inst20"]
        out.append(h)
    P = pd.concat(out)
    P.index.name = "date"
    return P.reset_index()


def stock_flows(fv, cal, cap):
    fl = pd.read_csv(bd.CSV / "10_종목별투자자순매수.csv", encoding="utf-8-sig", dtype={"종목코드": str, "일자": str},
                     usecols=["일자", "종목코드", "외국인순매수금액", "기관순매수금액"]).drop_duplicates(["일자", "종목코드"], keep="last")
    piv = {t: fl.pivot(index="일자", columns="종목코드", values=c).reindex(cal) for t, c in
           [("for", "외국인순매수금액"), ("inst", "기관순매수금액")]}
    pos = {d: i for i, d in enumerate(cal)}
    out = {}
    for d, codes in fv.groupby("date")["code"].apply(list).items():
        i = pos[d]
        mc = cap.iloc[i].reindex(codes)
        for t in piv:
            out[(d, t)] = piv[t].iloc[max(0, i - 19): i + 1].reindex(columns=codes).sum(min_count=1) / mc
    return out


def market_state(months):
    X = pd.read_csv(OUT / "macro_features_monthly.csv", dtype={"date": str}).set_index("date")
    E = pd.read_csv(OUT / "macro_features_ext_monthly.csv", dtype={"date": str}).set_index("date")
    M = pd.DataFrame(index=months)
    M["k200_r60"], M["k200_vol60"], M["credit_lv"] = E["k200_r60"], E["k200_vol60"], E["credit_lv"]
    M["vix_lv"], M["usdkrw_t60"], M["sp_kr10_3_lv"] = X["vix_lv"], X["usdkrw_t60"], X["sp_kr10_3_lv"]
    return M


# ------------------------------------------------------------------ 모델
FEAT_F = ["fm1", "fm3", "fm12", "fm3_rel", "fvol12", "ep_spread", "ep_spread_z", "ff_for20", "ff_inst20"]


def design(P, M, dates):
    D = P[P["date"].isin(dates)].merge(M, left_on="date", right_index=True, how="left")
    D["fid"] = pd.Categorical(D["factor"], categories=FACTORS)
    return D


def predict(kind, params, P, M, months, t):
    k = months.index(t)
    tr = [m for m in months[: k - 1]]
    D = design(P, M, tr).dropna(subset=["y"])
    if D["date"].nunique() < 12:
        return None
    D["y_dm"] = D["y"] - D.groupby("date")["y"].transform("mean")
    xt = design(P, M, [t])
    if kind == "B2":
        return D.groupby("factor")["y"].mean().reindex(xt["factor"]).set_axis(xt["factor"])
    if kind == "B3":
        return xt.set_index("factor")["fm12"]
    cols = FEAT_F + MKT
    if kind == "LGB":
        ps = [lgb.LGBMRegressor(**LGB_BASE, **params, random_state=s).fit(D[cols + ["fid"]], D["y_dm"])
              .predict(xt[cols + ["fid"]]) for s in SEEDS]
        return pd.Series(np.mean(ps, axis=0), index=xt["factor"].values)
    if kind == "EN":
        out = {}
        for f in FACTORS:
            Df = D[D["factor"] == f]
            if len(Df) < 12:
                continue
            mdl = te.en_model(*params).fit(Df[cols].values, Df["y_dm"].values)
            out[f] = float(mdl.predict(xt.loc[xt["factor"] == f, cols].values)[0])
        return pd.Series(out)
    raise ValueError(kind)


def walk(kind, params, P, M, months, ts):
    rows = []
    for t in ts:
        p = predict(kind, params, P, M, months, t)
        if p is None:
            continue
        for f, v in p.dropna().items():
            rows.append({"date": t, "factor": f, "pred": v})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 가중치
def clip_bounds(w):
    w = w / w.sum()
    fixed = pd.Series(np.nan, index=w.index)
    for _ in range(50):
        free = fixed.isna()
        rem = 1 - fixed.sum(skipna=True)
        wf = w[free] / w[free].sum() * rem if w[free].sum() > 0 else w[free] * 0 + rem / free.sum()
        hi, lo = wf > W_MAX + 1e-12, wf < W_MIN - 1e-12
        if not hi.any() and not lo.any():
            return fixed.fillna(wf)
        fixed[wf[hi].index] = W_MAX
        fixed[wf[lo].index] = W_MIN
    return fixed.fillna(1 / len(w))


def raw_weights(p, kind, tau):
    if p.std() == 0 or len(p) < 2:
        return pd.Series(1 / len(p), index=p.index)
    if kind == "softmax":
        z = (p - p.mean()) / p.std()
        w = np.exp(z / tau)
    else:
        w = (p - p.median()).clip(lower=0)
        if w.sum() == 0:
            w = w + 1
    return clip_bounds(w)


def weight_path(pred, rule, avail):
    """pred: date×factor, avail: date→그달 정답이 있는 팩터 목록. 반환 date×factor 가중치."""
    kind, tau, lam, kap = rule
    W, prev = {}, None
    for t in pred.index:
        fs = [f for f in avail[t] if f in pred.columns and pd.notna(pred.loc[t, f])]
        if not fs:
            continue
        p = pred.loc[t, fs]
        w = lam * raw_weights(p, kind, tau) + (1 - lam) / len(fs)
        if prev is not None:
            w = kap * w + (1 - kap) * prev.reindex(fs).fillna(1 / len(fs))
        w = clip_bounds(w)
        W[t] = w
        prev = w
    return pd.DataFrame(W).T.reindex(columns=FACTORS)


def factor_level(W, Y):
    r = []
    prev = None
    for t in W.index:
        w = W.loc[t].dropna(); y = Y.loc[t, w.index]
        to = 0.5 * (w - prev.reindex(w.index).fillna(0)).abs().sum() if prev is not None else 0
        r.append({"date": t, "comp": (w * y).sum(), "eq": y.mean(), "turnover": to})
        prev = w
    d = pd.DataFrame(r)
    d["excess"] = d["comp"] - d["eq"]
    d["excess_net"] = d["excess"] - 2 * COST * d["turnover"]
    return d


def stock_level(W, S):
    """가중치로 만든 매력도 점수의 상위 20% / 하위 20% 21영업일 수익률, 종목 회전율 비용."""
    out, prev_top, prev_bot = [], None, None
    for t in W.index:
        g = S[S["date"] == t]
        if g["fwd_ret"].notna().mean() < 0.5:
            continue
        w = W.loc[t].dropna()
        sc = g[[f"s_{f}" for f in w.index]]
        ww = pd.Series(w.values, index=sc.columns)
        msk = sc.notna()
        score = (sc.fillna(0) * ww).sum(axis=1) / (msk * ww).sum(axis=1)
        score = score.where(msk.sum(axis=1) >= min(4, len(w)))
        gg = g.assign(score=score).dropna(subset=["score"]).sort_values("score", ascending=False)
        n = int(round(Q * len(gg)))
        if n < 5:
            continue
        top, bot = gg.head(n), gg.tail(n)
        to_top = 1 - len(set(top["code"]) & prev_top) / n if prev_top else 0
        to_bot = 1 - len(set(bot["code"]) & prev_bot) / n if prev_bot else 0
        out.append({"date": t, "top_ex": (top["fwd_ret"].mean() - g["fwd_ret"].mean()) * 100,
                    "ls": (top["fwd_ret"].mean() - bot["fwd_ret"].mean()) * 100,
                    "to_top": to_top, "to_bot": to_bot})
        prev_top, prev_bot = set(top["code"]), set(bot["code"])
    d = pd.DataFrame(out)
    d["top_ex_net"] = d["top_ex"] - 2 * COST * d["to_top"]
    d["ls_net"] = d["ls"] - 2 * COST * (d["to_top"] + d["to_bot"]) / 2 * 2
    return d


def factor_metrics(pred, Y, b2):
    P = pred.pivot(index="date", columns="factor", values="pred")
    B = b2.pivot(index="date", columns="factor", values="pred")
    r = []
    for t in P.index:
        y = Y.loc[t].dropna(); p = P.loc[t].reindex(y.index).dropna(); y = y[p.index]
        b = B.loc[t].reindex(p.index)
        ydm = y - y.mean()
        r.append({"ic": stats.spearmanr(p, y)[0] if p.std() > 0 else 0,
                  "ic_b2": stats.spearmanr(b, y)[0] if b.std() > 0 else 0,
                  "sse": ((ydm - (p - p.mean())) ** 2).sum(), "sse0": (ydm ** 2).sum()})
    d = pd.DataFrame(r)
    return {"rank_ic": d["ic"].mean(), "rank_ic_t": te.tstat(d["ic"]), "ic_vs_b2": (d["ic"] - d["ic_b2"]).mean(),
            "ic_vs_b2_t": te.tstat(d["ic"] - d["ic_b2"]), "r2_rel": 1 - d["sse"].sum() / d["sse0"].sum()}


# ------------------------------------------------------------------ 실행
def main():
    t0 = time.time()
    meta = json.load(open(OUT / "data_meta.json"))
    cal, adj, cap, fx = load_market()
    fv = pd.read_csv(OUT / "factor_values_monthly.csv", dtype={"code": str, "date": str})
    months = sorted(fv["date"].unique())
    S = factor_scores(fv, meta["ret3m_direction"])
    sf = stock_flows(fv, cal, cap)
    P = build(S, months, cal, adj, sf)
    M = market_state(months)
    P.to_csv(OUT / "v3_panel.csv", index=False, encoding="utf-8-sig")
    Y = P.pivot(index="date", columns="factor", values="y")[FACTORS]
    avail = {t: list(Y.loc[t].dropna().index) for t in Y.index}
    print("panel", P.shape, "y months", Y.dropna(how="all").shape[0], round(time.time() - t0))
    print(Y.loc[:"20191231"].mean().round(3).to_dict())

    last = Y.dropna(how="all").index.max()
    t_tune = [m for m in months if TUNE[0] <= m <= TUNE[1]]
    t_eval = [m for m in months if EVAL_START <= m <= last]
    log = []

    # 1) 모델 하이퍼파라미터 (tune 구간, 그달 평균 차감 기준 R²)
    b2_tune = walk("B2", None, P, M, months, t_tune)
    best_p = {}
    for kind, grid in [("LGB", LGB_GRID), ("EN", te.EN_GRID)]:
        sc = []
        for g in grid:
            pr = walk(kind, g, P, M, months, t_tune)
            m = factor_metrics(pr, Y, b2_tune)
            sc.append((m["r2_rel"], g, pr)); log.append({"stage": "params", "model": kind, "params": str(g), **m})
        best_p[kind] = max(sc, key=lambda s: s[0])
    tune_preds = {"LGB": best_p["LGB"][2], "EN": best_p["EN"][2], "B2": b2_tune,
                  "B3": walk("B3", None, P, M, months, t_tune)}
    # 2) 가중치 규칙 (tune 구간, 팩터 수준 비용 후 1/8 대비)
    best_rule = {}
    for kind, pr in tune_preds.items():
        piv = pr.pivot(index="date", columns="factor", values="pred")
        sc = []
        for rule in RULES:
            fl = factor_level(weight_path(piv, rule, avail), Y)
            sc.append((fl["excess_net"].mean(), rule))
            log.append({"stage": "rule", "model": kind, "rule": str(rule), "excess_net": fl["excess_net"].mean(),
                        "turnover": fl["turnover"].mean()})
        best_rule[kind] = max(sc, key=lambda s: s[0])[1]
    print("params", {k: v[1] for k, v in best_p.items()}, "rules", best_rule, round(time.time() - t0))
    pd.DataFrame(log).to_csv(OUT / "v3_tuning_log.csv", index=False, encoding="utf-8-sig")

    # 3) 평가 (참고용)
    params = {"LGB": best_p["LGB"][1], "EN": best_p["EN"][1], "B2": None, "B3": None}
    def run(Yuse, Puse, tag):
        preds = {k: walk(k, params[k], Puse, M, months, t_eval) for k in ["B2", "B3", "EN", "LGB"]}
        av = {t: list(Yuse.loc[t].dropna().index) for t in Yuse.index}
        res, monthly = [], {}
        eqW = pd.DataFrame({t: pd.Series(1 / len(av[t]), index=av[t]) for t in t_eval}).T.reindex(columns=FACTORS)
        sl_eq = stock_level(eqW, S)
        for k, pr in preds.items():
            piv = pr.pivot(index="date", columns="factor", values="pred")
            W = weight_path(piv, best_rule[k], av)
            fl = factor_level(W, Yuse)
            sl = stock_level(W, S).merge(sl_eq, on="date", suffixes=("", "_eq"))
            fm = factor_metrics(pr, Yuse, preds["B2"])
            d_top = sl["top_ex_net"] - sl["top_ex_net_eq"]
            d_ls = sl["ls_net"] - sl["ls_net_eq"]
            res.append({"set": tag, "model": k, "rule": str(best_rule[k]), **fm,
                        "f_excess": fl["excess"].mean(), "f_excess_t": te.tstat(fl["excess"]),
                        "f_excess_net": fl["excess_net"].mean(), "f_excess_net_t": te.tstat(fl["excess_net"]),
                        "w_turnover": fl["turnover"].mean(),
                        "s_top_net_vs_eq": d_top.mean(), "s_top_net_vs_eq_t": te.tstat(d_top),
                        "s_ls_net_vs_eq": d_ls.mean(), "s_ls_net_vs_eq_t": te.tstat(d_ls),
                        "s_top_turnover": sl["to_top"].mean(), "s_top_turnover_eq": sl["to_top_eq"].mean()})
            monthly[k] = (W, fl, sl)
        res.append({"set": tag, "model": "B0(1/8)", "s_top_net_vs_eq": 0.0,
                    "s_top_turnover": sl_eq["to_top"].mean(), "f_excess": 0.0})
        return pd.DataFrame(res), monthly, sl_eq
    summ, monthly, sl_eq = run(Y, P, "v3 · 기본")
    # 무작위 확인
    rng = np.random.default_rng(42)
    idx = Y.dropna(how="all").index
    perm = dict(zip(idx, rng.permutation(idx)))
    Ps = P.copy()
    ymap = P.set_index(["date", "factor"])["y"]
    Ps["y"] = [ymap.get((perm.get(d, d), f), np.nan) for d, f in zip(P["date"], P["factor"])]
    Ys = Ps.pivot(index="date", columns="factor", values="y")[FACTORS]
    summ_s, _, _ = run(Ys, Ps, "v3 · 무작위 확인")
    allsum = pd.concat([summ, summ_s], ignore_index=True)
    allsum.to_csv(OUT / "v3_eval_summary.csv", index=False, encoding="utf-8-sig")
    for k, (W, fl, sl) in monthly.items():
        W.to_csv(OUT / f"v3_weights_{k}.csv", encoding="utf-8-sig")
        fl.merge(sl, on="date", how="left").to_csv(OUT / f"v3_eval_monthly_{k}.csv", index=False, encoding="utf-8-sig")
    # 연도별 (LGB, B3)
    yr = []
    for k in ["LGB", "B3", "EN", "B2"]:
        W, fl, sl = monthly[k]
        sl = sl.copy()
        sl["d"] = sl["top_ex_net"] - sl["top_ex_net_eq"]
        for y_, g in sl.groupby(sl["date"].str[:4]):
            yr.append({"model": k, "year": y_, "s_top_net_vs_eq": g["d"].mean()})
    pd.DataFrame(yr).pivot(index="year", columns="model", values="s_top_net_vs_eq").to_csv(
        OUT / "v3_by_year.csv", encoding="utf-8-sig")
    json.dump({"params": {k: v[1] for k, v in best_p.items()}, "rules": best_rule, "Q": Q,
               "eval": [t_eval[0], t_eval[-1], len(t_eval)], "attempts": {"LGB": len(LGB_GRID), "EN": len(te.EN_GRID),
               "rules_per_model": len(RULES)}, "runtime_sec": round(time.time() - t0)},
              open(OUT / "v3_meta.json", "w"), ensure_ascii=False, indent=1, default=str)
    pd.set_option("display.width", 250)
    print(allsum.round(3).to_string())
    print(pd.read_csv(OUT / "v3_by_year.csv").round(3).to_string())


if __name__ == "__main__":
    main()
