"""1/8 매력도 CSV → 앱이 읽는 JSON과 카드뉴스 PNG (data/publish/)

앱은 계산하지 않으므로 화면에 쓸 문구까지 여기서 만든다. 폴더에는 가장 최근 달만 두고, 지난달은 git 기록에 남는다.
  index.json           기준일, 종목 목록, 섹터 순위
  stocks/<코드>.json    종목 하나의 점수와 문구
  cards/<코드>.png      종목 카드,  cards/sectors.png  섹터 카드
"""
import json
import math
import shutil
from pathlib import Path

import pandas as pd

import cards
import wics

# (열 이름, 화면 이름, 원값 표시, 종목 값 앞에 붙는 말)
pct = lambda v, n=1: f"{v * 100:,.{n}f}%"
signed = lambda v, n=1: ("+" if v > 0 else "") + pct(v, n)
LABELS = {
    "roe": ("ROE", "ROE", pct, ""),
    "op_growth": ("영업이익 증가율", "영업이익 증가율", lambda v: signed(v, 0), "전년 대비 "),
    "ep": ("E/P", "이익수익률(E/P)", pct, ""),
    "netdebt_ebitda": ("순차입금/EBITDA(영업이익 대체)", "순차입금/영업이익", None, ""),
    "vol60": ("60일 변동성", "60일 변동성", pct, "하루 "),
    "ret3m": ("3개월 수익률", "3개월 수익률", signed, ""),
    "foreign20": ("외국인 순매수 20일", "외국인 순매수(20일)", lambda v: signed(v, 2), "시총의 "),
    "ocf_assets": ("영업CF/총자산", "영업현금흐름/총자산", pct, ""),
}
# 앱에서 팩터를 펼쳤을 때 나오는 설명
GUIDE = {
    "roe": {"one": "주주 돈 100원으로 1년에 얼마를 벌었나",
            "how": "최근 4개 분기 순이익 합 ÷ 자기자본 평균. 지배주주 몫을 쓰고, 공시에 없으면 전체 당기순이익을 씁니다.",
            "why": "같은 자본으로 이익을 많이 내는 회사가 높게 나와요. 회사의 기본 체력을 보여 줘요.",
            "care": "빚을 많이 써도 ROE가 높아질 수 있어요. 순차입금/영업이익과 같이 보세요."},
    "op_growth": {"one": "본업 이익이 1년 전보다 얼마나 늘었나",
                  "how": "(최근 분기 영업이익 − 1년 전 같은 분기) ÷ |1년 전 같은 분기 영업이익|. 상하위 1%의 극단값은 잘라 냅니다.",
                  "why": "이익이 늘고 있는 회사가 높게 나와요. 계절 영향을 피하려고 같은 분기끼리 비교해요.",
                  "care": "작년 이익이 아주 작았다면 증가율이 크게 부풀 수 있어요."},
    "ep": {"one": "주가에 비해 이익이 얼마나 많나",
           "how": "최근 4개 분기 순이익 합 ÷ 시가총액. PER(주가수익비율)을 뒤집은 값이에요.",
           "why": "같은 이익을 더 싸게 살 수 있는 종목이 높게 나와요. E/P 10%는 PER 10배와 같아요.",
           "care": "싼 데는 이유가 있을 수 있어요. 이익이 줄고 있는지 함께 확인하세요. 적자 기업은 하위에 놓여요."},
    "netdebt_ebitda": {"one": "빚을 영업이익으로 몇 년이면 갚나",
                       "how": "(차입금·사채 − 현금성자산) ÷ 최근 4개 분기 영업이익. 감가상각비 공시가 빠진 회사가 많아 EBITDA 대신 영업이익을 씁니다.",
                       "why": "낮을수록 재무가 안전해 점수가 높아요. 현금이 빚보다 많으면 순현금으로 표시해요.",
                       "care": "영업적자면 갚을 이익이 없다는 뜻이라 최하위예요. 금융업은 빚이 영업 수단이라 적용하지 않아요."},
    "vol60": {"one": "주가가 하루하루 얼마나 출렁이나",
              "how": "최근 60거래일 일간 수익률의 표준편차.",
              "why": "낮을수록 점수가 높아요. 덜 출렁이는 종목의 장기 성과가 나쁘지 않다는 연구가 있어요.",
              "care": "변동성이 낮다고 손실이 없다는 뜻은 아니에요."},
    "ret3m": {"one": "최근 3개월 동안 주가가 덜 올랐나",
              "how": "월말 수정주가 ÷ 3개월 전 수정주가 − 1.",
              "why": "덜 올랐거나 떨어진 종목이 높은 점수를 받아요. 2016~2019년 자료에서 많이 오른 종목이 이후 더 부진했기 때문이에요.",
              "care": "떨어지는 데는 이유가 있을 수 있어요. 이익 팩터와 함께 보세요."},
    "foreign20": {"one": "외국인 투자자가 사고 있나 팔고 있나",
                  "how": "최근 20거래일 외국인 순매수 대금 합 ÷ 시가총액.",
                  "why": "회사 크기에 비해 외국인이 많이 사들인 종목이 높게 나와요.",
                  "care": "단기 수급은 빠르게 바뀌어요. 다른 팩터와 함께 보세요."},
    "ocf_assets": {"one": "장부상 이익이 실제 현금으로 들어오나",
                   "how": "최근 4개 분기 영업활동현금흐름 합 ÷ 평균 총자산.",
                   "why": "이익이 현금으로 뒷받침되는 회사가 높게 나와요.",
                   "care": "금융업은 현금흐름 구조가 달라 적용하지 않아요."},
}


def netdebt(v):
    if math.isinf(v):
        return "영업적자"
    return "순현금" if v < 0 else f"{v:,.1f}배"


def none(v):
    return None if v is None or pd.isna(v) or (isinstance(v, float) and math.isinf(v)) else float(v)


def won(v):
    if pd.isna(v):
        return "-"
    return f"{v / 1e12:,.1f}조원" if v >= 1e12 else f"{v / 1e8:,.0f}억원"


def badge(key, v, median, fin):
    """흔히 쓰는 기준과 비교한 참고 표시 (좋은 쪽인지, 문구, 기준). 점수에는 쓰지 않는다."""
    if pd.isna(v):
        return None
    if key == "roe":
        cut = 0.10 if fin else 0.15
        return v >= cut, "양호" if v >= cut else "기준 미달", f"{cut * 100:.0f}%↑"
    if key == "op_growth":
        return v >= 0.10, "성장 중" if v >= 0.10 else "소폭 증가" if v > 0 else "감소" if v < 0 else "변동 없음", "+10%↑"
    if key == "ep":
        if v <= 0:
            return False, "적자", ""
        if pd.isna(median) or median <= 0:
            return None
        ratio = median / v                        # 섹터 중앙값 대비 PER 배율
        return ratio <= 0.8, "섹터 대비 저평가" if ratio <= 0.8 else "섹터 대비 고평가" if ratio >= 1.25 else "섹터 평균 수준", f"PER {1 / v:,.1f}배"
    if key == "netdebt_ebitda":
        return (False, "영업적자", "") if math.isinf(v) else (True, "순현금", "") if v < 0 else None
    if key == "foreign20" and v:
        return v > 0, "순매수" if v > 0 else "순매도", ""
    if key == "ocf_assets" and v:
        return v > 0, "현금 유입" if v > 0 else "현금 유출", ""
    return None


def level(score):
    return "상위권이에요" if score >= 70 else "중간 정도예요" if score >= 40 else "하위권이에요"


def stock_record(r, date_display, n_rank, n_sector, close, median):
    fin = r["sector"] == wics.FIN
    scores = {key: none(r[f"점수_{v[0]}"]) for key, v in LABELS.items()}
    best = max((v for v in scores.values() if v is not None), default=None)
    factors = []
    for key, (col, label, fmt, prefix) in LABELS.items():
        raw, score, med = r[key], scores[key], median[key]
        fmt = fmt or netdebt
        shown = "자료 없음" if pd.isna(raw) else (prefix if not math.isinf(raw) else "") + fmt(raw)
        if pd.isna(raw) and fin and key in ("netdebt_ebitda", "ocf_assets"):
            shown = "금융 섹터는 제외"
        med_shown = "" if pd.isna(med) or score is None else fmt(med)
        b = badge(key, raw, med, fin)
        rounded = None if score is None else math.floor(score + 0.5)
        factors.append({
            "key": key, "label": label, "score": rounded, "value": none(raw), "value_display": shown, "weight": 0.125,
            "median_display": med_shown, "best": score is not None and score == best,
            "badge": b and {"good": bool(b[0]), "text": b[1], "hint": b[2]},
            "comment": f"{shown}. 이 팩터는 점수에서 빠졌어요." if score is None else
                       f"{rounded}점, 섹터 안에서 {level(score)}. 이 종목 {fmt(raw)}" + (f", 섹터 중앙값 {med_shown}." if med_shown else ".")})
    exact = {label: r[f"점수_{col}"] for col, label, *_ in LABELS.values()}      # 상·하위 30% 판정은 반올림 전 점수로
    ranked = sorted([k for k, v in exact.items() if pd.notna(v)], key=lambda k: -exact[k])
    good = [k for k in ranked if exact[k] >= 70][:3]
    bad = [k for k in reversed(ranked) if exact[k] <= 30][:3]
    score = none(r["score"])
    return {
        "code": r["code"], "name": r["name"], "sector": r["sector"], "industry": r["industry"], "date_display": date_display,
        "score": score, "score_display": "순위 제외" if score is None else f"{score:.1f}",
        "rank_all": None if score is None else int(r["rank_all"]), "rank_sector": None if score is None else int(r["rank_sector"]),
        "rank_all_display": "팩터 4개 미만" if score is None else f"전체 {n_rank}종목 중 {int(r['rank_all'])}위",
        "rank_sector_display": "" if score is None else f"섹터 {n_sector}종목 중 {int(r['rank_sector'])}위",
        "close_display": "-" if pd.isna(close) else f"{close:,.0f}원", "mktcap_display": won(r["mktcap"]),
        "strength_text": "강점: " + (", ".join(good) if good else "섹터 상위 30%에 드는 팩터 없음"),
        "n_sector": n_sector, "n_factors": len(ranked),
        "weakness_text": "약점: " + (", ".join(bad) if bad else "섹터 하위 30%에 드는 팩터 없음"),
        "factors": factors, "card": f"cards/{r['code']}.png",
    }


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def publish(date, operating, price_csv, out):
    """임시 폴더에 다 만든 뒤 한 번에 바꾼다. 중간에 실패해도 이전 달 화면이 남는다."""
    out, tmp = Path(out), Path(str(out) + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    st = pd.read_csv(Path(operating) / f"attractiveness_stocks_{date}.csv", dtype={"code": str}, encoding="utf-8-sig")
    se = pd.read_csv(Path(operating) / f"attractiveness_sectors_{date}.csv", encoding="utf-8-sig")
    px = pd.read_csv(price_csv, dtype={"일자": str, "종목코드": str}, usecols=["일자", "종목코드", "원종가"])
    close = px[px["일자"] == date].set_index("종목코드")["원종가"]
    disp = f"{date[:4]}.{date[4:6]}.{date[6:]}"
    st["name"] = st["name"].fillna(st["code"])
    ok = st[st["score"].notna()]
    n_sector = ok.groupby("sector").size()
    medians = st.groupby("sector")[list(LABELS)].median()      # 영업적자(inf)도 순서에 넣어 센다
    recs = [stock_record(r, disp, len(ok), int(n_sector.get(r["sector"], 0)), close.get(r["code"], float("nan")), medians.loc[r["sector"]])
            for r in st.to_dict("records")]
    mean = ok.groupby("sector")["score"].mean()
    for r, raw in zip(recs, st["sector"]):
        r["sector_mean"] = none(round(float(mean.get(raw, float("nan"))), 1))
    for r in recs:
        dump(tmp / "stocks" / f"{r['code']}.json", r)
        cards.stock_card(r, tmp / r["card"])
    sectors = [{"rank": int(r["순위"]), "name": r["sector"], "score": float(r["시총가중_점수"]),
                "n": int(r["종목수"]), "top3": r["상위3종목"],
                "industries": [{"name": k, "n": int(v)} for k, v in st[st["sector"] == r["sector"]]["industry"].value_counts().items()]} for r in se.to_dict("records")]
    cards.sector_card(disp, sectors, tmp / "cards" / "sectors.png")
    dump(tmp / "index.json", {
        "date": date, "date_display": disp, "weights": "8개 팩터 1/8 동일 비중", "sectors": sectors, "sector_order": wics.MAJORS, "sector_card": "cards/sectors.png", "factor_guide": GUIDE,
        "stocks": [{k: r[k] for k in ("code", "name", "sector", "industry", "score", "score_display", "rank_all", "rank_sector")} for r in recs]})
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    todo = st.loc[st["industry"] == wics.UNKNOWN, "name"]
    if len(todo):          # GitHub Actions 화면에 노란 경고로 뜬다
        print("::warning::WICS 분류가 없어 임시로 배정한 종목이 있습니다. data/wics.csv에 추가하세요: " + ", ".join(todo))
    print(f"공개 자료: 종목 {len(recs)}개, 카드 {len(recs) + 1}장 → {out}")
