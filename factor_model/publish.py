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

# (열 이름, 화면 이름, 원값 표시)
pct = lambda v, n=1: f"{v * 100:,.{n}f}%"
LABELS = {
    "roe": ("ROE", "ROE", pct),
    "op_growth": ("영업이익 증가율", "영업이익 증가율", lambda v: "전년 대비 " + ("+" if v > 0 else "") + pct(v, 0)),
    "ep": ("E/P", "이익수익률(E/P)", pct),
    "netdebt_ebitda": ("순차입금/EBITDA(영업이익 대체)", "순차입금/영업이익", None),
    "vol60": ("60일 변동성", "60일 변동성", lambda v: "하루 평균 " + pct(v)),
    "ret3m": ("3개월 수익률", "3개월 수익률", lambda v: ("+" if v > 0 else "") + pct(v)),
    "foreign20": ("외국인 순매수 20일", "외국인 순매수(20일)", lambda v: "시총의 " + ("+" if v > 0 else "") + pct(v, 2)),
    "ocf_assets": ("영업CF/총자산", "영업현금흐름/총자산", pct),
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


def stock_record(r, date_display, n_rank, n_sector, close):
    factors = []
    for key, (col, label, fmt) in LABELS.items():
        raw, score = r[key], none(r[f"점수_{col}"])
        shown = "자료 없음" if pd.isna(raw) else (netdebt(raw) if fmt is None else fmt(raw))
        if pd.isna(raw) and r["sector"].endswith("금융") and key in ("netdebt_ebitda", "ocf_assets"):
            shown = "금융 섹터는 제외"
        factors.append({"key": key, "label": label, "score": None if score is None else math.floor(score + 0.5), "value": none(raw), "value_display": shown, "weight": 0.125})
    exact = {label: r[f"점수_{col}"] for col, label, _ in LABELS.values()}      # 상·하위 30% 판정은 반올림 전 점수로
    ranked = sorted([k for k, v in exact.items() if pd.notna(v)], key=lambda k: -exact[k])
    good = [k for k in ranked if exact[k] >= 70][:3]
    bad = [k for k in reversed(ranked) if exact[k] <= 30][:3]
    score = none(r["score"])
    return {
        "code": r["code"], "name": r["name"], "sector": r["sector"].replace("코스피 200 ", ""), "date_display": date_display,
        "score": score, "score_display": "순위 제외" if score is None else f"{score:.1f}",
        "rank_all": None if score is None else int(r["rank_all"]), "rank_sector": None if score is None else int(r["rank_sector"]),
        "rank_all_display": "팩터 4개 미만" if score is None else f"전체 {n_rank}종목 중 {int(r['rank_all'])}위",
        "rank_sector_display": "" if score is None else f"섹터 {n_sector}종목 중 {int(r['rank_sector'])}위",
        "close_display": "-" if pd.isna(close) else f"{close:,.0f}원", "mktcap_display": won(r["mktcap"]),
        "strength_text": "강점: " + (", ".join(good) if good else "섹터 상위 30%에 드는 팩터 없음"),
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
    recs = [stock_record(r, disp, len(ok), int(n_sector.get(r["sector"], 0)), close.get(r["code"], float("nan")))
            for r in st.to_dict("records")]
    for r in recs:
        dump(tmp / "stocks" / f"{r['code']}.json", r)
        cards.stock_card(r, tmp / r["card"])
    sectors = [{"rank": int(r["순위"]), "name": r["sector"].replace("코스피 200 ", ""), "score": float(r["시총가중_점수"]),
                "n": int(r["종목수"]), "top3": r["상위3종목"]} for r in se.to_dict("records")]
    cards.sector_card(disp, sectors, tmp / "cards" / "sectors.png")
    dump(tmp / "index.json", {
        "date": date, "date_display": disp, "weights": "8개 팩터 1/8 동일 비중", "sectors": sectors, "sector_card": "cards/sectors.png",
        "stocks": [{k: r[k] for k in ("code", "name", "sector", "score", "score_display", "rank_all", "rank_sector")} for r in recs]})
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"공개 자료: 종목 {len(recs)}개, 카드 {len(recs) + 1}장 → {out}")
