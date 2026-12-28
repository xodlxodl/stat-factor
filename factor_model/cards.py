"""카드뉴스 PNG (1080×1350): 종목 카드와 섹터 카드

publish.py가 만든 JSON 내용만 그린다. 앱에서 내려받는 이미지는 app/page.html이 따로 그린다.
글꼴은 fonts/의 Noto Sans KR과 Geist(OFL)를 쓰므로 실행 환경에 한글 글꼴이 없어도 된다.
"""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent / "fonts"
W, H, M = 1080, 1350, 64
SURFACE, INK, MUTE, TRACK, LINE, ORANGE, ON = "#ffffff", "#0b0b0c", "#5b5e66", "#eef0f2", "#d3d5da", "#ff4f00", "#ffffff"
MEDIUM, BLACK, NUM = "NotoSansKR-Medium.ttf", "NotoSansKR-Black.ttf", "Geist-Bold.ttf"
DISCLAIMER = "같은 섹터 종목끼리 비교한 연구용 점수이며, 투자 권유가 아닙니다."


@lru_cache(None)
def font(size, face=MEDIUM):
    return ImageFont.truetype(str(FONTS / face), size)


def text(d, xy, s, size, color=INK, face=MEDIUM, anchor="ls", max_w=None):
    """max_w를 넘으면 글자 크기를 줄인다. 잘리지 않게 하기 위해서다. 그린 너비를 돌려준다."""
    while max_w and size > 16 and font(size, face).getlength(s) > max_w:
        size -= 2
    d.text(xy, s, font=font(size, face), fill=color, anchor=anchor)
    return font(size, face).getlength(s)


def bar(d, x, y, w, frac, h, color=INK):
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=TRACK)
    v = round(w * frac)
    if v > 0:
        d.rounded_rectangle([x, y, x + max(v, h), y + h], radius=h // 2, fill=color)


def top_block(d, kicker, date, height):
    d.rectangle([0, 0, W, height], fill=ORANGE)
    text(d, (M, 92), kicker, 32, ON, BLACK)
    text(d, (W - M, 92), f"{date} 기준", 27, ON, anchor="rs")


def footer(d, lines):
    for i, s in enumerate(lines):
        text(d, (M, 1286 + i * 34), s, 22, MUTE, max_w=W - 2 * M)


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.quantize(64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def stock_card(s, path):
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    scored = s["score"] is not None
    # 주황 머리: 섹터, 이름, 섹터 안 순위
    top_block(d, f"{s['sector']} · {s['industry']}", s["date_display"], 292)
    rank_w = 0
    if scored:
        unit = text(d, (W - M, 206), "위", 48, ON, BLACK, anchor="rs")
        rank_w = unit + 6 + text(d, (W - M - unit - 6, 206), str(s["rank_sector"]), 128, ON, NUM, anchor="rs")
        text(d, (W - M, 252), f"{s['n_sector']}개 종목 중", 27, ON, anchor="rs")
    text(d, (M, 202), s["name"], 80, ON, BLACK, max_w=W - 2 * M - rank_w - 36)
    text(d, (M, 252), f"{s['code']}  ·  종가 {s['close_display']}  ·  시가총액 {s['mktcap_display']}", 27, ON)
    # 종합점수와 섹터 평균
    if scored:
        w = text(d, (M, 402), s["score_display"], 88, INK, NUM)
        text(d, (M + w + 8, 402), "점", 30, MUTE)
        gx, gw = 390, W - M - 390
        bar(d, gx, 346, gw, s["score"] / 100, 24)
        mx = gx + round(gw * s["sector_mean"] / 100)
        d.rectangle([mx - 2, 336, mx + 2, 380], fill=ORANGE)
        text(d, (gx, 412), s["rank_all_display"], 25, MUTE)
        text(d, (W - M, 412), f"섹터 평균 {s['sector_mean']:.1f}", 25, MUTE, anchor="rs")
    else:
        text(d, (M, 388), "순위 제외", 56, INK, BLACK)
        text(d, (W - M, 388), s["rank_all_display"], 27, MUTE, anchor="rs")
    d.line([M, 446, W - M, 446], fill=LINE, width=2)
    # 팩터 막대. 주황은 이 종목의 가장 강한 팩터
    x0, bw, top, step = 420, 500, 474, 85
    for i, f in enumerate(s["factors"]):
        y = top + i * step
        text(d, (M, y + 24), f["label"], 28, INK if f["score"] is not None else MUTE, BLACK, max_w=335)
        text(d, (M, y + 57), f["value_display"], 24, MUTE, max_w=335)
        if f["score"] is None:
            text(d, (W - M, y + 41), "–", 32, MUTE, anchor="rs")
            d.rounded_rectangle([x0, y + 20, x0 + bw, y + 40], radius=10, outline=LINE, width=2)
        else:
            bar(d, x0, y + 20, bw, f["score"] / 100, 20, ORANGE if f["best"] else INK)
            text(d, (W - M, y + 42), f"{f['score']}", 34, INK, NUM, anchor="rs")
        if i < 7:
            d.line([M, y + 74, W - M, y + 74], fill=TRACK, width=2)
    d.line([M, 1150, W - M, 1150], fill=LINE, width=2)
    text(d, (M, 1194), s["strength_text"], 26, INK, max_w=W - 2 * M)
    text(d, (M, 1234), s["weakness_text"], 26, INK, max_w=W - 2 * M)
    footer(d, ["막대는 섹터 안 백분위(0~100), 주황색은 가장 강한 팩터입니다. 3개월 수익률은 덜 오를수록 높은 점수입니다.", DISCLAIMER])
    save(img, path)


def sector_card(date_display, sectors, path):
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    top_block(d, "코스피200", date_display, 292)
    text(d, (M, 202), "섹터별 매력도 순위", 80, ON, BLACK)
    text(d, (M, 252), "소속 종목 종합점수의 시가총액 가중 평균", 27, ON)
    x0, bw, top, step = 500, 400, 326, 83
    for i, s in enumerate(sectors):
        y = top + i * step
        text(d, (M, y + 42), f"{s['rank']}", 36, ORANGE if i == 0 else MUTE, NUM)
        text(d, (M + 62, y + 26), s["name"], 29, INK, BLACK, max_w=360)
        text(d, (M + 62, y + 58), s["top3"], 21, MUTE, max_w=360)
        bar(d, x0, y + 20, bw, s["score"] / 100, 20, ORANGE if i == 0 else INK)
        text(d, (W - M, y + 42), f"{s['score']:.1f}", 34, INK, NUM, anchor="rs")
        if i < len(sectors) - 1:
            d.line([M, y + 74, W - M, y + 74], fill=TRACK, width=2)
    footer(d, ["섹터 이름 아래는 종합점수가 높은 3종목입니다.", DISCLAIMER])
    save(img, path)
