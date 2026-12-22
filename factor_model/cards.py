"""카드뉴스 PNG (1080×1350): 종목 카드와 섹터 카드

publish.py가 만든 JSON 내용만 그린다. 글꼴은 fonts/의 나눔고딕(OFL)을 쓰므로 실행 환경에 한글 글꼴이 없어도 된다.
"""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent / "fonts"
W, H, M = 1080, 1350, 72
SURFACE, INK, INK2, TRACK, LINE, BLUE = "#ffffff", "#191919", "#666666", "#eef1f5", "#d9dde3", "#257de0"
DISCLAIMER = "코스피200 종목을 같은 섹터 안에서 비교한 점수이며, 투자 권유가 아닙니다."


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("NanumGothicBold.ttf" if bold else "NanumGothic.ttf")), size)


def text(d, xy, s, size, color=INK, bold=False, anchor="ls", max_w=None):
    """max_w를 넘으면 글자 크기를 줄인다. 잘리지 않게 하기 위해서다."""
    while max_w and size > 16 and font(size, bold).getlength(s) > max_w:
        size -= 2
    d.text(xy, s, font=font(size, bold), fill=color, anchor=anchor)
    return font(size, bold).getlength(s)


def bar(d, x, y, w, frac, h=20):
    """0~100 막대. 바닥 쪽은 각지고 값 쪽 끝만 둥글다."""
    d.rectangle([x, y, x + w, y + h], fill=TRACK)
    v = round(w * frac)
    if v > 0:
        d.rounded_rectangle([x, y, x + v, y + h], radius=min(4, v // 2), fill=BLUE, corners=(False, True, True, False))


def middle_line(d, x, top, bottom):
    for y in range(top, bottom, 10):
        d.line([x, y, x, min(y + 6, bottom)], fill=INK2, width=2)
    text(d, (x, top - 10), "섹터 중간 50", 20, INK2, anchor="ms")


def header(d, kicker, title, date):
    text(d, (M, 104), kicker, 30, BLUE, True)
    text(d, (W - M, 104), f"{date} 기준", 26, INK2, anchor="rs")
    text(d, (M, 184), title, 64, INK, True, max_w=W - 2 * M)


def footer(d, lines):
    d.line([M, 1236, W - M, 1236], fill=LINE, width=2)
    for i, s in enumerate(lines):
        text(d, (M, 1274 + i * 34), s, 22, INK2, max_w=W - 2 * M)


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.quantize(64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def stock_card(s, path):
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    header(d, s["sector"], s["name"], s["date_display"])
    text(d, (M, 226), f"{s['code']}  ·  종가 {s['close_display']}  ·  시가총액 {s['mktcap_display']}", 26, INK2)
    # 종합 점수
    w = text(d, (M, 372), s["score_display"], 120, INK, True)
    if s["score"] is not None:
        text(d, (M + w + 14, 372), "/ 100", 34, INK2)
    text(d, (M, 414), "종합 매력도 (8개 팩터 같은 비중)", 24, INK2)
    text(d, (W - M, 322), s["rank_all_display"], 34, INK, True, anchor="rs")
    text(d, (W - M, 372), s["rank_sector_display"], 34, INK, True, anchor="rs")
    # 팩터 막대
    x0, bw, top, step = 420, 500, 520, 76
    middle_line(d, x0 + bw // 2, top - 14, top + step * 8 - 38)
    for i, f in enumerate(s["factors"]):
        y = top + i * step
        text(d, (M, y + 12), f["label"], 28, INK, True, max_w=330)
        text(d, (M, y + 42), f["value_display"], 22, INK2, max_w=330)
        if f["score"] is None:
            text(d, (x0, y + 22), "비교에서 제외", 22, INK2)
        else:
            bar(d, x0, y + 2, bw, f["score"] / 100)
            text(d, (W - M, y + 22), f"{f['score']:.0f}", 30, INK, True, anchor="rs")
    text(d, (M, 1160), s["strength_text"], 27, INK, max_w=W - 2 * M)
    text(d, (M, 1204), s["weakness_text"], 27, INK, max_w=W - 2 * M)
    footer(d, ["막대는 같은 섹터 안 백분위 점수입니다(높을수록 좋음). 3개월 수익률은 덜 오른 종목이 높은 점수를 받습니다.", DISCLAIMER])
    save(img, path)


def sector_card(date_display, sectors, path):
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    header(d, "코스피200 섹터", "섹터별 매력도 순위", date_display)
    text(d, (M, 226), "소속 종목 종합 점수의 시가총액 가중 평균", 26, INK2)
    x0, bw, top, step = 420, 500, 300, 82
    for i, s in enumerate(sectors):
        y = top + i * step
        text(d, (M, y + 22), f"{s['rank']}", 30, INK2, True)
        text(d, (M + 50, y + 12), s["name"], 28, INK, True, max_w=280)
        text(d, (M + 50, y + 42), s["top3"], 20, INK2, max_w=290)
        bar(d, x0, y + 2, bw, s["score"] / 100)
        text(d, (W - M, y + 22), f"{s['score']:.1f}", 30, INK, True, anchor="rs")
    footer(d, ["섹터 이름 아래는 종합 점수가 높은 3종목입니다.", DISCLAIMER])
    save(img, path)
