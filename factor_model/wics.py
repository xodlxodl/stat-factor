"""WICS(와이즈에프앤 산업분류) 대분류·중분류: 운영 점수와 앱에서 쓰는 섹터

data/wics.csv에 종목별 분류를 적어 둔다. 공식 사이트(wiseindex.com)가 해외 접속을 끊어 GitHub Actions에서는 받을 수 없으므로,
코스피200에 새 종목이 들어오거나 분류가 바뀌면 이 파일을 고친다.
파일에 없는 종목은 코스피200 섹터에서 가까운 대분류로 임시 배정하고 중분류를 "확인 필요"로 적는다.
학습 데이터와 v3 그림자 운용은 비교가 끊기지 않도록 기존 코스피200 섹터를 그대로 쓴다.
"""
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parent.parent / "data" / "wics.csv"
MAJORS = ["에너지", "소재", "산업재", "경기관련소비재", "필수소비재", "건강관리", "금융", "IT", "커뮤니케이션서비스", "유틸리티"]
FIN = "금융"
UNKNOWN = "확인 필요"
NEAREST = {"에너지/화학": "소재", "철강/소재": "소재", "건설": "산업재", "중공업": "산업재", "산업재": "산업재", "경기소비재": "경기관련소비재",
           "생활소비재": "필수소비재", "헬스케어": "건강관리", "금융": "금융", "정보기술": "IT", "커뮤니케이션서비스": "커뮤니케이션서비스"}


def load(path=PATH):
    return pd.read_csv(path, dtype=str).set_index("종목코드")


def assign(codes, kospi_sectors, table=None):
    """(대분류, 중분류, 파일에 없는 종목). codes와 kospi_sectors는 같은 순서의 Series다."""
    table = load() if table is None else table
    major, middle = codes.map(table["대분류"]), codes.map(table["중분류"])
    missing = list(codes[major.isna()])
    near = kospi_sectors.str.replace("코스피 200 ", "", regex=False).map(NEAREST)
    return major.fillna(near).fillna("산업재"), middle.fillna(UNKNOWN), missing
