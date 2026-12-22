"""
2016년 확장판 (2026-12-21). 원본 collect_factor_data.py는 그대로 두고 이 파일을 새로 만든다.
설치: python -m pip install requests pandas openpyxl beautifulsoup4 pykrx
실행: python collect_factor_data_2016.py --init        # 폴더·양식·api_keys.example.json 생성
      python collect_factor_data_2016.py --self-test   # 네트워크 없이 검산
      python collect_factor_data_2016.py               # 전체 수집 (DART 한도 때문에 2~3일에 나눠 재실행)
      python collect_factor_data_2016.py --stage universe|dart|krx|flows|ftc|manual

"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 1. 인증키: 코드에 적지 않고 환경변수 또는 스크립트 옆 api_keys.json에서 읽는다.
#    api_keys.json 예시는 --init 실행 시 api_keys.example.json으로 만들어진다.
KEY_ENV = {
    "dart": "DART_API_KEY",
    "krx": "KRX_API_KEY",
    "data_go_kr": "DATA_GO_KR_API_KEY",
    "krx_id": "KRX_ID",
    "krx_pw": "KRX_PW",
}
KEY_FILE = Path(__file__).resolve().parent / "api_keys.json"


def load_keys(path=KEY_FILE):
    """환경변수가 우선이고, 없으면 api_keys.json 값을 쓴다. 앞뒤 공백·줄바꿈은 제거한다."""
    stored = {}
    if Path(path).exists():
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = {}
    for name, env in KEY_ENV.items():
        keys[name] = str(os.getenv(env) or stored.get(name) or "").strip()
    return keys

# 2. 수집 범위
# 시작일은 START_DATE 하나만 바꾸면 주가·재무·공시·구성이력·수급이 모두 따라간다.
START_DATE = "20160101"
END_DATE = "20261130"
# 60일 변동성·3개월 수익률·20일 수급을 START_DATE 첫 달부터 계산하려면 가격은 6개월 앞서 받아야 한다.
PRICE_WARMUP_MONTHS = 6
PRICE_START = (pd.Timestamp(START_DATE) - pd.DateOffset(months=PRICE_WARMUP_MONTHS)).strftime("%Y%m%d")
PRICE_END = END_DATE
# 영업이익 증가율(전년동기 대비)을 START_DATE부터 계산하려면 재무는 1년 앞서 받아야 한다.
FINANCE_START_YEAR = int(START_DATE[:4]) - 1   # DART 재무 API는 2015년 사업연도부터 제공
FINANCE_END_YEAR = 2026
FINANCE_END_QUARTER = 3
DISCLOSURE_START = f"{FINANCE_START_YEAR}0101"
# 수집 대상: "kospi200"이면 START_DATE 이후 한 번이라도 코스피200에 편입된 전 종목, "targets"면 TARGETS만.
UNIVERSE_MODE = "kospi200"
KOSPI200_INDEX_CODE = "1028"
KOSPI200_SECTOR_WORDS = ["커뮤니케이션서비스", "건설", "중공업", "철강", "에너지", "정보기술", "금융",
                         "경기소비재", "생활소비재", "산업재", "헬스케어"]
COLLECT_KRX_INDEX = True      # KRX OpenAPI 지수 서비스(코스피 시리즈 일별시세) 승인 필요
COLLECT_FOREIGN_FLOW = True   # pykrx + KRX 정보데이터시스템 로그인(KRX_ID/KRX_PW) 필요
PYKRX_INTERVAL_SECONDS = 0.5
FTC_PRESENTN_YM = "202606"
USE_PUBLIC_YM_API = False  # 해당 서비스(15091910)를 추가 활용신청한 경우 True.
DOWNLOAD_EVENT_DOCUMENTS = True
DOWNLOAD_MISMATCHED_FIRST_REPORTS = True
REQUEST_INTERVAL_SECONDS = 0.35
KRX_DAILY_REQUEST_LIMIT = 9000
TIMEOUT_SECONDS = 60

TARGETS = [
    ("010950", "S-Oil"), ("015760", "한국전력"),
    ("004020", "현대제철"), ("005490", "POSCO홀딩스"),
    ("010140", "삼성중공업"), ("006400", "삼성SDI"),
    ("012330", "현대모비스"), ("005380", "현대차"),
    ("000660", "SK하이닉스"), ("018260", "삼성SDS"),
    ("105560", "KB금융"), ("032830", "삼성생명"),
    ("033780", "KT&G"), ("066570", "LG전자"),
    ("000100", "유한양행"), ("068270", "셀트리온"),
    ("017670", "SK텔레콤"), ("035420", "NAVER"),
]
OPTIONAL_TARGETS = [
    ("051910", "LG화학"), ("034020", "두산에너빌리티"),
    ("028260", "삼성물산"), ("034730", "SK"), ("006800", "미래에셋증권"),
]
REPORTS = [(1, "11013"), (2, "11012"), (3, "11014"), (4, "11011")]
DART_BASE = "https://opendart.fss.or.kr/api/"
KRX_BASE = "https://data-dbg.krx.co.kr/svc/apis/sto/"
KRX_IDX_BASE = "https://data-dbg.krx.co.kr/svc/apis/"
FTC_BASE = "https://apis.data.go.kr/1130000/"
EVENT_WORDS = re.compile("합병|분할|병합|주식교환|주식이전|감자|자본감소|재상장")


# 3. 공통 입출력과 통신
TEMPLATES = {
    "kospi200_history": ["기준일", "종목코드", "종목명", "출처"],
    "krics": ["기준일", "종목코드", "섹터", "산업군", "출처"],
    "adjusted_prices": ["일자", "종목코드", "수정종가", "출처"],
    "preferred_map": ["보통주코드", "우선주코드", "확인여부", "출처"],
    "preferred_review": ["보통주코드", "전체기간확인", "우선주없음", "출처"],
    "holding_master": ["공개년월", "지주회사명", "법인등록번호", "구분", "상장여부", "출처"],
    "corporate_events_verified": ["종목코드", "접수번호", "효력일", "종류", "비율", "근거", "확인여부"],
}
ACCOUNTS = {
    "지배주주지분": (["ifrs-full_EquityAttributableToOwnersOfParent"],
                  ["지배기업의소유주에게귀속되는자본", "지배기업소유주지분", "지배주주지분"], ["BS"]),
    "자산총계": (["ifrs-full_Assets"], ["자산총계", "총자산"], ["BS"]),
    "부채총계": (["ifrs-full_Liabilities"], ["부채총계", "총부채"], ["BS"]),
    "당기순이익": (["ifrs-full_ProfitLoss"], ["당기순이익", "당기순이익손실", "분기순이익", "반기순이익"], ["IS", "CIS"]),
    "영업현금흐름": (["ifrs-full_CashFlowsFromUsedInOperatingActivities"],
                  ["영업활동현금흐름", "영업활동으로인한현금흐름"], ["CF"]),
    "영업이익": (["dart_OperatingIncomeLoss"], ["영업이익", "영업이익손실"], ["IS", "CIS"]),
    "지배주주순이익": (["ifrs-full_ProfitLossAttributableToOwnersOfParent"],
                  ["지배기업의소유주에게귀속되는당기순이익", "지배기업소유주지분"], ["IS", "CIS"]),
    # 순차입금/EBITDA용 계정. 감가상각비는 현금흐름표 조정항목에서 먼저 찾는다.
    "감가상각비": (["ifrs-full_AdjustmentsForDepreciationExpense", "ifrs-full_DepreciationExpense"],
               ["감가상각비"], ["CF", "IS", "CIS"]),
    "무형자산상각비": (["ifrs-full_AdjustmentsForAmortisationExpense", "ifrs-full_AmortisationExpense"],
                 ["무형자산상각비"], ["CF", "IS", "CIS"]),
    "감가상각비및상각비": (["ifrs-full_AdjustmentsForDepreciationAndAmortisationExpense",
                    "ifrs-full_DepreciationAndAmortisationExpense"],
                   ["감가상각비와무형자산상각비", "감가상각비및무형자산상각비", "감가상각비및상각비"], ["CF", "IS", "CIS"]),
    "사용권자산상각비": ([], ["사용권자산상각비", "사용권자산감가상각비"], ["CF", "IS", "CIS"]),
    "단기차입금": (["ifrs-full_ShortTermBorrowings"], ["단기차입금"], ["BS"]),
    "유동성장기부채": (["ifrs-full_CurrentPortionOfLongtermBorrowings"],
                 ["유동성장기부채", "유동성장기차입금", "유동성사채"], ["BS"]),
    "장기차입금": (["dart_LongTermBorrowingsGross", "ifrs-full_LongtermBorrowings"], ["장기차입금"], ["BS"]),
    "사채": (["dart_BondsIssued"], ["사채"], ["BS"]),
    "유동리스부채": (["ifrs-full_CurrentLeaseLiabilities"], ["유동리스부채"], ["BS"]),
    "비유동리스부채": (["ifrs-full_NoncurrentLeaseLiabilities"], ["비유동리스부채"], ["BS"]),
    "현금및현금성자산": (["ifrs-full_CashAndCashEquivalents"], ["현금및현금성자산"], ["BS"]),
    "단기금융상품": (["dart_ShortTermDepositsNotClassifiedAsCashEquivalents"], ["단기금융상품"], ["BS"]),
}
# 국면 판단용이 아닌 '있으면 좋은' 계정은 없어도 누락사유에 남기지 않는다(금융업·무차입 기업은 원래 없음).
OPTIONAL_ACCOUNTS = {"감가상각비", "무형자산상각비", "감가상각비및상각비", "사용권자산상각비", "단기차입금",
                     "유동성장기부채", "장기차입금", "사채", "유동리스부채", "비유동리스부채", "단기금융상품"}

GUIDE = f"""# 팩터 데이터 수집기 사용안내 (2016년 확장판)

## 1. 인증키
코드에 키를 적지 않습니다. 아래 둘 중 하나로 넣습니다.
- 환경변수: DART_API_KEY, KRX_API_KEY, DATA_GO_KR_API_KEY, KRX_ID, KRX_PW
- 스크립트 옆 api_keys.json (api_keys.example.json을 복사해 값 입력. 공유 폴더에 올리지 마세요)

| 키 | 용도 |
|---|---|
| dart | DART OpenAPI: 재무제표, 공시목록 |
| krx | KRX Data Marketplace OpenAPI: 일별 주가·시총(주식), 코스피 시리즈 지수(지수 서비스 별도 신청) |
| data_go_kr | 공공데이터포털: 공정위 지주회사 자료 |
| krx_id / krx_pw | KRX 정보데이터시스템 로그인: pykrx로 코스피200 구성이력·섹터, 종목별 투자자 순매수 |

## 2. 수집 범위
- 시작일 START_DATE={START_DATE} 하나로 모든 범위가 정해집니다.
  - 구성이력: START_DATE부터 월말
  - 주가·지수·수급: 계산 준비 기간 {PRICE_WARMUP_MONTHS}개월을 더해 {PRICE_START}부터
  - 재무·공시: 전년 동기 증가율을 위해 {FINANCE_START_YEAR}년부터 (DART 재무 API 제공 시작 연도)
- 대상: {START_DATE} 이후 한 번이라도 코스피200에 편입된 모든 종목(UNIVERSE_MODE="kospi200").

## 3. 실행 순서와 소요
1. --stage universe : 월말 코스피200·섹터지수 구성종목 (약 1,700회 호출)
2. --stage dart     : 약 400종목 x 47개 분기. DART 일일 한도(2만 건)를 넘으므로 한도 오류가 나면 다음날 같은 명령으로 재실행. 캐시 덕분에 이어서 받습니다.
3. --stage krx      : 거래일마다 주식·지수 각 1회 (약 5,400회). KRX_DAILY_REQUEST_LIMIT={KRX_DAILY_REQUEST_LIMIT}
4. --stage flows    : 종목 x 연도별 투자자 순매수 (약 4,500회)
5. --stage ftc / manual
옵션 없이 실행하면 위 순서대로 모두 실행합니다.

## 4. 주요 산출물(csv 폴더)
- 01_코스피200구성이력_자동, 02_코스피200섹터_자동
- 06_팩터계정_wide: 종목·분기별 자본, 순이익, 영업이익, 영업현금흐름, 총자산, 감가상각비, 차입금, 현금, 공시 후 첫 거래일(available_date)
- 07_일별주가시총: 원종가, 수정종가(KRX 기준가 연결), 시가총액, 거래대금
- 10_종목별투자자순매수: 외국인·기관·개인 순매수 금액(원)
- 11_코스피200지수일별: 코스피200과 섹터지수 일별
- 누락사유, 수집점검표
"""


def month_end_range(start, end):
    try:
        return pd.date_range(start, end, freq="ME")
    except ValueError:  # pandas 2.2 미만
        return pd.date_range(start, end, freq="M")


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def code6(value):
    v = str(value).strip()
    if re.fullmatch(r"\d{1,6}", v):
        return v.zfill(6)
    if re.fullmatch(r"[0-9A-Z]{6}", v):
        return v
    raise ValueError("종목코드는 6자리 단축코드여야 합니다")


def date8(value):
    v = str(value).strip()
    if re.fullmatch(r"\d{8}", v):
        return datetime.strptime(v, "%Y%m%d").strftime("%Y%m%d")
    return pd.Timestamp(v).strftime("%Y%m%d")


def amount(value):
    s = str(value or "").strip().replace(",", "").replace(" ", "")
    if s in ("", "-", "None", "nan"):
        return None
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return None


def frame(rows, columns=None):
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns or ["상태"])


def safe_text(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def norm_name(s):
    return re.sub(r"[^0-9A-Za-z가-힣]", "", str(s)).lower()


def parse_ftc(content):
    root = ET.fromstring(content)
    for e in root.iter():
        e.tag = e.tag.split("}")[-1]
    status = root.findtext(".//resultCode") or root.findtext(".//returnReasonCode")
    if status not in ("00", "000", "0"):
        raise RuntimeError("공정위 응답 오류 코드=" + str(status))
    rows = []

    def walk(node, inherited):
        scalar = {c.tag: (c.text or "").strip() for c in node if len(c) == 0}
        context = dict(inherited)
        for key in ("jurirno", "unityGrupNm", "fnncSeNm", "bizrno", "jobSeCode"):
            if scalar.get(key):
                context[key] = scalar[key]
        if "cdpnyNm" in scalar or "othbcYm" in scalar:
            rows.append({**context, **scalar})
        for child in node:
            if len(child):
                walk(child, context)

    walk(root, {})
    total = root.findtext(".//totalCount")
    return rows, int(total) if total and total.isdigit() else None


class Collector:
    def __init__(self, root, args):
        self.root = Path(root)
        self.args = args
        for folder in ("input", "raw", "csv", "raw/documents"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        self.tables = {}
        self.issues = []
        self.checks = []
        self.blocked = set()
        self.keys = load_keys()
        self.keys["data_go_kr"] = unquote(self.keys["data_go_kr"])
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.targets = TARGETS + (OPTIONAL_TARGETS if args.include_optional else [])
        if args.targets:
            self.targets = [(code6(x), "") for x in args.targets.split(",")]
        self.target_codes = {x[0] for x in self.targets}
        # universe: 구성이력 단계에서 채워진다. 그 전에는 핵심 대상 종목만.
        self.universe = dict(self.targets)
        self.sector_rows = []
        self.calendar = []
        self.krx_failed_dates = []
        self.used_cache = 0
        self.calls = 0
        self.create_templates()

    def create_templates(self):
        (self.root / "사용안내.md").write_text(GUIDE, encoding="utf-8")
        example = KEY_FILE.with_name("api_keys.example.json")
        if not example.exists():
            example.write_text(json.dumps({k: "" for k in KEY_ENV}, ensure_ascii=False, indent=2), encoding="utf-8")
        for name, cols in TEMPLATES.items():
            path = self.root / "input" / (name + ".csv")
            if not path.exists() and not path.with_suffix(".xlsx").exists():
                pd.DataFrame(columns=cols).to_csv(path, index=False, encoding="utf-8-sig")

    def issue(self, category, subject, reason):
        self.issues.append({"구분": category, "대상": str(subject), "사유": str(reason), "기록시각": stamp()})
        print(f"  [확인필요] {category}: {subject}: {reason}")

    def check(self, number, name, status, detail):
        self.checks.append({"요청번호": number, "자료명": name, "상태": status, "설명": detail})

    def put(self, name, rows, columns=None):
        self.tables[name] = rows if isinstance(rows, pd.DataFrame) else frame(rows, columns)

    def read_input(self, name):
        path = self.root / "input" / (name + ".csv")
        xp = path.with_suffix(".xlsx")
        if xp.exists() and path.exists():
            self.issue("입력", name, "CSV와 XLSX가 함께 있음. 하나만 남겨야 함")
            return pd.DataFrame(columns=TEMPLATES[name])
        try:
            df = pd.read_excel(xp, dtype=str, keep_default_na=False) if xp.exists() else pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            required = TEMPLATES[name]
            if any(c not in df.columns for c in required):
                raise ValueError("필수 컬럼: " + ", ".join(required))
            df = df[required].copy()
            for c in required:
                df[c] = df[c].astype(str).str.strip()
            df = df.loc[~df.eq("").all(axis=1)].copy()
            for c in [x for x in required if x.endswith("코드")]:
                df[c] = df[c].map(code6)
            for c in ("기준일", "일자", "효력일"):
                if c in df:
                    df[c] = df[c].map(lambda x: date8(x) if x else "")
            if "공개년월" in df and not df["공개년월"].str.fullmatch(r"\d{6}").all():
                raise ValueError("공개년월은 YYYYMM 6자리")
            if "법인등록번호" in df:
                df["법인등록번호"] = df["법인등록번호"].str.replace("-", "", regex=False)
                if not df["법인등록번호"].str.fullmatch(r"\d{13}").all():
                    raise ValueError("법인등록번호는 문자 13자리")
            return df
        except Exception as e:
            self.issue("입력", name, type(e).__name__ + ": " + str(e))
            return pd.DataFrame(columns=TEMPLATES[name])

    def key_ready(self, provider):
        key = self.keys[provider]
        if not key or key.startswith("여기에_"):
            self.issue("인증", provider, f"환경변수 {KEY_ENV[provider]} 또는 api_keys.json에 인증키 필요")
            return False
        return True

    def request(self, provider, endpoint, params=None, binary=False):
        params = dict(params or {})
        ident = json.dumps([provider, endpoint, params], sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(ident.encode()).hexdigest()
        folder = self.root / "raw" / provider
        folder.mkdir(exist_ok=True)
        path = folder / (digest + (".bin" if binary else ".body"))
        meta_path = folder / (digest + ".json")
        if not self.args.refresh and path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("valid_cache"):
                self.used_cache += 1
                return path.read_bytes(), meta["collected_at"]
        if provider in self.blocked:
            raise RuntimeError(provider + " 호출 중지 상태: 인증/한도 오류를 해결한 뒤 재실행")
        base = {"dart": DART_BASE, "krx": KRX_BASE, "data_go_kr": FTC_BASE}[provider]
        if provider == "krx" and endpoint.startswith("idx/"):
            base = KRX_IDX_BASE
        sent = dict(params)
        headers = {}
        if provider == "dart":
            sent["crtfc_key"] = self.keys[provider]
        elif provider == "krx":
            headers["AUTH_KEY"] = self.keys[provider]
            self.krx_budget()
        else:
            sent["ServiceKey"] = self.keys[provider]
        time.sleep(REQUEST_INTERVAL_SECONDS)
        try:
            response = self.session.get(base + endpoint, params=sent, headers=headers, timeout=TIMEOUT_SECONDS)
        except requests.RequestException as e:
            raise RuntimeError(provider + " 통신실패: " + type(e).__name__) from None
        self.calls += 1
        when = stamp()
        meta = {"provider": provider, "endpoint": endpoint, "params": params, "collected_at": when,
                "http_status": response.status_code, "valid_cache": False}
        path.write_bytes(response.content)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if response.status_code != 200:
            if response.status_code in (401, 403, 429):
                self.blocked.add(provider)
            raise RuntimeError(provider + " HTTP " + str(response.status_code) + "; 키/개별서비스 승인/한도 확인")
        content = response.content
        valid = False
        if provider == "dart":
            if binary and zipfile.is_zipfile(io.BytesIO(content)):
                valid = True
            else:
                try:
                    data = response.json()
                except ValueError:
                    try:
                        data = {e.tag: e.text for e in ET.fromstring(content)}
                    except ET.ParseError:
                        raise RuntimeError("DART 응답이 JSON/XML/ZIP이 아님") from None
                status = data.get("status")
                if status in ("010", "011", "012", "020", "901"):
                    self.blocked.add(provider)
                if status not in ("000", "013"):
                    raise RuntimeError("DART 오류 코드=" + str(status))
                valid = status == "000"
        elif provider == "krx":
            try:
                data = response.json()
            except ValueError:
                raise RuntimeError("KRX 응답이 JSON이 아님; 승인/주소/점검 확인") from None
            if "OutBlock_1" not in data or not isinstance(data["OutBlock_1"], list):
                self.blocked.add(provider)
                raise RuntimeError("KRX OutBlock_1 없음; 서비스 승인/키/한도 확인")
            valid = bool(data["OutBlock_1"])
        else:
            try:
                records, _ = parse_ftc(content)
                valid = bool(records)
            except RuntimeError as e:
                if any("=" + x in str(e) for x in ("20", "22", "29", "30", "31")):
                    self.blocked.add(provider)
                raise
        meta["valid_cache"] = valid
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return content, when

    def krx_budget(self):
        path = self.root / "raw" / "krx_daily_count.json"
        day = datetime.now().strftime("%Y%m%d")
        data = json.loads(path.read_text()) if path.exists() else {}
        count = int(data.get(day, 0))
        if count >= KRX_DAILY_REQUEST_LIMIT:
            self.blocked.add("krx")
            raise RuntimeError("설정한 KRX 일일 요청 한도 도달; 다음날 같은 명령으로 재실행")
        data[day] = count + 1
        path.write_text(json.dumps(data), encoding="utf-8")

    def dart_json(self, endpoint, params):
        content, when = self.request("dart", endpoint, params)
        return json.loads(content), when

    def disclosure_list(self, corp, start, end, kind=None):
        out = []
        page = 1
        while True:
            params = {"corp_code": corp, "bgn_de": start, "end_de": end,
                      "last_reprt_at": "N", "sort": "date", "sort_mth": "asc", "page_count": 100, "page_no": page}
            if kind:
                params["pblntf_ty"] = kind  # A=정기공시. 비핵심 종목은 최초 보고서 접수일 확인용으로만 받는다.
            data, when = self.dart_json("list.json", params)
            if data.get("status") == "013":
                break
            rows = data.get("list", [])
            out.extend([{**r, "collected_at": when} for r in rows])
            if page >= int(data.get("total_page", 1)):
                break
            page += 1
        return out

    def document(self, rcept):
        content, _ = self.request("dart", "document.xml", {"rcept_no": rcept}, binary=True)
        if not zipfile.is_zipfile(io.BytesIO(content)):
            raise RuntimeError("공시원문 ZIP 없음")
        path = self.root / "raw" / "documents" / (rcept + ".zip")
        if not path.exists() or self.args.refresh:
            path.write_bytes(content)
        return content, str(path.relative_to(self.root))

# 3-1. 코스피200 구성이력·섹터 (pykrx, KRX 정보데이터시스템 로그인 필요)
    def pykrx(self):
        """KRX_ID/KRX_PW를 환경변수로 넘긴 뒤 pykrx를 불러온다(pykrx는 import 시점에 환경변수를 읽음)."""
        if getattr(self, "_pykrx", None) is not None:
            return self._pykrx
        if not (self.keys.get("krx_id") and self.keys.get("krx_pw")):
            raise RuntimeError("KRX 정보데이터시스템 계정(KRX_ID/KRX_PW)이 없음; 구성이력·외국인 수급은 로그인 필요")
        os.environ["KRX_ID"], os.environ["KRX_PW"] = self.keys["krx_id"], self.keys["krx_pw"]
        try:
            from pykrx import stock
        except ImportError:
            raise RuntimeError("pykrx 미설치: python -m pip install pykrx") from None
        self._pykrx = stock
        return stock

    def cached_call(self, name, params, func):
        """pykrx 호출 결과를 raw/pykrx에 JSON으로 저장해 재실행 때 다시 받지 않는다."""
        ident = json.dumps([name, params], sort_keys=True, ensure_ascii=False)
        path = self.root / "raw" / "pykrx" / (hashlib.sha256(ident.encode()).hexdigest() + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.args.refresh and path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("valid"):
                self.used_cache += 1
                return saved["data"], saved["collected_at"]
        time.sleep(PYKRX_INTERVAL_SECONDS)
        data = func()
        self.calls += 1
        when = stamp()
        path.write_text(json.dumps({"call": name, "params": params, "collected_at": when,
                                    "valid": bool(data), "data": data}, ensure_ascii=False), encoding="utf-8")
        return data, when

    def collect_universe(self):
        if UNIVERSE_MODE != "kospi200" or self.args.targets:
            self.check(1, "코스피200 구성 이력", "생략", "UNIVERSE_MODE=targets 또는 --targets 지정")
            return
        print("[구성이력] 코스피200 및 코스피200 섹터지수 월말 구성종목")
        try:
            stock = self.pykrx()
            names, _ = self.cached_call("index_names", {"date": END_DATE}, lambda: {
                t: stock.get_index_ticker_name(t) for t in stock.get_index_ticker_list(END_DATE, market="KOSPI")})
        except Exception as e:
            self.issue("구성이력", "pykrx", str(e))
            self.check(1, "코스피200 구성 이력", "실패", "input/kospi200_history.csv 수동 입력으로 대체 가능")
            return
        sectors = {}
        for code, name in names.items():
            compact = name.replace(" ", "")
            if not compact.startswith("코스피200") or compact == "코스피200":
                continue
            word = next((w for w in KOSPI200_SECTOR_WORDS if w in compact), None)
            if word and not re.search("레버리지|인버스|TR|동일가중|커버드|선물", compact):
                sectors[code] = name
        if len(sectors) < len(KOSPI200_SECTOR_WORDS):
            self.issue("구성이력", "섹터지수", f"섹터지수 {len(sectors)}개만 확인: {sorted(sectors.values())}")
        month_ends = month_end_range(START_DATE, END_DATE)
        members, sector_rows = [], []
        for month_end in month_ends:
            day = month_end.strftime("%Y%m%d")
            try:
                day = self.last_trading_day(stock, month_end)
                codes, when = self.cached_call("pdf", {"index": KOSPI200_INDEX_CODE, "date": day},
                    lambda: list(stock.get_index_portfolio_deposit_file(KOSPI200_INDEX_CODE, day)))
                if len(codes) != 200:
                    self.issue("구성이력", day, f"코스피200 구성종목 {len(codes)}개(200 아님)")
                members.extend({"기준일": day, "종목코드": code6(c), "종목명": "", "출처": "pykrx 지수구성종목(월말)",
                                "collected_at": when} for c in codes)
                for idx, sname in sectors.items():
                    scodes, when = self.cached_call("pdf", {"index": idx, "date": day},
                        lambda: list(stock.get_index_portfolio_deposit_file(idx, day)))
                    sector_rows.extend({"기준일": day, "종목코드": code6(c), "섹터": sname, "산업군": "",
                                        "출처": "pykrx " + idx, "collected_at": when} for c in scodes)
            except Exception as e:
                self.issue("구성이력", day, str(e))
            if month_end.month == 12:
                print(f"[구성이력] {month_end.year}년 완료, 누적 {len(members)}행")
        manual = self.read_input("kospi200_history")
        hist = pd.concat([pd.DataFrame(members), manual], ignore_index=True) if len(manual) else pd.DataFrame(members)
        self.put("01_코스피200구성이력_자동", members)
        self.put("02_코스피200섹터_자동", sector_rows)
        self.sector_rows = sector_rows
        if len(hist):
            for c in sorted(set(hist["종목코드"])):
                self.universe.setdefault(c, "")
        dup = pd.DataFrame(sector_rows)
        if len(dup) and dup.duplicated(["기준일", "종목코드"]).any():
            self.issue("섹터", "중복", "한 종목이 같은 달 두 섹터지수에 동시 편입; 02_코스피200섹터_자동 확인")
        self.check(1, "코스피200 구성 이력", "자동수집" if members else "미수집",
                   f"월말 {len(month_ends)}회 / 누적 고유종목 {len(self.universe)}개")
        self.check(2, "코스피200 섹터", "자동수집" if sector_rows else "미수집", f"섹터지수 {len(sectors)}개 기준")

    def last_trading_day(self, stock, month_end):
        """월말 이전 가장 가까운 거래일. pykrx의 휴일 대체 기능이 실패하는 경우가 있어 직접 찾는다."""
        for back in range(0, 10):
            day = (month_end - pd.Timedelta(days=back))
            if day.weekday() >= 5:
                continue
            day = day.strftime("%Y%m%d")
            codes, _ = self.cached_call("pdf", {"index": KOSPI200_INDEX_CODE, "date": day},
                lambda: list(stock.get_index_portfolio_deposit_file(KOSPI200_INDEX_CODE, day)))
            if codes:
                return day
        raise RuntimeError("월말 직전 10일 안에 코스피200 구성종목 응답 없음")

    def shard_items(self, items):
        """--shard k/n이면 종목코드 순서로 n등분한 k번째 묶음만 남긴다."""
        shard = getattr(self.args, "shard", None)
        if not shard:
            return items
        k, n = (int(x) for x in shard.split("/"))
        return [x for i, x in enumerate(sorted(items)) if i % n == k - 1]

    def load_universe(self):
        """이전 실행에서 저장한 구성이력으로 universe를 복원한다(--stage dart 단독 실행 대비)."""
        if UNIVERSE_MODE != "kospi200" or self.args.targets or len(self.universe) > len(self.targets):
            return
        p = self.root / "csv" / "01_코스피200구성이력_자동.csv"
        if p.exists():
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            if "종목코드" in df:
                for c in df["종목코드"]:
                    self.universe.setdefault(code6(c), "")
        if len(self.universe) == len(self.targets):
            self.issue("유니버스", "코스피200", "구성이력이 없어 핵심 18종목만 수집; --stage universe 먼저 실행")

# 3-2. 종목별 투자자 순매수 (pykrx)
    def collect_flows(self):
        if not COLLECT_FOREIGN_FLOW:
            return
        print("[수급] 종목별 외국인·기관·개인 순매수 금액(일별)")
        self.load_universe()
        try:
            stock = self.pykrx()
        except Exception as e:
            self.issue("수급", "pykrx", str(e))
            self.check(10, "외국인 순매수", "실패", "pykrx/KRX 로그인 확인")
            return
        rows = []
        years = range(int(PRICE_START[:4]), int(END_DATE[:4]) + 1)
        for n, code in enumerate(self.shard_items(self.universe), 1):
            for year in years:
                start, end = max(PRICE_START, f"{year}0101"), min(END_DATE, f"{year}1231")
                try:
                    data, when = self.cached_call("trading_value", {"code": code, "start": start, "end": end},
                        lambda: trading_records(stock.get_market_trading_value_by_date(start, end, code)))
                except Exception as e:
                    self.issue("수급", f"{code}/{year}", str(e))
                    continue
                for r in data:
                    rows.append({"일자": date8(r.get("날짜")), "종목코드": code,
                                 "외국인순매수금액": r.get("외국인합계"), "기관순매수금액": r.get("기관합계"),
                                 "개인순매수금액": r.get("개인"), "기타법인순매수금액": r.get("기타법인"),
                                 "출처": "pykrx 투자자별 거래실적(순매수 금액)", "collected_at": when})
            if n % 20 == 0:
                print(f"[수급] {n}/{len(self.universe)} 종목, {len(rows)}행")
        self.put("10_종목별투자자순매수", rows)
        self.check(10, "외국인 순매수", "수집" if rows else "미수집", f"{len(self.universe)}종목 / {len(rows)}행 / 단위: 원")

# 4. DART 고유번호·기업개황·재무·이벤트
    def collect_dart(self):
        if not self.key_ready("dart"):
            return
        self.load_universe()
        print(f"[DART] 고유번호 및 기업별 자료: {len(self.universe)}개 종목, {FINANCE_START_YEAR}년~")
        try:
            content, when = self.request("dart", "corpCode.xml", binary=True)
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                name = next(n for n in z.namelist() if n.lower().endswith(".xml"))
                root = ET.fromstring(z.read(name))
            mapping = [{c.tag: (c.text or "").strip() for c in e} for e in root.findall("list")]
            mapping = [dict(r, collected_at=when) for r in mapping if r.get("stock_code")]
            self.put("04_DART고유번호", mapping)
            by_stock = {r["stock_code"]: r for r in mapping}
        except Exception as e:
            self.issue("DART", "고유번호", str(e))
            return
        companies, accounts, selected, candidates, all_disclosures, events, snippets, inventory = [], [], [], [], [], [], [], []
        for stock, target_name in self.shard_items(self.universe.items()):
            core = stock in self.target_codes
            if "dart" in self.blocked:
                self.issue("DART", stock, "인증/한도 오류로 후속 종목 미수집; 다음날 재실행하면 캐시 이후부터 이어서 수집")
                continue
            print(f"[DART] {stock} {target_name}")
            entry = by_stock.get(stock)
            if not entry:
                self.issue("DART", stock, "현재 DART 고유번호 목록에 종목코드 없음; 과거/폐지종목 별도 확인")
                continue
            corp = entry["corp_code"]
            try:
                company, when = self.dart_json("company.json", {"corp_code": corp})
                if company.get("status") != "000":
                    raise RuntimeError("기업개황 자료 없음")
                companies.append({**company, "collected_at": when, "snapshot_only": True})
                if company.get("acc_mt") not in ("12", ""):
                    self.issue("결산월", stock, "12월 결산 아님: " + str(company.get("acc_mt")))
            except Exception as e:
                self.issue("DART", stock + " 기업개황", str(e))
            disclosures = []
            try:
                for year in range(int(DISCLOSURE_START[:4]), datetime.now().year + 1):
                    start = max(DISCLOSURE_START, f"{year}0101")
                    end = min(datetime.now().strftime("%Y%m%d"), f"{year}1231")
                    if start <= end:
                        disclosures.extend(self.disclosure_list(corp, start, end, None if core else "A"))
                for d in disclosures:
                    d["stock_code"] = stock
                all_disclosures.extend(disclosures)
            except Exception as e:
                self.issue("DART", stock + " 공시목록", str(e))
            for year in range(FINANCE_START_YEAR, FINANCE_END_YEAR + 1):
                for quarter, report in REPORTS:
                    if year == FINANCE_END_YEAR and quarter > FINANCE_END_QUARTER:
                        continue
                    if "dart" in self.blocked:
                        continue
                    subject = f"{stock}/{year}Q{quarter}"
                    try:
                        params = {"corp_code": corp, "bsns_year": str(year), "reprt_code": report, "fs_div": "CFS"}
                        data, when = self.dart_json("fnlttSinglAcntAll.json", params)
                        fs = "CFS"
                        if data.get("status") == "013":
                            fs = "OFS"
                            params["fs_div"] = fs
                            data, when = self.dart_json("fnlttSinglAcntAll.json", params)
                        if data.get("status") != "000" or not data.get("list"):
                            self.issue("재무없음", subject, "CFS/OFS 모두 013; 미공시/보고서 없음 가능")
                            inventory.append({"stock_code": stock, "year": year, "quarter": quarter, "status": "자료없음"})
                            continue
                        original = self.first_report(disclosures, year, quarter)
                        original_no = original.get("rcept_no", "")
                        rows = data["list"]
                        returned = sorted({r.get("rcept_no", "") for r in rows})
                        status = "최초접수번호일치" if original_no and returned == [original_no] else "최초값확인필요"
                        if status != "최초접수번호일치":
                            self.issue("재무시점", subject, "최초공시와 API 반환 접수번호 불일치 또는 최초공시 확인불가")
                            if original_no and DOWNLOAD_MISMATCHED_FIRST_REPORTS and core:
                                try:
                                    self.document(original_no)
                                except Exception as e:
                                    self.issue("최초원문", original_no, str(e))
                        metadata = {"stock_code": stock, "year": year, "quarter": quarter, "fs_div": fs,
                            "first_rcept_no": original_no, "first_rcept_dt": original.get("rcept_dt", ""),
                            "pit_status": status, "collected_at": when}
                        enriched = []
                        for r in rows:
                            rr = {**r, **metadata}
                            rr["api_rcept_dt"] = str(r.get("rcept_no", ""))[:8]
                            rr["available_date"] = ""
                            enriched.append(rr)
                        accounts.extend(enriched)
                        c, s = choose_accounts(enriched)
                        candidates.extend(c)
                        selected.extend(s)
                        inventory.append({**metadata, "status": "수집", "api_rcept_no": ";".join(returned), "account_rows": len(rows)})
                    except Exception as e:
                        self.issue("재무실패", subject, str(e))
            for d in disclosures if core else []:
                title = d.get("report_nm", "")
                if not EVENT_WORDS.search(title):
                    continue
                rcept = d["rcept_no"]
                event = {**d, "공시일": d.get("rcept_dt", ""), "효력일": "", "비율": "",
                         "검증상태": "공시후보_효력일비율미확정", "원문경로": ""}
                if DOWNLOAD_EVENT_DOCUMENTS and "dart" not in self.blocked:
                    try:
                        content, path = self.document(rcept)
                        event["원문경로"] = path
                        snippets.extend(document_candidates(content, stock, rcept))
                    except Exception as e:
                        self.issue("이벤트원문", rcept, str(e))
                events.append(event)
        for name, rows in [("05_기업개황", companies), ("06_전체재무계정", accounts),
                           ("06_필요계정후보", candidates), ("06_필요계정선택", selected),
                           ("06_재무수집목록", inventory), ("09_전체공시목록", all_disclosures),
                           ("09_기업이벤트후보", events), ("09_이벤트원문검토후보", snippets)]:
            self.put(name, rows)
        self.check(4, "DART 고유번호", "수집" if mapping else "미수집", "전체 현재 상장 매핑; 과거 종목은 별도 검토")
        self.check(5, "기업개황", "수집" if companies else "미수집", f"{len(companies)}개; 현재시점 스냅샷")
        self.check(6, "재무제표", "수집·검토필요" if accounts else "미수집", "전체계정 원문/필요계정 후보/최초접수번호 대조 포함; 누락사유 참조")
        self.check(9, "기업 이벤트", "후보수집·원문검토필요", "효력일·비율은 제목에서 확정하지 않음; 확인 입력으로 보완")

    @staticmethod
    def first_report(disclosures, year, quarter):
        month = quarter * 3
        words = {1: "분기보고서", 2: "반기보고서", 3: "분기보고서", 4: "사업보고서"}
        pattern = re.compile(r"\(" + str(year) + r"\.\s*0?" + str(month) + r"\)")
        found = [d for d in disclosures if words[quarter] in d.get("report_nm", "") and
                 pattern.search(d.get("report_nm", "")) and not re.search("정정|첨부추가", d.get("report_nm", ""))]
        return min(found, key=lambda d: d.get("rcept_no", "")) if found else {}

# 5. KRX 일별 주가·시총 및 우선주
    def collect_krx(self):
        if not self.key_ready("krx"):
            return
        self.load_universe()
        print(f"[KRX] 종목기본정보 및 일별 전체 시장: {PRICE_START}~{PRICE_END}, 대상 {len(self.universe)}종목")
        base_rows = []
        try:
            for day in pd.date_range(end=pd.Timestamp(PRICE_END), periods=15)[::-1]:
                content, when = self.request("krx", "stk_isu_base_info", {"basDd": day.strftime("%Y%m%d")})
                base_rows = json.loads(content)["OutBlock_1"]
                if base_rows:
                    base_rows = [{**r, "기준일": day.strftime("%Y%m%d"), "collected_at": when} for r in base_rows]
                    break
        except Exception as e:
            self.issue("KRX", "종목기본정보", str(e) + " (종목기본정보 서비스 미승인이면 우선주 후보만 비고 일별 시세는 계속 수집)")
            self.blocked.discard("krx")
        self.put("07_KRX종목기본", base_rows)
        isin_map = {r.get("ISU_CD", ""): r.get("ISU_SRT_CD", "") for r in base_rows}
        preferred = self.read_input("preferred_map")
        preferred = preferred.loc[preferred["확인여부"].str.upper().eq("O")].copy()
        if preferred.duplicated(["보통주코드", "우선주코드"]).any():
            self.issue("입력", "preferred_map", "중복 연결 제거")
            preferred = preferred.drop_duplicates(["보통주코드", "우선주코드"])
        keep = set(self.universe) | set(preferred["우선주코드"])
        prices, pref_candidates, calendar, date_checks, index_rows = [], [], [], [], []
        for b in base_rows:
            if "우선" not in b.get("KIND_STKCERT_TP_NM", ""):
                continue
            for stock, name in self.universe.items():
                common = next((r for r in base_rows if r.get("ISU_SRT_CD") == stock), {})
                stem = common.get("ISU_ABBRV") or name
                prefname = b.get("ISU_ABBRV", "")
                if stem and norm_name(prefname).startswith(norm_name(stem)):
                    pref_candidates.append({"보통주코드": stock, "보통주명": stem, "우선주코드": b.get("ISU_SRT_CD", ""),
                                            "우선주명": prefname, "상태": "이름기반후보_전기간공식확인필요"})
        self.put("08_우선주매핑후보", pref_candidates)
        for dt in pd.date_range(PRICE_START, PRICE_END, freq="D"):
            if dt.weekday() >= 5:
                continue
            day = dt.strftime("%Y%m%d")
            if "krx" in self.blocked:
                self.krx_failed_dates.append(day)
                continue
            try:
                content, when = self.request("krx", "stk_bydd_trd", {"basDd": day})
                rows = json.loads(content)["OutBlock_1"]
                date_checks.append({"일자": day, "응답행수": len(rows), "상태": "시장자료있음" if rows else "정상빈응답_휴장가능"})
                if not rows:
                    continue
                calendar.append(day)
                for r in rows:
                    rawcode = r.get("ISU_CD", "")
                    short = rawcode if re.fullmatch(r"[0-9A-Z]{6}", rawcode) else isin_map.get(rawcode, "")
                    if short not in keep:
                        continue
                    record = {"일자": day, "종목코드": short, "종목명": r.get("ISU_NM", ""),
                              "원종가": amount(r.get("TDD_CLSPRC")), "수정종가": None,
                              "상장주식수": amount(r.get("LIST_SHRS")), "시가총액": amount(r.get("MKTCAP")),
                              "거래량": amount(r.get("ACC_TRDVOL")), "거래대금": amount(r.get("ACC_TRDVAL")),
                              "대비": amount(r.get("CMPPREVDD_PRC")), "등락률": amount(r.get("FLUC_RT")),
                              "가격출처": "KRX stk_bydd_trd 원종가", "수정종가출처": "", "collected_at": when}
                    prices.append(record)
                if COLLECT_KRX_INDEX and "krx" not in self.blocked:
                    try:
                        content, when = self.request("krx", "idx/kospi_dd_trd", {"basDd": day})
                        for r in json.loads(content)["OutBlock_1"]:
                            if "200" in r.get("IDX_NM", ""):
                                index_rows.append({**r, "일자": day, "collected_at": when})
                    except Exception as e:
                        self.issue("KRX지수", day, str(e))
                if len(calendar) % 100 == 0:
                    print(f"[KRX] 시장 거래일 {len(calendar)}개, 대상 가격행 {len(prices)}개")
            except Exception as e:
                self.krx_failed_dates.append(day)
                self.issue("KRX일별", day, str(e))
        adjusted = self.read_input("adjusted_prices")
        if adjusted.duplicated(["일자", "종목코드"]).any():
            self.issue("수정주가", "입력파일", "일자/종목 중복; 수정주가 입력 전부 적용 보류")
            adjusted = adjusted.iloc[:0]
        adj = {}
        for r in adjusted.to_dict("records"):
            price = amount(r["수정종가"])
            if price is None or price <= 0 or not r["출처"]:
                self.issue("수정주가", r["일자"] + "/" + r["종목코드"], "수정종가가 양수가 아니거나 출처 없음")
                continue
            adj[(r["일자"], r["종목코드"])] = (price, r["출처"])
        adjust_prices(prices)
        for r in prices:
            a = adj.get((r["일자"], r["종목코드"]))
            if a:
                r["수정종가"], r["수정종가출처"] = a
        self.calendar = sorted(set(calendar))
        self.put("07_일별주가시총", prices)
        self.put("11_코스피200지수일별", index_rows)
        self.put("07_거래일달력", [{"거래일": d} for d in self.calendar])
        self.put("07_날짜별수집검증", date_checks)
        self.put("08_우선주확정매핑", preferred)
        self.make_market_cap(prices, preferred)
        self.check(7, "일별 주가", "원종가·수정종가(KRX 기준가 연결) 수집" if prices else "미수집",
                   f"가격 {len(prices)}행 / 실패일 {len(self.krx_failed_dates)} / 수정주가 외부입력 {len(adj)}행")
        self.check(11, "코스피200·섹터지수 일별", "수집" if index_rows else "미수집",
                   f"{len(index_rows)}행; KRX OpenAPI 지수 서비스 별도 승인 필요")
        self.check(8, "우선주 시가총액", "확인매핑만집계", "미확인/전기간검토 누락이면 가치용 총시총은 결측")

    def make_market_cap(self, prices, preferred):
        review = self.read_input("preferred_review")
        if review.duplicated("보통주코드").any():
            self.issue("우선주", "preferred_review", "보통주코드 중복; 전기간 확인 적용 보류")
            review = review.iloc[:0]
        reviews = {r["보통주코드"]: r for r in review.to_dict("records")}
        links = {}
        for r in preferred.to_dict("records"):
            links.setdefault(r["보통주코드"], []).append(r["우선주코드"])
        indexed = {(r["일자"], r["종목코드"]): r for r in prices}
        out = []
        for r in prices:
            common = r["종목코드"]
            if common not in self.universe:
                continue
            rev = reviews.get(common, {})
            complete = rev.get("전체기간확인", "").upper() == "O" and bool(rev.get("출처"))
            no_pref = rev.get("우선주없음", "").upper() == "O"
            codes = links.get(common, [])
            reason = ""
            pref_value = None
            if not complete:
                reason = "전기간우선주목록미확인"
            elif no_pref and codes:
                reason = "우선주없음과매핑입력충돌"
            elif no_pref:
                pref_value = 0
            elif not codes:
                reason = "확인된우선주매핑없음"
            else:
                daily = [indexed[(r["일자"], c)] for c in codes if (r["일자"], c) in indexed]
                if any(x["시가총액"] is None for x in daily):
                    reason = "우선주시총결측"
                else:
                    pref_value = sum(x["시가총액"] for x in daily)
            total = None if pref_value is None or r["시가총액"] is None else r["시가총액"] + pref_value
            out.append({"일자": r["일자"], "보통주코드": common, "보통주시가총액": r["시가총액"],
                        "우선주시가총액합계": pref_value, "가치용총시가총액": total, "결측사유": reason,
                        "검토출처": rev.get("출처", "")})
        self.put("08_가치용총시가총액", out)

# 6. 공정위 자손회사 관계와 지주회사 관측 목록
    def ftc_pages(self, endpoint, params):
        result = []
        page = 1
        previous = None
        while True:
            content, when = self.request("data_go_kr", endpoint, {**params, "pageNo": page, "numOfRows": 100})
            rows, total = parse_ftc(content)
            signature = json.dumps(rows, sort_keys=True, ensure_ascii=False)
            if rows and signature == previous:
                raise RuntimeError("페이지 응답 반복; 부분자료를 전체로 간주하지 않음")
            result.extend([{**r, "collected_at": when} for r in rows])
            if not rows or (total is not None and len(result) >= total):
                break
            if total is None and len(rows) < 100:
                break
            page += 1
            previous = signature
            if page > 1000:
                raise RuntimeError("공정위 페이지 1000 초과; 응답 구조 확인")
        return result

    def collect_ftc(self):
        if not self.key_ready("data_go_kr"):
            return
        print("[공정위] 공개년월 및 지주회사 자손회사 관계")
        try:
            if USE_PUBLIC_YM_API:
                ym = self.ftc_pages("publicYmList/publicYmListApi", {"jobSeCode": "0003"})
                self.put("03_사용가능공개년월", ym)
                if FTC_PRESENTN_YM not in {r.get("othbcYm") for r in ym}:
                    raise RuntimeError("설정 공개년월이 실제 사용 가능 목록에 없음: " + FTC_PRESENTN_YM)
            rows = self.ftc_pages("holdingProgCompSttusList/holdingProgCompStusListApi", {"presentnYm": FTC_PRESENTN_YM})
            for r in rows:
                r["공개년월"] = FTC_PRESENTN_YM
            self.put("03_지주자손회사관계", rows)
            observed = {}
            for r in rows:
                jur = re.sub(r"\D", "", r.get("jurirno", ""))
                if len(jur) == 13:
                    observed[jur] = {"공개년월": FTC_PRESENTN_YM, "법인등록번호": jur,
                        "지주회사명_API원문": r.get("unityGrupNm", ""), "구분": r.get("fnncSeNm", ""),
                        "출처": "공정위 자손회사 관계 응답 지주필드", "완전성": "전체명부아님_관계관측목록"}
            self.put("03_관계관측지주목록", list(observed.values()))
            if not rows:
                self.issue("공정위", FTC_PRESENTN_YM, "조회 0건; 공개월/승인/요청변수 확인, 성공으로 간주하지 않음")
            if rows and not observed:
                self.issue("공정위", FTC_PRESENTN_YM, "응답에 지주회사 jurirno 없음; 자손회사를 지주회사로 대체하지 않음")
            self.check(3, "지주회사 자료", "관계수집·전체명부보완필요" if rows else "미수집", f"자손회사 관계 {len(rows)}행; 공식 전체 지주명부 별도 입력")
        except Exception as e:
            self.issue("공정위", FTC_PRESENTN_YM, str(e))
            self.check(3, "지주회사 자료", "실패", "누락사유 확인")

# 7. 공식 다운로드 자료 검증 및 결합
    def manual_tables(self):
        hist = self.read_input("kospi200_history")
        krics = self.read_input("krics")
        master = self.read_input("holding_master")
        verified = self.read_input("corporate_events_verified")
        verified = verified.loc[verified["확인여부"].str.upper().eq("O")].copy()
        self.put("01_코스피200구성이력", hist)
        self.put("02_KRICS분류표", krics)
        self.put("03_공식지주회사명부", master)
        self.put("09_확정기업이벤트", verified)
        auto = self.tables.get("01_코스피200구성이력_자동")
        if auto is None:
            p = self.root / "csv" / "01_코스피200구성이력_자동.csv"
            auto = pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else pd.DataFrame()
        if len(auto) and "종목코드" in auto:
            auto = auto[TEMPLATES["kospi200_history"]].copy()
            auto["종목코드"] = auto["종목코드"].map(code6)
            hist = pd.concat([auto, hist], ignore_index=True).drop_duplicates(["기준일", "종목코드"])
        self.verify_history(hist)
        if len(krics) and krics.duplicated(["기준일", "종목코드"]).any():
            self.issue("KRICS", "입력", "같은 기준일/종목코드 중복; 분류표 확인")
        if not any(c["요청번호"] == 1 for c in self.checks):
            self.check(1, "코스피200 구성 이력", "검증" if len(hist) else "자동수집 또는 공식파일입력필요", "월말 200종목 목록")
        self.check(12, "KRICS 분류표(선택)", "외부입력" if len(krics) else "미입력", "섹터는 02_코스피200섹터_자동 사용; KRICS는 보조")
        companies = self.tables.get("05_기업개황", pd.DataFrame())
        if companies.empty:
            p = self.root / "csv" / "05_기업개황.csv"
            if p.exists():
                companies = pd.read_csv(p, dtype=str, keep_default_na=False)
        if len(companies) and "jurir_no" in companies:
            match = companies[["stock_code", "corp_code", "corp_name", "jurir_no"]].copy()
            match["법인등록번호"] = match["jurir_no"].str.replace("-", "", regex=False)
            if len(master):
                selected = master.loc[master["공개년월"].eq(FTC_PRESENTN_YM)].copy()
                self.put("03_지주명부종목매칭", match.merge(selected, on="법인등록번호", how="left", indicator=True))
        for name in ("kospi200_history", "krics", "holding_master"):
            df = {"kospi200_history": hist, "krics": krics, "holding_master": master}[name]
            if len(df) and df["출처"].eq("").any():
                self.issue("출처", name, "출처 없는 입력행 존재")

    def verify_history(self, hist):
        groups = []
        accepted = {}
        for date, g in hist.groupby("기준일"):
            valid = len(g) == 200 and g["종목코드"].nunique() == 200 and not g["출처"].eq("").any()
            groups.append({"기준일": date, "행수": len(g), "고유종목수": g["종목코드"].nunique(), "완전스냅샷": valid})
            if valid:
                accepted[date] = set(g["종목코드"])
        # START_DATE 이후 매년 6월·12월 정기변경 직후 스냅샷을 대상으로 한다(END_DATE 이전 것만).
        semesters = [(y, m) for y in range(int(START_DATE[:4]), int(END_DATE[:4]) + 1) for m in (6, 12)
                     if f"{y}{m:02d}" <= END_DATE[:6]]
        selected = []
        reasons = []
        for y, m in semesters:
            dates = [d for d in accepted if d.startswith(f"{y}{m:02d}")]
            if len(dates) != 1:
                reasons.append(f"{y}{m:02d}: 완전 스냅샷 {len(dates)}개")
            else:
                selected.append(dates[0])
        out = []
        for stock, name in self.targets:
            complete = len(selected) == len(semesters) and not reasons
            count = sum(stock in accepted[d] for d in selected)
            out.append({"종목코드": stock, "종목명": name, "확보된정기스냅샷수": len(selected),
                        "편입횟수": count if complete else None,
                        "전기간연속편입": ("O" if count == len(semesters) else "X") if complete else "판정불가",
                        "사유": "; ".join(reasons), "주의": "입력일이 공식 정기변경 효력일인지 별도 확인"})
        self.put("01_구성이력검증", groups)
        self.put("01_대표주연속편입검증", out)

    def assign_available_dates(self):
        if not self.calendar:
            p = self.root / "csv" / "07_거래일달력.csv"
            if p.exists():
                self.calendar = sorted(pd.read_csv(p, dtype=str)["거래일"].tolist())
            failed = self.root / "csv" / "07_날짜별수집검증.csv"
            # 이전 실행의 실패일은 누락사유 기록에서 읽어 과거 가격 캐시를 무조건 신뢰하지 않는다.
            issuefile = self.root / "csv" / "누락사유.csv"
            if issuefile.exists():
                old = pd.read_csv(issuefile, dtype=str, keep_default_na=False)
                if {"구분", "대상"}.issubset(old.columns):
                    self.krx_failed_dates.extend(old.loc[old["구분"].eq("KRX일별"), "대상"].tolist())
        for name in ("06_전체재무계정", "06_필요계정후보", "06_필요계정선택"):
            df = self.tables.get(name)
            if df is None or df.empty or "api_rcept_dt" not in df:
                continue
            values = []
            for date in df["api_rcept_dt"].astype(str):
                pos = bisect.bisect_right(self.calendar, date)
                next_day = self.calendar[pos] if pos < len(self.calendar) else ""
                if not self.calendar or date < self.calendar[0] or any(date < d <= next_day for d in self.krx_failed_dates):
                    next_day = ""
                values.append(next_day)
            df["available_date"] = values
        self.build_factor_accounts()

    def build_factor_accounts(self):
        """선택된 계정을 종목·분기 한 줄로 펼친다. 팩터 계산(ROE, E/P, 순차입금/EBITDA 등)의 입력."""
        df = self.tables.get("06_필요계정선택")
        if df is None or df.empty or "금액_숫자" not in df:
            return
        ok = df.loc[df["선택상태"].isin(["선택", "계정명검토필요"])].copy()
        if ok.empty:
            return
        keys = ["stock_code", "year", "quarter", "fs_div", "first_rcept_no", "api_rcept_dt", "available_date"]
        for k in keys:
            if k not in ok:
                ok[k] = ""
        base = ok.groupby(["stock_code", "year", "quarter"], as_index=False)[keys[3:]].first()
        amt = ok.pivot_table(index=["stock_code", "year", "quarter"], columns="필요계정", values="금액_숫자", aggfunc="first")
        cum = ok.pivot_table(index=["stock_code", "year", "quarter"], columns="필요계정", values="누적금액_숫자", aggfunc="first")
        cum.columns = [c + "_누적" for c in cum.columns]
        wide = base.merge(amt.reset_index(), how="left").merge(cum.reset_index(), how="left")
        self.put("06_팩터계정_wide", wide)

    def export(self):
        self.put("누락사유", self.issues, ["구분", "대상", "사유", "기록시각"])
        self.put("수집점검표", self.checks, ["요청번호", "자료명", "상태", "설명"])
        counts = []
        for name, df in self.tables.items():
            clean = df.copy().astype(object).where(pd.notna(df), "")
            for col in clean.columns:
                clean[col] = clean[col].map(safe_text)
            clean.to_csv(self.root / "csv" / (name + ".csv"), index=False, encoding="utf-8-sig")
            counts.append({"table": name, "rows": len(df), "columns": len(df.columns)})
        if self.args.xlsx:
            with pd.ExcelWriter(self.root / "result.xlsx", engine="openpyxl") as writer:
                for p in sorted((self.root / "csv").glob("*.csv")):
                    data = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
                    for part, start in enumerate(range(0, max(1, len(data)), 800000), 1):
                        title = p.stem[:26] + (f"_{part}" if len(data) > 800000 else "")
                        cut = data.iloc[start:start + 800000].copy()
                        for c in cut.columns:
                            cut[c] = cut[c].map(lambda x: safe_text(x)[:32767] if isinstance(x, str) else x)
                        cut.to_excel(writer, sheet_name=title[:31], index=False)
                        ws = writer.sheets[title[:31]]
                        ws.freeze_panes = "A2"
                        if ws.max_row > 1:
                            ws.auto_filter.ref = ws.dimensions
                        for column in ws.columns:
                            for cell in column:
                                cell.number_format = "@"
        manifest = {"generated_at": stamp(), "stage": self.args.stage, "targets": sorted(self.target_codes),
                    "price_start": PRICE_START, "price_end": PRICE_END, "ftc_ym": FTC_PRESENTN_YM,
                    "tables_this_run": counts, "network_calls_this_run": self.calls, "cache_hits": self.used_cache,
                    "issue_count_this_run": len(self.issues), "status": "확인필요" if self.issues else "점검표참조",
                    "start_date": START_DATE, "universe_size": len(self.universe)}
        (self.root / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"저장 위치: {self.root.resolve()} / 통신 {self.calls}, 캐시 {self.used_cache}, 확인사항 {len(self.issues)}")


def trading_records(df):
    """pykrx 투자자별 순매수 표를 레코드로. 상장 전·폐지 후 연도는 빈 표가 와서 빈 목록으로 돌려준다."""
    if df is None or df.empty:
        return []
    df = df.reset_index()
    df = df.rename(columns={df.columns[0]: "날짜"})
    df["날짜"] = df["날짜"].astype(str)
    return df.to_dict("records")


def adjust_prices(prices):
    """KRX 기준가(=종가-대비)로 일별 수익률을 이어 붙여 마지막 거래일 기준 수정종가를 만든다.

    액면분할·병합·유무상증자 권리락이 있는 날은 KRX가 기준가를 조정하므로 종가/기준가가
    실제 가격수익률이 된다. 현금배당락은 기준가에 반영하지 않는 국내 관행을 그대로 따른다.
    """
    by_code = {}
    for r in prices:
        by_code.setdefault(r["종목코드"], []).append(r)
    for rows in by_code.values():
        rows.sort(key=lambda x: x["일자"])
        level, levels = 1.0, []
        for i, r in enumerate(rows):
            close, diff, rate = r.get("원종가"), r.get("대비"), r.get("등락률")
            ratio = None
            if i and close:
                if diff is not None and rate is not None:
                    diff = abs(diff) * (-1 if rate < 0 else 1)
                    base = close - diff
                    ratio = close / base if base > 0 else None
                if ratio is None and rate is not None:
                    ratio = 1 + rate / 100
            level = level * ratio if ratio else level
            levels.append(level if close else None)
        last = next((r for r in reversed(rows) if r.get("원종가")), None)
        if not last:
            continue
        scale = last["원종가"] / levels[rows.index(last)]
        for r, lv in zip(rows, levels):
            if lv is not None and r.get("수정종가") is None:
                r["수정종가"] = round(lv * scale, 4)
                r["수정종가출처"] = "KRX 기준가 연결(종가/기준가)"
    return prices


def choose_accounts(rows):
    candidates, selected = [], []
    for label, (ids, names, sections) in ACCOUNTS.items():
        options = [r for r in rows if r.get("sj_div") in sections and r.get("account_id") in ids]
        method = "표준account_id"
        if not options:
            method = "계정명정확일치후보"
            options = [r for r in rows if r.get("sj_div") in sections and
                       re.sub(r"[^가-힣A-Za-z0-9]", "", r.get("account_nm", "")) in names]
        if options and label in ("당기순이익", "영업이익", "지배주주순이익"):
            preferred_section = next((s for s in sections if any(r.get("sj_div") == s for r in options)), None)
            options = [r for r in options if r.get("sj_div") == preferred_section]
        for r in options:
            candidates.append({**r, "필요계정": label, "추출방식": method})
        metadata = {k: rows[0].get(k, "") for k in ("stock_code", "year", "quarter", "fs_div", "first_rcept_no", "pit_status")}
        if len(options) == 1:
            r = options[0]
            selected.append({**r, "필요계정": label, "추출방식": method,
                             "금액_숫자": amount(r.get("thstrm_amount")),
                             "누적금액_숫자": amount(r.get("thstrm_add_amount")),
                             "선택상태": "계정명검토필요" if method != "표준account_id" else "선택"})
        else:
            selected.append({**metadata, "필요계정": label, "선택상태": ("없음_선택계정" if label in OPTIONAL_ACCOUNTS else "계정없음") if not options else "계정중복_선택보류",
                             "thstrm_amount": "", "thstrm_add_amount": "", "api_rcept_dt": "", "available_date": ""})
    return candidates, selected


def document_candidates(content, stock, rcept):
    out = []
    pattern = re.compile("합병비율|분할비율|분할기일|합병기일|액면가액|분할전|분할후|병합전|병합후|효력발생|거래정지|신주상장")
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for name in z.namelist():
            if not name.lower().endswith((".xml", ".html", ".htm")):
                continue
            soup = BeautifulSoup(z.read(name), "html.parser")
            for row in soup.find_all("tr"):
                text = row.get_text(" | ", strip=True)
                if pattern.search(re.sub(r"\s+", "", text)):
                    out.append({"종목코드": stock, "접수번호": rcept, "원문파일": name,
                                "원문표행": text, "상태": "검토후보_이벤트확정아님"})
    return out

# 8. 네트워크 없는 합성자료 검산

def self_test():
    import tempfile
    assert code6("660") == "000660"
    assert amount("(1,234)") == -1234
    assert amount("-") is None
    assert safe_text("=1+1").startswith("'")
    xml = b'<response><header><resultCode>00</resultCode></header><body><totalCount>1</totalCount><items><holdingProgCompSttus><jurirno>1101110000000</jurirno><unityGrupNm>TEST</unityGrupNm><cdpnyNm>CHILD</cdpnyNm></holdingProgCompSttus></items></body></response>'
    parsed, total = parse_ftc(xml)
    assert total == 1 and parsed[0]["jurirno"] == "1101110000000"
    ym = b'<response><resultCode>00</resultCode><totalCount>1</totalCount><items><item><jobSeCode>0003</jobSeCode><othbcYm>202606</othbcYm></item></items></response>'
    assert parse_ftc(ym)[0][0]["othbcYm"] == "202606"
    try:
        parse_ftc(b'<response><resultCode>30</resultCode></response>')
        raise AssertionError("인증오류 미검출")
    except RuntimeError:
        pass
    rows = [{"sj_div": "BS", "account_id": "ifrs-full_Assets", "thstrm_amount": "1,000", "stock_code": "000660"}]
    c, s = choose_accounts(rows)
    assert next(x for x in s if x["필요계정"] == "자산총계")["금액_숫자"] == 1000
    c, s = choose_accounts(rows + rows)
    assert next(x for x in s if x["필요계정"] == "자산총계")["선택상태"] == "계정중복_선택보류"
    disclosures = [{"report_nm": "분기보고서 (2026.03)", "rcept_no": "20260515000001", "rcept_dt": "20260515"},
                   {"report_nm": "[기재정정]분기보고서 (2026.03)", "rcept_no": "20260516000001"}]
    assert Collector.first_report(disclosures, 2026, 1)["rcept_no"] == "20260515000001"
    # 수정종가: 3일째 1:2 액면분할(종가 반토막, 기준가도 반토막) -> 수정 수익률은 +1%
    px = [{"일자": "20160104", "종목코드": "000001", "원종가": 10000, "대비": 0, "등락률": 0.0, "수정종가": None},
          {"일자": "20160105", "종목코드": "000001", "원종가": 10100, "대비": 100, "등락률": 1.0, "수정종가": None},
          {"일자": "20160106", "종목코드": "000001", "원종가": 5100, "대비": 50, "등락률": 0.99, "수정종가": None}]
    adjust_prices(px)
    assert px[2]["수정종가"] == 5100 and abs(px[0]["수정종가"] - 5100 / (1.01 * 5100 / 5050)) < 1e-6
    assert abs(px[1]["수정종가"] / px[0]["수정종가"] - 1.01) < 1e-9
    # 대비 부호가 없는 응답도 등락률 부호로 보정
    px2 = [{"일자": "1", "종목코드": "x", "원종가": 100, "대비": 0, "등락률": 0.0, "수정종가": None},
           {"일자": "2", "종목코드": "x", "원종가": 90, "대비": 10, "등락률": -10.0, "수정종가": None}]
    adjust_prices(px2)
    assert abs(px2[0]["수정종가"] - 100) < 1e-9
    assert len(month_end_range("20160101", "20161231")) == 12
    with tempfile.TemporaryDirectory() as td:
        kp = Path(td) / "k.json"
        kp.write_text(json.dumps({"dart": " abc\n"}), encoding="utf-8")
        assert load_keys(kp)["dart"] == (os.getenv("DART_API_KEY") or "abc")
    rows = [{"sj_div": "CF", "account_id": "ifrs-full_AdjustmentsForDepreciationExpense", "thstrm_amount": "500",
             "stock_code": "000660", "year": 2016, "quarter": 4},
            {"sj_div": "BS", "account_nm": "단기차입금", "account_id": "-표준계정코드 미사용-", "thstrm_amount": "70",
             "stock_code": "000660", "year": 2016, "quarter": 4}]
    c, s = choose_accounts(rows)
    assert next(x for x in s if x["필요계정"] == "감가상각비")["금액_숫자"] == 500
    assert next(x for x in s if x["필요계정"] == "단기차입금")["선택상태"] == "계정명검토필요"
    with tempfile.TemporaryDirectory() as td:
        args = argparse.Namespace(include_optional=False, targets=None, refresh=False, xlsx=True, stage="all")
        global KEY_FILE
        KEY_FILE = Path(td) / "api_keys.json"
        obj = Collector(td, args)
        obj.calendar = ["20260928", "20260929", "20260930"]
        obj.put("06_전체재무계정", [{"stock_code": "000660", "api_rcept_dt": "20260928"}])
        obj.assign_available_dates()
        assert obj.tables["06_전체재무계정"].iloc[0]["available_date"] == "20260929"
        obj.krx_failed_dates = ["20260929"]
        obj.assign_available_dates()
        assert obj.tables["06_전체재무계정"].iloc[0]["available_date"] == ""
        obj.put("06_필요계정선택", s)
        obj.build_factor_accounts()
        wide = obj.tables["06_팩터계정_wide"]
        assert len(wide) == 1 and wide.iloc[0]["감가상각비"] == 500 and wide.iloc[0]["단기차입금"] == 70
        obj.args.targets = None
        hist = pd.DataFrame([{"기준일": f"2016{m:02d}30", "종목코드": f"{i:06d}", "종목명": "", "출처": "t"}
                             for m in (6, 12) for i in range(200)])
        obj.verify_history(hist)
        assert len(obj.tables["01_구성이력검증"]) == 2
        obj.export()
        from openpyxl import load_workbook
        wb = load_workbook(Path(td) / "result.xlsx", read_only=True)
        assert wb["06_전체재무계정"]["A2"].value == "000660"
        wb.close()
    print("SELF-TEST 통과: 코드/숫자/FTC XML/계정중복/최초공시/거래일/수정종가/인증키/신규계정/구성이력/CSV·Excel. "
          "실제 API 인증·수집은 별도 검증 필요.")


def main():
    parser = argparse.ArgumentParser(description=f"동적 팩터 모델 데이터 수집기({START_DATE}~). 인증키 설정은 --guide 참고")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "factor_data"))
    parser.add_argument("--stage", choices=["all", "universe", "dart", "krx", "flows", "ftc", "manual"], default="all")
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--targets", default=None)
    parser.add_argument("--xlsx", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--shard", default=None, help="k/n: 종목을 n개로 나눠 k번째만 수집(병렬 실행용). 끝나면 --shard 없이 한 번 더 실행해 캐시로 표를 합친다")
    args = parser.parse_args()
    if args.guide:
        print(GUIDE)
        return 0
    if args.self_test:
        self_test()
        return 0
    collector = Collector(args.output, args)
    if args.init:
        print("초기화 완료: " + str(collector.root.resolve()) + " / 사용안내.md와 input 양식을 확인하세요.")
        return 0
    try:
        if args.stage in ("all", "universe"):
            collector.collect_universe()
        if args.stage in ("all", "dart"):
            collector.collect_dart()
        if args.stage in ("all", "krx"):
            collector.collect_krx()
        if args.stage in ("all", "flows"):
            collector.collect_flows()
        if args.stage in ("all", "ftc"):
            collector.collect_ftc()
        collector.manual_tables()
        collector.assign_available_dates()
    except KeyboardInterrupt:
        collector.issue("중단", "사용자", "재실행 시 성공 캐시 재사용; 현재까지 결과 저장")
    except Exception as e:
        collector.issue("실행오류", "상위단계", type(e).__name__ + ": " + str(e))
    finally:
        collector.export()
        collector.session.close()
    return 2 if collector.issues else 0


if __name__ == "__main__":
    sys.exit(main())
