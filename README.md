# stat-factor

코스피200 8개 팩터 매력도: 자료를 매일 수집하고, 매월 점수와 카드뉴스를 만들어 Streamlit 앱에서 보여 준다.

```
GitHub Actions(평일 18:00 KST) → data/ 커밋 → Streamlit 앱이 data/publish를 읽어 표시
```

| 폴더 | 내용 |
| --- | --- |
| `collect/` | 수집. `daily.py` 증분 수집, `sources.py` 자료원 접속, `store.py` Parquet 저장, `materialize.py` 계산용 CSV 변환, `check.py` 접속 점검, `migrate.py` 최초 변환(1회용), `collect_factor_data_2016.py` 기존 전체 수집기 |
| `factor_model/` | 계산. `monthly.py` 월간 실행, `score_equal_weight.py` 1/8 점수, `shadow/` v3 그림자 기록, `publish.py`·`cards.py` JSON과 PNG, 나머지는 학습·평가 스크립트([설명](factor_model/README.md)) |
| `app/` | Streamlit 앱. 커밋된 JSON만 읽고 계산하지 않는다. 화면과 내려받는 카드 이미지는 `page.html`이 그리고, `fonts/`는 Spoqa Han Sans Neo(OFL) |
| `data/` | 연도별 Parquet, `state.json`(자료별 마지막 날짜), `shadow/`(그림자 기록), `publish/`(앱용 최신 자료) |

운영 점수와 앱의 섹터는 **WICS 대분류 10개**이고, 종목별 대분류·중분류는 `data/wics.csv`에 있다. 공식 사이트(wiseindex.com)가 해외 접속을 끊어 자동으로 받지 못하므로, 코스피200에 새 종목이 들어오면(보통 6월·12월) 이 파일에 추가한다. 빠진 종목은 임시로 배정되고 Actions에 경고가 뜬다. 학습과 v3 그림자 기록은 기존 코스피200 섹터를 그대로 쓴다.

운영 가중치는 8개 팩터 **1/8 고정**이다. v3 모델 가중치는 기록만 하고 쓰지 않는다.

## 1. Secrets 등록

Settings → Secrets and variables → Actions → **New repository secret**에서 하나씩 따로 등록한다. 이름은 아래와 똑같아야 한다.

| 이름 | 필수 | 쓰는 곳 |
| --- | --- | --- |
| `DART_API_KEY` | O | [OpenDART](https://opendart.fss.or.kr): 재무제표, 공시 |
| `KRX_API_KEY` | O | [KRX OpenAPI](https://openapi.krx.co.kr): 일별 주가·시가총액, 코스피200 지수 |
| `KRX_ID`, `KRX_PW` | O | [KRX 정보데이터시스템](https://data.krx.co.kr) 로그인: 구성종목, 섹터, 투자자 수급, 채권 수익률 |
| `ECOS_API_KEY` | O | [한국은행 ECOS](https://ecos.bok.or.kr/api/): 금리, 환율, 경제심리지수 |
| `FRED_API_KEY` | X | FRED는 키 없이 받는다. 그 주소가 막혔을 때만 쓰는 예비용 |

`KRX_API_KEY`와 `KRX_ID`/`KRX_PW`는 서로 다른 서비스다. 등록한 뒤 Actions → **check** → Run workflow로 키와 접속을 확인한다.

## 2. 자동 실행 (`.github/workflows/daily.yml`)

- 평일 18:00 KST(09:00 UTC). GitHub 사정에 따라 늦게 시작할 수 있다. 직접 돌리려면 Actions → **daily** → Run workflow.
- 자료별 마지막 날짜 다음 날부터 받는다. 거래일은 코스피200 지수가 나온 날로 판단해 휴장일을 건너뛴다.
- **KRX OpenAPI는 당일 주가를 다음 날 올린다.** 그래서 18시 실행은 보통 전 거래일까지 채운다.
- 중간에 실패하면 그 앞까지만 저장하고 다음 실행이 이어받는다. 실패가 있으면 받은 자료는 커밋하고 실행은 빨간색(실패)으로 끝난다.
- 새로 코스피200에 들어온 종목은 과거 약 6개월 주가·수급과 3년 재무를 함께 채운다.
- 매월 첫 실행에서 지난달 월말 기준 점수, 그림자 기록, JSON, 카드 PNG를 만든다. 수집 오류가 있으면 7일까지 미루고 다시 시도한다. 다시 계산하려면 `mode: monthly`로 실행한다. 이미 적힌 그림자 기록은 덮어쓰지 않는다.
- 첫 그림자 기록은 2026-12 월말이다.

### 해외 러너가 막힐 때

GitHub 기본 러너는 해외에 있어 KRX·DART·ECOS·FRED가 접속을 막거나 느릴 수 있다. **check**에서 "실패"가 나오면 국내 PC를 self-hosted 러너로 쓴다.

1. Settings → Actions → Runners → **New self-hosted runner**의 안내대로 PC에 설치한다. Windows는 Git for Windows(bash)가 필요하다.
2. Settings → Secrets and variables → Actions → **Variables**에 `RUNNER` = `self-hosted`를 추가한다.

실행 시각에 PC가 켜져 있어야 한다. 며칠 꺼져 있어도 다음 실행이 빠진 날을 채운다.

## 3. Streamlit 앱

```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Streamlit Community Cloud에 올릴 때는 이 저장소, `main` 브랜치, `app/streamlit_app.py`를 고른다. 앱에는 Secrets가 필요 없다. `?code=005930`을 주소에 붙이면 그 종목이 바로 열린다.

## 4. 직접 실행

```
pip install -r requirements.txt
python -m collect.check          # 접속 점검 (키는 환경변수로)
python -m collect.daily          # 증분 수집
python factor_model/monthly.py   # 월간 계산 (--force: 다시)
python -m pytest tests
```

## 5. 자료에 대해

- 하루치 행은 `2026-12.parquet` 같은 월 파일에 쌓고, 월간 계산이 끝나면 연 파일(`2026.parquet`)로 합친다. 연 파일을 매일 다시 커밋하면 저장소가 빠르게 커지기 때문이다.
- 수정종가는 저장하지 않고 원종가와 기준가에서 계산한다.
- ECOS·FRED·채권은 계산에 3년 이상의 과거가 필요해 2006년(채권 2005년)부터 있다.
- `archive_*`는 연구용으로 옮겨 둔 자료이며 갱신하지 않는다.
- ECOS를 못 받은 달은 KRX 장외 금리와 FRED 환율로 대신 계산하고 보고서에 적는다. 저장된 자료는 바뀌지 않는다.
