# 동적 팩터 가중치 모델 (2016년 확장판, 8개 팩터)

> 저장소로 옮기면서 경로가 바뀌었다. 입력은 `python -m collect.materialize`가 만드는 `build/input/`, 출력은 `build/output/`(커밋하지 않음)이다.
> 매월 실행은 `python factor_model/monthly.py`이며, 그림자 기록은 `data/shadow/`에 남는다. 아래 결과 파일들은 저장소에 없고 스크립트를 다시 돌리면 만들어진다.

설계: Notion STAT 12/21 「동적 팩터 가중치 모델 학습 방법론 v2」. 결과: Notion STAT 12/21 「동적 팩터 가중치 모델 학습 결과 (2016~2026)」.

## 실행
```
pip install pandas numpy scipy scikit-learn lightgbm
python build_data.py    # 2~4단계: 팩터 값, 정답, 시장 입력 (약 30초)
python train_eval.py    # 5~6단계: 튜닝, 워크포워드, 평가, 이번 달 가중치 (약 2분)
```
시작일은 `build_data.py`의 `START_DATE` 하나.

## 주요 선택
- 순차입금/EBITDA: 감가상각비가 약 23% 행에만 있어 **순차입금 ÷ 최근 4개 분기 영업이익**으로 전 종목·전 기간 통일. 영업이익 ≤ 0이면 최하위.
- IFRS16: 순차입금에서 리스부채를 **전 기간 제외** (차입금+유동성장기부채+사채 − 현금성자산·단기금융상품).
- 지배주주 순이익 없으면 연결 당기순이익. 지배주주지분 없으면 자산−부채.
- 재무는 분기별 최초 공시의 다음 거래일(available_date)부터, 기준 분기말 460일 이내만 사용.
- Q4 분기값 = 연간 − (Q1+Q2+Q3). 영업현금흐름은 누적값 차분.
- 3개월 수익률 방향: 2016~2019 모멘텀 정답 평균이 −0.128%/월이라 **반전(낮을수록 좋음)**으로 고정.
- 정답: 섹터 내 백분위 상위 30% 동일가중 21영업일 수익률 − 같은 종목 집합 평균 (%). 금융은 4·8번 제외. 견고성: 상위30% − 하위30%.

## 출력 (output/)
| 파일 | 내용 |
|---|---|
| factor_values_monthly.csv | 월말 × 종목 8개 팩터 원값, 섹터, 21영업일 수익률 |
| fundamentals_quarterly.csv | 분기별 TTM·평균 자본/자산·순차입금 |
| targets_long.csv | 월 × 팩터 정답 (y_top_avg, y_long_short) |
| macro_features_monthly.csv | 월말 시장 입력 45열 |
| eval_summary.csv / eval_by_regime.csv / eval_monthly_*.csv | 평가 결과 |
| predictions_eval.csv | 평가 구간 예측 vs 실제 |
| weights_20261130.csv | 이번 달 예측·가중치 (참고용, 운영은 1/8) |
| tuning_log.csv / train_meta.json / data_meta.json | 시도 기록, 설정 |

## 입력 보완 실험 (2026-12-22)
```
python build_data_ext.py   # 팩터 모멘텀, 코스피200, 신용스프레드 (extra/krx_bond_yields.csv 필요)
python train_eval_ext.py   # 입력 2종(ext, mom_only) 튜닝·평가 (약 3분)
```
- extra/krx_bond_yields.csv: pykrx `bond.get_otc_treasury_yields(시작, 끝, "회사채AA" / "국고채3년")` 연도별 수집값
- 결과: ext_eval_summary.csv, ext_eval_by_regime.csv, ext_eval_monthly_*.csv, ext_tuning_log.csv, ext_train_meta.json
- 판정: 채택 없음, 운영 1/8 유지 (팩터 모멘텀 LightGBM 통합은 과거 평균 대비 +0.152, t 3.1이지만 1/8 대비 t 1.1, 비용 후 음수)

## 입력 묶음 확장 실험 (2026-12-22)
```
python build_data_groups.py   # 8개 묶음 80열 (extra/krx_bond_yields.csv: 회사채AA·BBB, 국고 1·3년, CD)
python train_eval_groups.py   # 2016~2019 전진 선택 + 평가 (약 3분)
```
결과: grp_eval_summary.csv, grp_selection_log.csv, grp_eval_by_regime.csv, grp_tuning_log.csv, grp_train_meta.json. 판정: 채택 없음, 운영 1/8.

## v3 3~4단계 (train_v3_step34.py, 2026-12-22)
- 4단계 국지 알파 진단: 시장 지표 62개 × 8팩터 4분위(2016~19 경계) → output/v3_local_alpha.csv. 상위 30쌍의 2020년 이후 유지율 33%, 구간 모양 상관 0.00 → 확인 안 됨.
- 3단계 모델: LGB_IC(interaction_constraints), LGB_RANK(월내 순위 목표), RANKER(lambdarank), LGB_LOCAL(국지 알파 지표 입력). 모두 순위 상관 ≤0, 종목 수준 1/8 대비 최대 +0.035%p(t 0.7) → 채택 없음, 1/8 유지.
- 출력: v3s34_eval_summary.csv, v3s34_by_year.csv, v3s34_tuning_log.csv, v3s34_meta.json, v3s34_log.txt

## 그림자 운용 (shadow/shadow_monthly.py)
- 운영 가중치는 1/8. 고정 v3 LightGBM(min_child 40, 나무 100, softmax τ2·λ0.25·κ0.3)·B3·B2 가중치를 기록만 하고, 실현되면 1/8과 비교한다.
- 첫 기록: 2026-12 월말(2027-01 보유분). 12개월 이상 쌓이기 전에는 판정하지 않는다.
- 출력(`data/shadow/`): shadow_weights.csv(처음 기록은 덮어쓰지 않음), shadow_realized.csv, reports/shadow_YYYYMM.md, operating/(1/8 매력도), last_run.json
