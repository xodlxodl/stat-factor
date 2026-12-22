"""data/ 저장소: 자료별 연도 Parquet + state.json

- 연 단위 파일: data/<자료>/2026.parquet
- 매일 늘어나는 자료(prices, flows, index_daily)의 이번 달 행은 data/<자료>/2026-12.parquet에 따로 쌓고,
  달이 끝나면 compact()가 연 단위 파일로 합친다. 매일 연 단위 파일 전체를 다시 커밋하면
  git 저장소가 해마다 수백 MB씩 커지기 때문이다.
- 수정종가는 저장하지 않는다. 분할이 생길 때마다 과거 값이 전부 바뀌므로 읽을 때 원종가에서 계산한다(materialize.py).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("STAT_DATA_DIR", REPO / "data"))
KST = timezone(timedelta(hours=9))
MAX_MB = 95          # GitHub 파일 한도 100MB보다 조금 낮게


@dataclass(frozen=True)
class Dataset:
    date: str             # 파일을 나누고 마지막 날짜를 재는 열 (앞 4자리가 연도)
    keys: tuple           # 중복 제거 기준
    hot: bool = False     # True면 이번 달 행을 월 파일에 따로 쌓는다


DATASETS = {
    "prices": Dataset("일자", ("일자", "종목코드"), True),
    "flows": Dataset("일자", ("일자", "종목코드"), True),
    "index_daily": Dataset("BAS_DD", ("BAS_DD", "IDX_NM"), True),
    "constituents": Dataset("기준일", ("기준일", "종목코드")),
    "sectors": Dataset("기준일", ("기준일", "종목코드", "섹터")),
    "financials": Dataset("year", ("stock_code", "year", "quarter")),
    "fred": Dataset("date", ("series", "date")),
    "ecos": Dataset("date", ("series", "date")),
    "bonds": Dataset("date", ("date",)),
    # 연구용 보관 자료: 매일 갱신하지 않는다
    "archive_accounts": Dataset("year", ("stock_code", "year", "quarter", "필요계정")),
    "archive_disclosures": Dataset("rcept_dt", ("rcept_no", "stock_code")),
}


def now():
    return datetime.now(KST)


def files(name):
    """연 파일 먼저, 월 파일 나중 (겹치면 월 파일이 이긴다)."""
    fs = [p for p in (DATA / name).glob("*.parquet") if re.fullmatch(r"\d{4}(-\d{2})?", p.stem)]
    return sorted(fs, key=lambda p: (len(p.stem), p.stem))


def tidy(name, df):
    keys = list(DATASETS[name].keys)
    return df.drop_duplicates(keys, keep="last").sort_values(keys, kind="stable").reset_index(drop=True)


def read(name, since=None):
    """since='2025'이면 2025년 파일부터 읽는다."""
    parts = [pd.read_parquet(p) for p in files(name) if since is None or p.stem[:4] >= since[:4]]
    if not parts:
        return pd.DataFrame()
    return tidy(name, pd.concat(parts, ignore_index=True))


def write(path, df):
    """내용이 같으면 쓰지 않는다. 쓰면 True."""
    if path.exists():
        old = pd.read_parquet(path)
        if list(old.columns) == list(df.columns) and old.equals(df):
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd", compression_level=12)
    if tmp.stat().st_size > MAX_MB * 1e6:
        tmp.unlink()
        raise RuntimeError(f"{path.name}이 {MAX_MB}MB를 넘음: 파일을 더 잘게 나눠야 함")
    os.replace(tmp, path)
    return True


def _closed_month(name, year):
    """연 파일에 이미 들어 있는 마지막 달. 이보다 나중 행은 월 파일로 간다."""
    p = DATA / name / f"{year}.parquet"
    if not p.exists():
        return ""
    col = DATASETS[name].date
    return pd.read_parquet(p, columns=[col])[col].astype(str).str[:6].max()


def upsert(name, new):
    """키가 같은 행은 새 값으로 바꾸고 나머지는 추가한다. 바뀐 파일 이름 목록을 돌려준다."""
    if new is None or not len(new):
        return []
    d = DATASETS[name]
    new = new.copy()
    ds = new[d.date].astype(str)
    part = ds.str[:4]
    if d.hot:
        closed = {y: _closed_month(name, y) for y in part.unique()}
        is_hot = ds.str[:6] > part.map(closed)
        part = part.where(~is_hot, ds.str[:4] + "-" + ds.str[4:6])
    changed = []
    for stem, g in new.groupby(part.values):
        p = DATA / name / f"{stem}.parquet"
        if p.exists():
            old = pd.read_parquet(p)
            g = g.reindex(columns=list(old.columns) + [c for c in g.columns if c not in old.columns])
            for c in old.columns:                   # 전부 빈 열 때문에 자료형이 바뀌지 않게
                if g[c].dtype != old[c].dtype:
                    try:
                        g[c] = g[c].astype(old[c].dtype)
                    except (ValueError, TypeError):
                        pass
            g = pd.concat([old, g], ignore_index=True)
        if write(p, tidy(name, g)):
            changed.append(f"{name}/{stem}")
    return changed


def compact(through_month):
    """through_month(YYYYMM)까지의 월 파일을 연 파일로 합친다."""
    done = []
    for name, d in DATASETS.items():
        if not d.hot:
            continue
        for p in files(name):
            if len(p.stem) == 7 and p.stem.replace("-", "") <= through_month:
                y = DATA / name / f"{p.stem[:4]}.parquet"
                parts = [pd.read_parquet(x) for x in (y, p) if x.exists()]
                write(y, tidy(name, pd.concat(parts, ignore_index=True)))
                p.unlink()
                done.append(f"{name}/{p.stem}")
    return done


def last_date(name):
    col = DATASETS[name].date
    return max((str(pd.read_parquet(p, columns=[col])[col].astype(str).max()) for p in files(name)[-2:]), default=None)


def calendar(since=None):
    """거래일 = 주가가 있는 날."""
    fs = [p for p in files("prices") if since is None or p.stem[:4] >= since[:4]]
    return sorted({d for p in fs for d in pd.read_parquet(p, columns=["일자"])["일자"].unique()})


# ------------------------------------------------------------------ state.json
def load_state():
    p = DATA / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _dump(state):
    return json.dumps(state, sort_keys=True, ensure_ascii=False, indent=1)


def save_state(state):
    """자료별 마지막 날짜를 다시 재서 저장. 시각 말고 바뀐 것이 없으면 쓰지 않는다."""
    old = load_state()
    ds = {name: {"last": last_date(name)} for name in DATASETS if files(name)}
    for name in ("fred", "ecos"):
        if name in ds:
            ds[name]["series"] = read(name).dropna(subset=["value"]).groupby("series")["date"].max().to_dict()
    if "financials" in ds:      # 분기 자료는 회계연도 대신 마지막 이용 가능일을 적는다
        ds["financials"]["last"] = read("financials", since=str(now().year - 1))["available_date"].dropna().max()
    state = {**state, "datasets": ds, "updated_at": old.get("updated_at")}
    if _dump(old) == _dump(state):
        return False
    state["updated_at"] = now().isoformat(timespec="seconds")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "state.json").write_text(_dump(state) + "\n", encoding="utf-8")
    return True
