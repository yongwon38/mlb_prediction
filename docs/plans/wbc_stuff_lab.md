# 월드베이스볼클래식(WBC) 데이터 수집 및 Stuff Lab 연동 가이드

본 문서는 MLB Statcast 인프라로 측정된 **월드베이스볼클래식(WBC)** 투구 트래킹 데이터를 수집하여, KBO 및 NPB 소속 국가대표 투수들의 구위(Stuff+)와 피칭 디자인을 분석할 수 있도록 웹 애플리케이션(`stuff-lab`)에 반영하는 전체 엔지니어링 절차를 다룹니다.

---

## 1. 아키텍처 개요 및 핵심 원리

WBC 본선 경기는 MLB 사무국이 주관하므로 전 구장에 호크아이(Hawk-Eye) 트래킹 시스템이 가동되며, 모든 물리량 데이터가 MLB 정규시즌과 **동일한 척도와 스키마**로 기록됩니다. 또한 2026년 2월부터 Baseball Savant가 **WBC 전용 Statcast Search** 페이지를 공식 오픈하면서 2023년 및 2026년 대회의 투구 단위(Pitch-by-Pitch) 데이터를 완벽하게 추출할 수 있게 되었습니다.

```
[데이터 수집]                      [전처리 및 모델 추론]               [서비스 서빙 (Vercel)]
Baseball Savant WBC Search  ───►  단위 변환 (ft → inch)        ───►  Next.js 프론트엔드
MLB Stats API (sportId=51)        좌우 대칭 정규화 및 결측치 처리       (리그 필터: MLB / WBC)
         │                        기존 MLB 학습 모델로 추론만 수행       한·일 선수 한글명 매핑
         ▼                                 │
   Raw Pitch CSV / JSON                    ▼
                                  Stuff+ 산출 (MLB 평균 = 100)
```

---

## 2. WBC 트래킹 데이터 수집 파이프라인 (2가지 방식)

프로젝트의 데이터 갱신 주기에 따라 **CSV 일괄 다운로드 방식(배치 처리)** 또는 **MLB Stats API + Gamefeed 연동 방식(경기별 상세 수집)**을 선택할 수 있습니다.

### 방법 A: Baseball Savant WBC 전용 Search 엔드포인트 활용 (권장)

Baseball Savant의 WBC 전용 검색 엔드포인트에 쿼리 파라미터를 전달하면 투구별 118개 컬럼이 포함된 Statcast CSV 데이터를 직접 내려받을 수 있습니다.

* **웹 검색 UI 주소:** `https://baseballsavant.mlb.com/statcast-search-world-baseball-classic`
* **주요 필터 파라미터:**
  * `hfSea`: 대회 연도 (`2026|`, `2023|` 또는 `2026|2023|`)
  * `team`: 국가대표팀 코드 (`KOR` = 대한민국, `JPN` = 일본, `TPE` = 대만, `USA` = 미국 등)
  * `player_type`: `pitcher`

#### Python 수집 스크립트 예시 (`fetch_wbc_savant.py`)

```python
import io
import pandas as pd
import requests

def fetch_wbc_statcast_data(seasons: list[int], team_code: str = "") -> pd.DataFrame:
    """
    Baseball Savant에서 WBC 투구 단위 Statcast 데이터를 다운로드합니다.
    """
    season_str = "|".join(str(s) for s in seasons) + "|"
    
    # WBC 전용 Statcast Search CSV 엔드포인트
    url = "https://baseballsavant.mlb.com/statcast-search-world-baseball-classic/csv"
    params = {
        "all": "true",
        "hfSea": season_str,
        "player_type": "pitcher",
        "team": team_code,       # 빈 문자열("")이면 전체 참가국 조회, "KOR" 또는 "JPN" 지정 가능
        "min_pitches": "0",
        "min_results": "0",
        "group_by": "name",
        "sort_col": "pitches",
        "sort_order": "desc",
        "type": "details"        # 투구 단위(pitch-by-pitch) 로우 데이터 요청
    }
    
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; StuffLabDataBot/1.0)"
    }
    
    response = requests.get(url, params=params, headers=headers, timeout=60)
    response.raise_for_status()
    
    df = pd.read_csv(io.StringIO(response.text), low_memory=False)
    return df

if __name__ == "__main__":
    # 2023년 및 2026년 WBC 한국·일본 대표팀 투수 데이터 수집
    df_kor = fetch_wbc_statcast_data([2023, 2026], team_code="KOR")
    df_jpn = fetch_wbc_statcast_data([2023, 2026], team_code="JPN")
    
    df_wbc = pd.concat([df_kor, df_jpn], ignore_index=True)
    df_wbc.to_parquet("wbc_kor_jpn_pitches.parquet", index=False)
    print(f"총 {len(df_wbc)}개의 투구 데이터 수집 완료")
```

---

### 방법 B: MLB Stats API (`sportId=51`) 및 Gamefeed JSON 연동

특정 경기의 실시간 투구 데이터나 경기 맥락 정보를 세밀하게 가져와야 할 때는 MLB 공식 Stats API에서 WBC 고유 ID인 `sportId=51`을 조회하여 `game_pk` 목록을 확보한 뒤, Savant Gamefeed 엔드포인트를 호출합니다.

1. **WBC 경기 일정 및 `game_pk` 조회:**
   * `GET https://statsapi.mlb.com/api/v1/schedule?sportId=51&season=2026`
2. **개별 경기 트래킹 데이터(Gamefeed) 조회:**
   * `GET https://baseballsavant.mlb.com/gf?game_pk={game_pk}`
   * 응답 JSON 내부의 `team_home`, `team_away` 배열에 각 투구의 구속(`start_speed`), 회전수(`spin_rate`), 유도 수직 무브먼트(`ivb`), 수평 무브먼트(`hb`), 익스텐션(`extension`)이 정리되어 있어 별도의 단위 변환 없이 즉시 사용할 수 있습니다.

---

## 3. 데이터 전처리 및 물리량 피처 엔지니어링

수집한 WBC 로우 데이터를 기존 Stuff Lab의 모델 입력 스키마와 일치시키기 위해 다음과 같은 전처리를 수행해야 합니다.

### 3.1 단위 변환 및 핵심 피처 추출

Statcast CSV 원본의 무브먼트(`pfx_x`, `pfx_z`)와 릴리스 포인트(`release_pos_x`, `release_pos_z`)는 피트($\text{ft}$) 단위로 제공되므로, 피칭 디자인 표준인 인치($\text{in}$) 단위로 변환하고 투수 시점(Pitcher's Perspective)으로 부호를 맞춰줍니다.

* **유도 수직 무브먼트 (Induced Vertical Break, $\text{IVB}$):**
  $$\text{IVB (in)} = \text{pfx\_z} \times 12$$
* **수평 무브먼트 (Horizontal Break, $\text{HB}$ - 포수 시점 $\rightarrow$ 투수 시점 변환):**
  $$\text{HB (in)} = -\text{pfx\_x} \times 12$$
* **좌완 투수 대칭 정규화 (Handedness Mirroring):**
  MLB 학습 모델에 입력할 때 좌투수($\text{p\_throws} = \text{'L'}$)와 우투수($\text{p\_throws} = \text{'R'}$)의 횡적 궤적을 동일 선상에서 평가하기 위해 좌투수의 수평 지표에 $-1$을 곱해 정규화합니다.
  $$\text{HB}_{\text{norm}} = \begin{cases} \text{HB} & \text{if } \text{p\_throws} = \text{'R'} \\ -\text{HB} & \text{if } \text{p\_throws} = \text{'L'} \end{cases}$$
  $$\text{Release\_X}_{\text{norm}} = \begin{cases} -\text{release\_pos\_x} & \text{if } \text{p\_throws} = \text{'R'} \\ \text{release\_pos\_x} & \text{if } \text{p\_throws} = \text{'L'} \end{cases}$$

### 3.2 주무기 대비 변화구 상대 피처 (Differential Features) 계산

체인지업(CH), 스플리터(FS), 슬라이더(SL) 등 세컨더리 구종의 Stuff+를 정확히 산출하려면 **해당 투수의 패스트볼(FF/SI) 평균 대비 차이값**을 계산해야 합니다. 이때 WBC는 표본이 작으므로 **대회 전체에서 해당 투수가 던진 주무기 패스트볼의 평균값**을 기준으로 삼습니다.

* $\Delta v_0 = v_{0,\text{pitch}} - \bar{v}_{0,\text{fastball}}$
* $\Delta \text{IVB} = \text{IVB}_{\text{pitch}} - \overline{\text{IVB}}_{\text{fastball}}$
* $\Delta \text{HB} = \text{HB}_{\text{norm, pitch}} - \overline{\text{HB}}_{\text{norm, fastball}}$

### 3.3 2023년 vs 2026년 스트라이크 존 좌표계 변경 주의사항 (Location+ 반영 시)

Baseball Savant는 2026시즌부터 ABS(자동 볼·스트라이크 판정 시스템) 기준에 맞추기 위해 홈플레이트 통과 좌표(`plate_x`, `plate_z`)와 스트라이크 존 상하단(`sz_top`, `sz_bot`)의 측정 기준점을 변경했습니다.

* **2025년 이전 (2023 WBC 포함):** 홈플레이트 **전면(Front-of-plate, $y \approx 17\text{ in}$)** 통과 기준
* **2026년 이후 (2026 WBC 포함):** 홈플레이트 **중앙(Middle-of-plate, $y \approx 8.5\text{ in}$)** 통과 기준

> **주의:** 물리적 구위만 평가하는 **Stuff+** 모델에는 `plate_x`, `plate_z`가 들어가지 않으므로 영향이 없습니다. 그러나 탄착군 기반의 **Location+** 모델을 함께 구동한다면, 2023 WBC 데이터의 `plate_z`를 2026년 기준에 맞추기 위해 투구 입사각(Vertical Approach Angle, $\text{VAA}$)을 이용한 위치 보정($\Delta y = 8.5\text{ in}$ 구간의 낙차 반영)을 거치거나 연도별 정규화를 분리해야 합니다.

---

## 4. Stuff+ 모델 추론 (Inference) 전략

### 4.1 핵심 원칙: "학습(Train)은 MLB로, 추론(Predict)만 WBC로"

WBC 데이터만 따로 떼어내어 모델을 새로 학습시키면 표본 부족으로 인해 심각한 과적합(Overfitting)이 발생하고, "메이저리그 기준에서 이 선수의 공이 얼마나 위력적인가?"라는 비교 척도를 잃게 됩니다. 따라서 반드시 다음 원칙을 지킵니다.

1. **Baseline 모델 고정:** MLB 정규시즌 투구 데이터($N > 700,000\text{ pitches/season}$)로 학습된 기존 Stuff+ 모델(LightGBM, XGBoost 등)의 가중치와 구종별 MLB 평균($\mu_{\text{MLB, pitch\_type}}$) 및 표준편차($\sigma_{\text{MLB, pitch\_type}}$) 파라미터를 그대로 불러옵니다.
2. **WBC 데이터 추론 및 스케일링:** WBC 각 투구에 대해 기대 득점 가치 변화량($\hat{y}_i = E[\Delta \text{Run Value}]$)을 예측한 뒤, **MLB 정규시즌 분포 파라미터**를 사용해 스케일링합니다.

$$\text{Stuff+}_{i} = 100 + \left( \frac{-\hat{y}_i - (-\mu_{\text{MLB, pitch\_type}})}{\sigma_{\text{MLB, pitch\_type}}} \right) \times 10$$

*(투수 입장에서는 기대 득점 가치 $\hat{y}_i$가 음수일수록 위력적인 공이므로 부호를 반전시켜 100 이상이 좋은 구위가 되도록 변환합니다.)*

### 4.2 Python 추론 파이프라인 예시

```python
import joblib
import numpy as np
import pandas as pd

# 1. 기존 MLB 데이터로 학습된 모델 및 구종별 통계치(평균, 표준편차) 로드
stuff_model = joblib.load("models/mlb_stuff_plus_lgbm.pkl")
mlb_baselines = pd.read_json("models/mlb_pitch_type_baselines.json") 
# 구조 예시: {"FF": {"mean_rv": -0.002, "std_rv": 0.011}, "FS": {"mean_rv": -0.008, "std_rv": 0.014}, ...}

FEATURES = [
    "release_speed", "release_spin_rate", "release_extension",
    "release_pos_x_norm", "release_pos_z", "ivb_in", "hb_norm_in",
    "arm_angle", "diff_speed_from_ff", "diff_ivb_from_ff", "diff_hb_from_ff"
]

def score_wbc_pitches(df_wbc: pd.DataFrame) -> pd.DataFrame:
    # 결측치가 없는 유효 트래킹 투구만 필터링
    df_valid = df_wbc.dropna(subset=FEATURES).copy()
    
    # 모델로 투구별 기대 Run Value 예측
    df_valid["pred_rv"] = stuff_model.predict(df_valid[FEATURES])
    
    # MLB 구종별 평균/표준편차를 매핑하여 Stuff+ 산출
    def calc_stuff_plus(row):
        pt = row["pitch_type"]
        if pt not in mlb_baselines:
            return np.nan
        mu = mlb_baselines[pt]["mean_rv"]
        sigma = mlb_baselines[pt]["std_rv"]
        # 부호 반전: 낮은 Run Value가 높은 Stuff+를 의미
        return 100.0 + (((-row["pred_rv"]) - (-mu)) / sigma) * 10.0

    df_valid["stuff_plus"] = df_valid.apply(calc_stuff_plus, axis=1)
    return df_valid
```

---

## 5. 데이터베이스 스키마 확장 및 KBO/NPB 선수 매핑

MLB Statcast 데이터에는 선수 이름이 영문(`Won Tae In`, `Hiromi Itoh` 등)으로만 표기되며 소속팀도 국가대표팀(`KOR`, `JPN`)으로만 남습니다. 한국·일본 야구 팬들의 검색 편의성을 높이려면 **MLB `player_id` 기반의 선수 메타데이터 매핑 테이블**을 구축해야 합니다.

### 5.1 테이블 스키마 설계 (PostgreSQL / Supabase 기준)

#### 1) `player_metadata` (선수 마스터 및 다국어 매핑 테이블)
| 컬럼명 | 타입 | 설명 | 예시 데이터 |
| :--- | :--- | :--- | :--- |
| `mlb_player_id` | `INT (PK)` | MLB/Savant 고유 선수 ID (`pitcher` 컬럼과 조인) | `687330` |
| `name_en` | `VARCHAR` | Statcast 영문 표기명 | `Tae In Won` |
| `name_kr` | `VARCHAR` | 한국어 표기명 (검색 및 UI 표시용) | `원태인` |
| `name_jp` | `VARCHAR` | 일본어/원어 표기명 (선택) | `-` |
| `national_team` | `VARCHAR(3)` | WBC 참가 국가 코드 | `KOR` |
| `domestic_league` | `VARCHAR(10)` | 원소속 리그 (`KBO`, `NPB`, `MLB`, `MiLB`) | `KBO` |
| `domestic_team` | `VARCHAR` | 원소속 구단명 | `삼성 라이온즈` |
| `throws` | `CHAR(1)` | 투구 손 (`R` / `L`) | `R` |

#### 2) `pitch_arsenal_summary` (시즌/대회별 구종 요약 테이블)
기존 MLB 요약 테이블에 `dataset_type`과 `tournament_year` 컬럼을 복합키로 추가하여 MLB 정규시즌 성적과 WBC 대회 성적을 하나의 테이블에서 유연하게 관리합니다.

| 컬럼명 | 타입 | 설명 | 예시 데이터 |
| :--- | :--- | :--- | :--- |
| `mlb_player_id` | `INT` | 선수 고유 ID | `808963` (다카하시 히로토) |
| `dataset_type` | `VARCHAR` | 데이터 구분 (`MLB_REG`, `WBC`) | `WBC` |
| `season` | `INT` | 시즌 또는 대회 연도 (`2023`, `2026`) | `2026` |
| `pitch_type` | `VARCHAR` | 구종 코드 (`FF`, `FS`, `SL`, `CU` 등) | `FS` (스플리터) |
| `pitch_count` | `INT` | 구사 투구 수 | `42` |
| `usage_pct` | `FLOAT` | 구사율 ($\%$) | `34.1` |
| `avg_velo_kmh` | `FLOAT` | 평균 구속 ($\text{km/h}$, $\text{mph} \times 1.60934$) | `146.8` |
| `avg_spin_rate` | `FLOAT` | 평균 회전수 ($\text{rpm}$) | `1420` |
| `avg_ivb_in` | `FLOAT` | 평균 유도 수직 무브먼트 ($\text{in}$) | `3.2` |
| `avg_hb_in` | `FLOAT` | 평균 수평 무브먼트 ($\text{in}$) | `9.8` |
| `stuff_plus` | `FLOAT` | 산출된 평균 Stuff+ | `124.5` |

---

## 6. 프론트엔드 (UI/UX) 반영 및 도메인 고려사항

웹 대시보드(`stuff-lab`)에 WBC 모드를 추가할 때 다음 요소들을 반영하면 분석의 깊이와 사용자 경험을 크게 끌어올릴 수 있습니다.

### 6.1 주요 UI 컴포넌트 추가 사항
1. **데이터셋/리그 스위처 (Global Filter):**
   * 상단 네비게이션에 `[MLB 정규시즌]` | `[WBC (KBO·NPB 대표팀)]` 탭을 배치하고, WBC 탭 선택 시 소속 리그 필터(`전체` / `KBO 소속` / `NPB 소속` / `MLB 소속`)와 대회 연도 필터(`2023 WBC` / `2026 WBC`)를 제공합니다.
2. **단위 변환 토글 ($\text{mph} \leftrightarrow \text{km/h}$):**
   * MLB 팬들에게는 $\text{mph}$가 익숙하지만, KBO/NPB 팬들은 구속을 $\text{km/h}$($1\text{ mph} = 1.60934\text{ km/h}$)로 인식합니다. 구속 표기 단위를 전환할 수 있는 토글 버튼을 추가하면 국내외 사용자 모두에게 높은 접근성을 제공합니다.
3. **MLB 평균 대비 무브먼트 비교 차트 (Movement Plot Overlay):**
   * 투수의 구종별 무브먼트 산점도($x$축: $\text{HB}$, $y$축: $\text{IVB}$)를 그릴 때, **배경에 MLB 동일 팔각도(Arm Angle) 투수들의 구종별 평균 무브먼트 타원(Ellipse)을 반투명하게 렌더링**합니다. 이를 통해 KBO/NPB 투수의 직구 라이징 궤적이나 스플리터 낙차가 메이저리그 평균 대비 얼마나 뛰어난지 직관적으로 보여줄 수 있습니다.

### 6.2 데이터 해석 시 UI 안내 배지 (도메인 주의사항)
* **소표본 경고 배지 (Small Sample Badge):**
  단기 토너먼트인 WBC 특성상 투수당 총 투구 수가 $30 \sim 150$구 내외에 불과합니다. 특정 구종 투구 수가 $N < 20$구일 경우 `표본 부족 (Small Sample)` 툴팁을 표시하고, 리더보드 기본 필터는 최소 투구 수 $30$구(구종별은 $10$구)로 낮추어 설정해야 선수들이 누락되지 않습니다.
* **WBC 공인구(Rawlings) 변수 안내:**
  WBC 대회는 KBO 공인구(스카이라인)나 NPB 공인구(미즈노)가 아닌 **MLB 공식 공인구(롤링스)**를 사용합니다. 롤링스 공인구는 솔기(Seam) 높이가 낮고 표면이 미끄러워 일부 KBO/NPB 투수들의 회전수나 변화구 무브먼트가 자국 리그 등판 시와 다르게 나타날 수 있다는 점을 대시보드 하단 안내문(Info Callout)으로 명시해 주면 전문적인 분석 사이트로서의 신뢰도를 높일 수 있습니다.