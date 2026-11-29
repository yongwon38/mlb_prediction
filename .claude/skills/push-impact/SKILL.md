---
name: push-impact
description: main 에 push 하거나 병합하기 전에, 이번 변경이 배포에서 무엇을 다시 돌리게 하는지(스냅샷 재배포 / 전 시즌 웹 데이터 재생성 / SHAP 재계산) 점검할 때 사용. 커밋·push·병합 직전, 또는 사용자가 배포 영향을 물을 때.
---

# push 전 배포 영향 점검

main push 는 자동 배포된다. 바뀐 파일에 따라 비용이 크게 다르므로 push 전에 아래를 확인하고 사용자에게 알린다.

## 1. 바뀐 파일 목록
```
git fetch origin
git diff --name-only origin/main...HEAD
git status --short
```

## 2. 분류
| 바뀐 경로 | 배포에서 일어나는 일 | 시간 |
|---|---|---|
| `web/**` 만 | 웹 데이터 스냅샷으로 빌드·재배포 | 수 분 |
| `ops.py` 의 `WEB_CODE` 파일 (`export_web_data.py`, `export_sim_starts.py`, `export_similar.py`, `stuff_pipeline.py`, `stuff_model.py`, `hof_net.py`, `hof_net_r.py`) | web_id 변경 → 전 시즌 웹 데이터 재생성 후 배포 | 수 시간 |
| `models/**` | web_id 변경 → 전 시즌 재생성 + shap 워크플로가 전 시즌 SHAP·HOF Shapley 재계산 | 수 시간 이상 |
| `.github/**`, `ops.py`, `data_store.py`, `requirements.txt` | deploy 트리거. 워크플로·의존성 변경이면 실패 위험 | 확인 필요 |
| 업무일지·`CLAUDE.md`·`.claude/**`·`experiments/**`·`notebooks/**`·`paper/**` | 배포 트리거 아님 | — |

`WEB_CODE` 와 deploy `paths` 는 바뀔 수 있으므로 매번 `ops.py` 의 `WEB_CODE` 정의와 `.github/workflows/deploy.yml` 의 `paths` 를 직접 확인한다.

## 3. 보고
- 분류 결과와 예상 시간을 사용자에게 말하고, 수 시간 걸리는 경우는 push 전에 승인을 받는다
- 모델 변경은 shap 워크플로에 맡기고 로컬에서 Shapley 를 다시 계산하지 않는다
- 업무일지만 바꾸는 커밋 메시지에는 `[skip ci]` 를 붙인다
