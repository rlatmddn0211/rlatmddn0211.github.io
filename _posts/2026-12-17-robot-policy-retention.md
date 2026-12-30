---
layout: post
title: "로봇의 성공률은 35.80% 그대로였다. 성공한 사례도 같았을까?"
date: 2026-12-17 09:00:00 +0900
categories: [Robot Learning]
tags: [Meta-World, SAC, Reinforcement Learning]
description: "Meta-World에서 로봇을 32,000스텝 더 학습시켰습니다. 최종 성공률은 같았지만, 같은 조건에서 다시 평가해 보니 결과가 뒤집힌 경우가 146건 있었습니다."
pin: true
---

버튼을 누르는 로봇이 어제 성공한 위치에서 오늘도 성공할까요? 다른 위치에서 대신 성공했다면 평균 성공률은 그대로일 수 있습니다. 추가 학습이 기존 행동을 얼마나 보존하는지 알아보려면 **학습 전후에 같은 사례를 짝지어야 합니다.**

[Practice Allocation](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets) 실험 중 이 문제가 가장 뚜렷했던 조건을 골랐습니다. 과거에 성공한 에피소드의 행동을 우선 보호하며 학습했을 때, 학습을 멈춘 경우와 최종 성공률이 소수점 둘째 자리까지 같았습니다.

## 716건에서 716건으로

서랍 열기, 서랍 닫기, 물체 밀기, 버튼 누르기 네 과제를 Meta-World 시뮬레이터에서 평가했습니다. 과제마다 초기 상태와 목표를 고정한 50개 사례를 사용했습니다. 출발 정책 5개에서 각각 두 번씩 후속 학습을 진행해, 한 방법당 학습 전후를 비교할 수 있는 쌍이 2,000개였습니다. 같은 사례와 출발 정책이 반복되므로 2,000개를 독립 실험으로 볼 수는 없습니다.

| 학습 전 결과 | 추가 학습 후 성공 | 추가 학습 후 실패 | 합계 |
|---|---:|---:|---:|
| 성공 | 643 | **73** | 716 |
| 실패 | **73** | 1,211 | 1,284 |
| 합계 | 716 | 1,284 | 2,000 |

[공개한 평가 요약값](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets/blob/main/archive/06_retention_interventions/68_retention_intervention_result_review_v1/results/20261028T072607Z_review_323af171/evidence_record.json)에서 사례 수로 환산한 표입니다. 학습 전과 후에 모두 성공한 경우는 643건입니다. 원래 성공하던 716건 중 73건, 약 **10.2%**는 실패로 바뀌었습니다. 반대로 원래 실패하던 1,284건 중 73건이 성공으로 바뀌었습니다.

전체 2,000쌍을 분모로 삼으면 성공 획득과 상실이 각각 3.65%p입니다. 두 변화가 정확히 상쇄되면서 성공률은 35.80%로 유지됐습니다.

여기서 한 단계 더 거슬러 올라가 봤습니다. 성공으로 바뀐 73건 중 **41건은 이전 체크포인트에서 성공했다가 추가 학습 직전에 실패한 사례**였습니다. 이 41건을 회복으로 분류하면 앞선 두 시점에서 모두 실패하다가 이번에 성공한 경우는 32건입니다.

## 어떤 행동을 보호했나

사전 학습 20만 스텝 이후 버튼 누르기를 집중적으로 8천 스텝 연습했습니다. 이때의 정책을 복사해 고정하고, 3만 2천 스텝을 더 학습하는 동안 비교 기준으로 삼았습니다.

기존 행동을 보호하기 위해 같은 관측에서 고정 정책과 현재 정책이 선택하는 행동 분포의 차이 `KL(고정 정책 || 현재 정책)`를 SAC의 actor 손실에 더했습니다. SAC가 학습용 경험을 뽑는 방식은 유지했습니다. 바꾼 부분은 **행동 분포를 비교할 때 어떤 관측을 가져오는가**입니다.

- **일반 경험 보호**에서는 과거 훈련 에피소드에서 성공 여부와 관계없이 관측을 골랐습니다.
- **성공 경험 우선 보호**에서는 성공했던 훈련 에피소드에서 먼저 골랐습니다. 해당 과제와 수집 시기에 성공 기록이 없으면 일반 경험으로 채웠습니다.

두 조건에서 과제별·시기별 표본 수와 손실 계수를 맞췄습니다. 성공한 에피소드에도 불필요한 움직임은 섞여 있을 수 있습니다. 에피소드의 성공 기록만으로 어떤 동작이 꼭 필요했는지는 판단하기 어렵습니다.

## 무엇과 비교하느냐에 따라 달라지는 결론

| 학습 조건 | 최종 성공률 | 성공 획득 | 성공 상실 |
|---|---:|---:|---:|
| 학습 중단 | 35.80% | 0.00%p | 0.00%p |
| 기본 SAC | 34.70% | 3.90%p | 5.00%p |
| Actor 학습률 절반 | 35.25% | 3.95%p | 4.50%p |
| 일반 경험 보호 | 33.25% | 2.25%p | 4.80%p |
| 성공 경험 우선 보호 | 35.80% | 3.65%p | 3.65%p |

일반 경험을 보호했을 때보다 성공 경험을 우선 보호했을 때 최종 성공률이 **2.55%p** 높았습니다. 하지만 과제별로 보면 버튼 누르기에서는 11.8%p 올랐고 서랍 닫기에서는 2.4%p 내렸습니다.

기본 SAC와 비교하면 차이는 **+1.10%p**로 줄어듭니다. 관측한 정책들을 고정하고 평가 사례를 짝지어 다시 뽑아 계산한 95% 구간은 −0.25%p에서 +2.45%p였습니다. 출발 정책 다섯 개 중 하나를 제외하면 차이가 0이 되는 경우도 있었습니다. 이 결과만으로 성공 경험 우선 보호가 기본 SAC보다 안정적으로 낫다고 결론 내리기는 어렵습니다.

다음으로 확인하고 싶은 건 버튼 근처까지 도달한 뒤의 행동입니다. [같은 초기 상태에서 두 정책을 비교한 영상](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets#일반-경험-보호와-성공-경험-우선-보호)에는 한 정책만 버튼을 누른 사례와 결과가 반대로 나온 사례가 함께 있습니다. 두 정책이 버튼에 접근하는 거리와 실제 누른 깊이를 따로 기록하면, 접근과 접촉 중 어느 단계에서 차이가 났는지 좁힐 수 있습니다.

## 실험 자료

- [평가 사례와 체크포인트 구성](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets/blob/main/archive/06_retention_interventions/64_gain_loss_recovery_baseline_v1/README.md)
- [보호할 관측을 뽑는 규칙과 실험 설계](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets/blob/main/archive/06_retention_interventions/66_retention_intervention_queue_v1/README.md)
- [고정 정책과 현재 정책의 KL 손실 구현](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets/blob/main/archive/06_retention_interventions/66_retention_intervention_queue_v1/retention_learning.py#L319-L337)
- [전체 결과와 출발 정책별 차이](https://github.com/rlatmddn0211/Robot-Learning-under-Limited-Practice-Budgets/blob/main/archive/06_retention_interventions/68_retention_intervention_result_review_v1/results/20261028T072607Z_review_323af171/report_ko.md)
