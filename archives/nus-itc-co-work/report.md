---
tags: [nus, metrology, inspection, collaboration]
last_updated: 2026-12-22
note_kind: "조사 보고서"
---

# NUS Shin Sunmi 교수팀과의 MI 협력 가능성

> **결론**: 신선미(Shin Sunmi) 교수팀이 열을 측정해 온 시편은 **두께 100 nm에서 길이 600 µm까지**입니다. 이 범위에서 보면 **절연막 시편의 열물성 비교**(막 두께 50~200 nm)가 가장 가까운 협력 주제입니다. 박막 열전도도는 상용 장비와 위탁 측정으로도 잴 수 있으므로 **교수팀 방식의 이점**을 먼저 확인해야 합니다(6절). 100~600 µm 결함도 그 크기보다 얕게 있으면 열로 볼 수 있습니다(자체 계산, 실제 검출 실적은 미확인). HBM에서는 **접합층의 열저항 측정**이 알맞은 주제이지만, 교수팀이 계면이나 접합층을 잰 실적이 없어 측정법 확인이 먼저입니다(7절). 다만 **구분할 수 있는 결함 크기는 깊이에 비례해 커지고**(자체 계산으로 깊이 50 µm면 약 10~50 µm) 웨이퍼 전체를 훑기에는 느려서, 웨이퍼 Inspection보다 **접합 품질 선별, 불량 분석**에 맞습니다. 교수가 2025년에 창업한 **히트메트릭엑스**가 적층 칩의 접합 결함 검사 장비를 개발하고 있으나 검출 성능을 공개하지 않아, 정답을 아는 시편으로 먼저 검증해야 합니다. 온도 기반 측정이 **양산에 적용할 만한 반복 재현성**을 갖는지도 공개 자료가 없어 질문지로 확인해야 합니다(12절).

| 협력 주제 | 판단 | 근거 |
|---|---|---|
| 절연막의 열물성 계측 (시험 시편, offline) | **가능성 높음** | 100 nm SiO₂ 리본, 단일 나노리본을 직접 측정한 실적. 기판에 붙은 50~200 nm 막은 다른 연구팀의 측정 사례. 상용 장비도 있어 교수팀 방식의 이점은 확인 필요 (6절) |
| HBM 접합층의 열저항 계측 (offline) | **사전 검토** | 다른 연구팀이 hybrid bonding 층을 레이저 방식으로 측정. 교수팀의 계면, 접합층 실적은 미확인 (7절) |
| 적층 칩의 접합 결함 선별 (칩 단위) | **사전 검토** | 히트메트릭엑스의 첫 제품 목표와 일치. 검출 크기와 속도는 미공개 (4, 5절) |
| 적층 칩의 열전도 지도, 공정 중 웨이퍼 온도 | **사전 검토** | 마이크로 히터와 센서 제작 기술과 이어짐. 열전도 지도 실적은 없고 센서 웨이퍼는 이미 상용화 |
| EUV pellicle의 방사율 측정 | **사전 검토** | 100 nm 리본의 열복사를 직접 잰 실적과 구조가 비슷함. 실제 막 온도(600 ℃ 이상)에서 잴 수 있는지는 미확인 (8절) |
| 막 두께, 선폭 등 dimension 계측 | **우선순위 낮음** | 두께는 간접 측정만 가능하고 기존 장비가 유리, 선폭은 사례를 찾지 못함 (6절) |
| 피코초 초음파로 매몰 구조 계측 | **우선순위 낮음** | 공동 저자로 참여한 분석 연구, 상용 장비가 이미 있음 |
| 깊은 층, 층간 결함의 웨이퍼 전수 검사 | **맞지 않음** | 깊을수록 작은 결함이 안 보이고, 웨이퍼 한 장에 약 79시간 (센서 1개, 50 µm 간격, 점당 10 ms 가정, 5절) |
| 10~20 nm pattern 결함 검사 | **맞지 않음** | 시편 평균을 재는 방식이라 위치가 나오지 않고, 15 nm void의 추정 신호는 측정 하한의 1/180 이하 (3절) |

## MI 적용 분야별 가능성

MI(계측과 검사)에서 열 측정을 쓸 수 있는 주요 분야를 한 표에 모았습니다(HBM 외 추가 후보는 8절). **박막 시편의 품질 비교**가 1순위이고, 접합층 열저항과 접합 결함 선별은 시편으로 검증한 뒤 판단할 후보입니다. 판단은 이 교수팀, 회사와의 협력 우선순위이며, 양산에 맞는지는 따로 평가해야 합니다(12절).

| 구분 | 분야 | 판단 | 열로 얻는 정보 | 신 교수, 회사 기술과의 접점 | 기존 기술과 비교 |
|---|---|---|---|---|---|
| 계측 | 박막 품질 비교 (시험 시편) | **가능성 높음** | 공정, 기공에 따른 열전도도 변화. 두께와 계면의 영향이 섞이므로 두께를 따로 재고 같은 구조끼리 비교 | SiO₂ 리본 [4], Cu 박막 [5], Ge₂Sb₂Te₅ 나노리본 [6] 측정. 기판에 붙은 절연막을 잰 실적은 찾지 못함 | 상용 열반사 장비 [47]와 위탁 측정 [69]이 있음. 기공은 X선 반사율과 타원 기공 측정으로도 분석 [68] |
| 계측 | 접합층, 계면의 열저항 | **사전 검토** | 재료, 공정 조건별 열저항 비교 | 계면과 접합층을 직접 잰 실적은 미확인 | 다른 기관이 접합 시편을 레이저 방식으로 측정 [20, 21, 22] |
| 계측 | 적층 칩의 열전도 지도 | **사전 검토** | TSV, 접합층의 자리별 열전도 | 마이크로 히터와 센서 제작, 3ω. 지도 실적은 없음 | 다른 기관이 칩을 층별로 갈아내고 0.2 µm 간격으로 측정, 분해능은 약 1.7 µm [40]. 완성된 칩을 그대로 본 것은 아님 |
| 계측 | 공정 중 웨이퍼 온도 | **사전 검토** | 식각, 접합 공정의 온도 분포 | MEMS 온도계 제작. 회사도 in-situ 온도 모니터링을 계획 [29] | 식각용 센서 웨이퍼가 상용화되어 있음 (정확도 0.2 ℃ 이내, 제조사 사양 [38]) |
| 계측 | 막 두께, 선폭 등 치수 | **우선순위 낮음** | 두께는 열 모델로 간접 추정 | 선폭 측정 사례를 찾지 못함 | 타원계측 [50], OCD [49]가 유리 (6절) |
| 계측 | 이온 주입, anneal 모니터링 | **우선순위 낮음** | 표면 근처의 손상과 열처리 변화 | 실적 없음 | 열파 방식 inline 장비를 양산에 사용 [36, 67] |
| 검사 | 접합 결함 선별 (칩 단위) | **사전 검토** | void, 박리. 틈이 없는 약한 접합은 추가 확인 필요 | 히트메트릭엑스의 첫 제품 목표 [29], 성능은 미공개 | 초음파 한계 약 10 µm [59], 1 µm void를 찾는다는 inline 장비 [19]. 둘 다 Onto Innovation의 발표 |
| 검사 | 깊은 층 결함의 웨이퍼 전수 검사 | **맞지 않음** | 깊을수록 작은 결함을 구분할 수 없음 (5절) | 웨이퍼 단위 측정 실적 미확인 | 센서 1개로 차례로 재면 약 79시간(가정), 초음파는 10~40분 [39] |
| 검사 | 10~20 nm pattern 결함 | **맞지 않음** | 시편 평균값이라 위치가 나오지 않음 (3절) | 최근 4년 논문 38편 중 결함 검사 0편 | E-beam이 10 nm 미만 감도를 보고 [13] |
| 불량 분석 | short, leak 위치 찾기 | **우선순위 낮음** | 전기를 걸었을 때 발열 지점과 깊이. 시험 시편의 가장 좋은 조건에서 깊이 오차 약 1.7~2.5 µm [41] | 신호 해석은 비슷하나 불량 분석 실적 미확인 | lock-in thermography가 상용화되어 있음 [34] |
| 불량 분석 | 동작 중인 소자의 발열 분포 | **우선순위 낮음** | 전류별 발열과 금속 접점의 열 차이 | 탐침 열현미경(SThM) 실적 미확인 | 다른 기관의 SThM 측정 사례 [14], 연구 단계 |

박막을 1순위로 둔 이유는 교수팀의 측정 실적과 가장 가깝고 시험 시편으로 바로 확인할 수 있기 때문입니다. **상용 장비보다 낫다는 뜻은 아닙니다.** 이온 주입과 short 위치 찾기는 상용 장비가 있는 데다 교수팀 실적도 없어 우선순위를 낮게 두었습니다. 박막도 상용 장비와 같은 시편을 재서 나은 점이 없으면, 협력보다 상용 장비나 위탁 측정이 알맞습니다. 양산 모니터링에 쓸 수 있는지는 반복 재현성을 확인한 뒤 판단합니다(12절).

깊은 hole의 형상(CD) 계측은 열이 아니라 중적외선 빛을 쓰는 기술이고 상용 장비가 있어 [42] 표에서 뺐습니다.

## 1. 교수와 연구실

- **소속**: 싱가포르국립대(NUS) 기계공학과 조교수, HEAT Lab 운영 [1]
- **경력**: UC San Diego 재료공학 박사(2019, 지도교수 Renkun Chen), 한양대 화학공학 학사와 석사 [1]
- **창업**: 2025년 9월 대전에 히트메트릭엑스(HeatMetricX) 설립, 대표이사 (4절) [26]
- **수상**: Nanoscale Emerging Investigators(2023), 미국세라믹학회 Global Young Investigator(2022), MIT Technology Review Innovators Under 35 Asia Pacific(2021) [1]
- **팀** (홈페이지 표기 기준): 연구원(Research Fellow) 2명, 박사과정 4명, 석사과정 1명, 방문 박사과정 3명. 주제는 나노 열전달, 마이크로 열전소자, 이종집적 칩의 hotspot 예측 등 [2]
- **반도체 산업 과제**: 2024년 5월 시작한 NUS와 TSMC의 공동 과제 2건 중 "고전력 웨이퍼 테스트용 열전 냉각"의 공동연구자. 책임자는 Aaron Thean 교수 [3]. 결함 검사 과제가 아니며, 현재 진행 여부는 공개 자료로 확인되지 않음

최근 4년(2022년 12월 22일 이후) 논문은 38편입니다. 열전 소재가 가장 많고, 웨이퍼 결함 검사를 다룬 논문은 없습니다.

![최근 4년 논문 38편의 주제 분포](figures/paper-topics.svg)

*그림 1. 논문 주제 분포. OpenAlex와 연구실 목록을 대조해 직접 분류했고, 학회 초록 2건과 동명이인 논문은 제외했습니다.*

## 2. 이 연구실이 잘하는 것: 아주 작은 열을 재는 기술

핵심 기술은 **시편을 띄워 재는 열측정 소자**(suspended device)입니다. 시편을 기판에서 띄운 뒤 한쪽을 가열하고 반대쪽 온도를 읽어, 나노 시편 하나를 지나는 열을 잽니다.

![시편을 띄워 재는 열측정 소자의 구조와 SEM 사진](figures/shin-2019-suspended-device.png)

*그림 2. 시편을 띄워 재는 열측정 소자의 구조(a)와 SEM 사진(b~f, 눈금 30 µm). 두께 100 nm SiO₂ 리본을 측정했고 온도 분해능은 약 0.1 mK입니다. 교수의 UC San Diego 시절 연구이며, 지금 연구실도 같은 계열의 소자를 씁니다. 출처: Shin 외, Nature Communications 10, 1377 (2019) [4], [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 원본 그대로 사용.*

**온도계의 분해능**

| 지표 | 값 | 비교 |
|---|---|---|
| 온도 | 약 0.1 mK (신 교수의 2019년 소자 [4]), 같은 계열의 방식으로 약 0.05 mK까지 (UC San Diego 지도교수 연구실, 2013년 [31]) | 탐침형 SThM 약 15 mK [32], 공정용 센서 웨이퍼의 정확도 약 200 mK [38]. 바이메탈 방식에는 약 0.004 mK 사례도 있음 [33] |
| 열 컨덕턴스 | 약 0.25 pW/K [4, 31] | NUS에서 2024년에 측정한 값 1.63 nW/K [8]보다 약 6,500배 작은 양 |
| 공간 | 센서와 시편 크기로 정해짐. 2019년 시편은 폭 6~12 µm, 길이 50~600 µm [4] | SThM 약 10 nm [32] |

온도는 매우 세밀하게 재지만 **위치를 세밀하게 나누는 기술은 아닙니다**. 위 값은 진공에서 기판과 떼어 놓은 소자로 얻은 것이므로, 센서를 웨이퍼에 대면 그대로 나오지 않습니다. NUS에서 만든 소자의 온도 분해능은 논문 초록에 없어 직접 확인해야 합니다. 온도 분해능(mK), 열 컨덕턴스, 열복사의 뜻은 별첨 A에 정리했습니다.

MI와 닿는 최근 논문은 다음과 같습니다 (최근 순).

| 연도 | 논문 | 측정 내용 | MI 관점의 의미 |
|---|---|---|---|
| 2026 | h-BN/SiO₂ 이중층, Nano Letters [11] | 단일층 h-BN 추가로 방사율 3.4배 증가 | 원자층 한 겹의 차이를 열로 구분 (평균값) |
| 2026 | GaN/BAs 계면, Advanced Science [12] | 계면 열전도 약 2,000 MW/m²K (**계산만**) | 접합 계면 해석 역량, 실측은 아님 |
| 2025 | 준탄도 열전도, ACS Nano [9] | grating을 넣은 열측정 소자, 1.5 W/mK | 미세 구조를 설계해 측정 감도를 높인 사례 |
| 2025 | F₁₆CuPc 나노리본, Nanoscale [10] | 나노리본 하나의 열전도도 약 0.3 W/mK | 나노 시편을 하나씩 옮겨 재는 기술 |
| 2024 | 폴라리톤 열전달, ACS Nano [8] | 나노 구조의 열 컨덕턴스 1.63 nW/K | 매우 작은 열 신호의 분리 측정 |
| 2023 | Dual-domain 3ω, Appl. Phys. Lett. [5] | 300 nm Cu 박막의 면 방향 열전도도 346 W/mK | 금속 박막 측정 실적. Cu는 4점 저항 측정으로 대부분 추정할 수 있어 이점이 작음 (6절) |
| 2023 | Ge₂Sb₂Te₅/SiO₂ 나노리본, Nanoscale [6] | 열복사와 열전도를 분리, 열복사 3.5배 증가 | 상변화 메모리(PCM) 계열 재료를 다룬 경험 |
| 2023 | 음향 포논 분석, Photoacoustics [7] | 금속막을 올린 GaAs의 초고속 분광 | 피코초 초음파와 같은 계열의 신호 해석 |

## 3. 측정 가능한 크기 범위

기술마다 볼 수 있는 크기가 다릅니다. 그림 3은 다른 기술이 구분한 크기와 신 교수팀이 측정한 시편의 크기를 한 눈금에 놓은 것입니다.

![기술별 관측 범위와 신 교수팀이 측정한 시편 범위](figures/scale-map.svg)

*그림 3. 길이 비교(로그 눈금). 주황은 구분하거나 검출한 크기, 파랑은 측정한 시편의 크기라서 서로 다른 값입니다. 출처: E-beam [13], SThM [14, 15], 피코초 초음파 [16], 열반사 이미징 [17, 23], Shin 교수 연구 [4, 5, 18].*

교수팀의 시편은 두께 100 nm에서 길이 600 µm까지 걸쳐 있습니다. 크기별로 나누면 다음과 같습니다.

| 크기 | 열로 관측 | 근거 |
|---|---|---|
| 100~600 µm | **시편은 가능, 결함은 조건부** | 기판에서 띄운 길이 50~600 µm 시편을 측정 [4]. 결함이라면 지름보다 얕게 있을 때 신호 변화가 약 1% 이상 (자체 계산, 5절) |
| 100 nm~12 µm | **조건부 가능** | 막 두께 100 nm와 300 nm, 리본 폭 6~12 µm 시편을 측정 [4, 5]. 결함이라면 표면 가까이에 있을 때만 구분 |
| 10~20 nm | **어려움** | 교수팀의 시편은 가장 작은 것이 100 nm 안팎. 이 영역은 E-beam과 SThM이 다룸 |

**시편의 크기는 결함 분해능이 아닙니다.** 이 연구실의 방식은 시편 전체를 지나는 열을 재므로 평균값이 나오고, 결함의 위치는 나오지 않습니다. 100~600 µm 결함을 실제로 검출한 실적도 공개 자료에서는 찾지 못했습니다.

10~20 nm 영역이 어려운 것은 신호가 너무 작기 때문입니다. 공개된 감도(약 0.25 pW/K [4])로 직접 계산하면, 100 nm 두께 리본 안의 15 nm void 하나는 측정 한계보다 **약 180~700배 작은 신호**입니다(구형 void, 리본 폭 6.28 µm, 길이 50~100 µm 기준). 같은 계산으로 구분 가능한 void는 짧은 리본에서도 약 85 nm부터이고, 긴 리본에서는 막 두께인 100 nm를 넘어 막 안의 void를 구분할 수 없습니다. 열로 10 nm 미만을 구분한 사례는 탐침을 대는 SThM으로 동작 중인 소자의 온도를 잰 것이며 [14], 이 연구실의 SThM 실적은 찾지 못했습니다.

## 4. 창업 기업 히트메트릭엑스(HeatMetricX)

NUS 연구실에서 나온 열측정 기술을 반도체 검사 장비로 만드는 회사입니다.

| 항목 | 내용 |
|---|---|
| 설립 | 2025년 9월, 대전 유성구 [27] |
| 사람 | 대표 신선미, 공동창업자 겸 CSO 윤용진(KAIST 기계공학과 교수) [28], 자문 Renkun Chen(신 교수의 박사 지도교수) [1, 26] |
| 하는 일 | ① 소재, 박막, 계면의 열전도도 측정 서비스 [27] ② 패키지 내부의 열과 결함을 깊이별로 읽는 장비 (개발 중) [28, 29] |
| 첫 목표 | HBM 등 적층 칩의 접합 결함을 빠르게 찾는 검사 장비, 이후 inline 장비로 확장 [29] |
| 단계 | 매출 없음, 시드 투자 유치 중 (2026년 9월 기준) [28] |
| 특허 | 싱가포르에 핵심 기술 1건 출원 [28]. 공개된 특허 문서는 찾지 못함 |
| 협력 기관 | NUS, KAIST, GIST [28, 29] |
| 외부 평가 | 과기정통부 등이 연 AI 스타트업 경진대회 대상(2025년 12월), KDB NextONE 12기 선정(2026년 2월), 벤처기업인증(2026년 11월) [27, 29] |

**측정 원리**: 칩에 세기가 주기적으로 변하는 열을 가하고, 마이크로 열센서로 돌아온 신호의 크기와 시간차(위상)를 읽습니다. 가열 주파수를 바꾸면 열이 들어가는 깊이가 달라져 층별 신호를 나눌 수 있습니다 [28].

![가열 주파수로 측정 깊이를 바꾸는 원리](figures/depth-principle.svg)

*그림 4. 주파수와 측정 깊이의 관계. 회사가 설명한 원리를 바탕으로 직접 계산하고 그린 개념도이며, 회사의 장비 사양이 아닙니다.*

**우리 관점의 해석**

- **대상**: 칩과 칩 사이의 접합 불량이며 회로 pattern의 결함이 아님
- **성능은 아직 확인 불가**: 최소 void 크기, 깊이 분해능, 측정 시간, HBM 시편의 실측 결과가 모두 미공개. 공개된 장비 그림에는 탐침 모양의 센서가 웨이퍼 위에 있으나 [29], 접촉식인지는 설명이 없음
- **물리적 한계**: 깊이 볼수록 열이 옆으로도 번져, 깊은 층의 작은 void는 구분하기 어려움 (5절에서 계산)
- **비교 대상이 있음**: 주파수를 바꿔 적층 칩의 결함 위치를 찾는 방식은 lock-in thermography로 이미 불량 분석에 쓰임 [30]. 마이크로 열센서를 쓰는 이점이 무엇인지 데이터로 확인 필요

회사에 관한 내용은 회사 홈페이지와 대표 인터뷰에서 나온 것이며, 제3자가 성능을 검증한 자료는 찾지 못했습니다.

## 5. 열 신호의 Inspection 활용 가능성

**찾을 수는 있지만, 전수 검사에는 맞지 않습니다.** 결함을 열로 찾는 방식은 세 가지이고 성숙도가 서로 다릅니다.

| 방식 | 대상 결함 | 현재 수준 |
|---|---|---|
| 결함이 스스로 열을 냄 | short, leak, 저항성 open | **불량 분석용 상용 장비**. 옆 방향 1 µm, 깊이 방향 20 µm까지 위치 파악(제조사 사양 [34]). 전기를 걸어야 함 |
| 결함이 열을 막음 | void, 박리, 약한 접합 | **연구 단계**. 100 µm 미만으로 얇게 만든 실리콘 아래의 접합 결함을 영상화 [22]. 열 신호를 초음파 신호와 함께 써서 1 µm void를 본 장비 회사 발표도 있음 [35] |
| 재료가 바뀌어 열 신호가 변함 | 이온 주입 손상, 막 품질 | **양산 inline 계측**. 열파(thermal wave) 방식이 20년 넘게 쓰임 [36]. 결함을 찾는 것이 아니라 표면 근처의 공정 변화를 모니터링 |

신 교수와 회사의 방식은 두 번째에 해당합니다. 이때 한계는 온도계가 아니라 **열의 번짐**에서 나옵니다.

![깊이에 따라 열로 구분할 수 있는 void 크기](figures/void-depth-limit.svg)

*그림 5. void 깊이와 구분 가능한 크기. 실리콘 안에 열이 통하지 않는 원판을 두고 직접 계산했으며, 센서 크기는 깊이와 비슷하다고 가정했습니다. 1%와 0.01%는 비교를 위해 정한 기준이며 회사의 사양이 아닙니다. 초음파 값은 300 mm 접합 웨이퍼용 inline 장비의 보고값입니다 [37].*

- **크기**: 결함 신호는 (void 지름 ÷ 깊이)의 세제곱에 가깝게 줄어듦. 지름이 깊이의 1/5이면 신호 변화는 0.01%, 깊이와 같으면 약 1%
- **온도 분해능의 의미**: 표면을 10 K 가열하면 0.01%는 1 mK. 0.1 mK급 온도계로 읽을 수 있는 크기지만, bump와 배선 때문에 생기는 자리별 차이가 이보다 크면 결함과 구분되지 않음
- **속도**: 50 µm 간격으로 한 점에 10 ms씩 재면 10×10 mm 칩 하나에 약 7분, 300 mm 웨이퍼 전체는 약 79시간 (센서 1개 가정). 초음파 검사는 웨이퍼 한 장에 10~40분 [39] (같은 자료의 본문은 10~20분, 그림은 20~40분). 신호를 평균해 잡음을 줄이는 방식이라 빨리 잴수록 온도 분해능은 나빠짐
- **유리한 조건**: 표면에서 수 µm 안의 얕은 계면, 넓게 퍼진 약한 접합, 열저항 자체가 관심인 경우

열만으로 웨이퍼 전체에서 모르는 결함을 찾는 상용 장비는 이번 조사에서 찾지 못했습니다.

분야별 판단은 맨 앞의 "MI 적용 분야별 가능성" 표에 모았습니다.

## 6. 대상 크기가 50~200 nm일 때의 활용 범위

**50~200 nm가 막 두께를 뜻하면 쓸 곳이 있고, 결함 크기나 선폭을 뜻하면 여전히 어렵습니다.** 시간 조건을 맞추려면 웨이퍼 전체가 아니라 정해 둔 몇 점만 재야 합니다.

| 목적 | 판단 | 근거 |
|---|---|---|
| 절연막의 열물성 (시험 시편) | **가능성 높음** | 3ω로 17~119 nm Al₂O₃ 막을 측정한 사례 [45]. 계면은 막과 나누어 재는 방법 확인 후 검토 |
| 정해 둔 자리의 부분 검사 | **우선순위 낮음** | 100 nm void의 신호 변화가 약 0.1%. 표본 검사라 무작위로 생기는 결함은 놓침 |
| 막 두께 측정 | **우선순위 낮음** | 측정은 가능하지만 간접 방식이고, 더 빠르고 정밀한 장비가 있음 |
| 선폭, pitch, trench 깊이 측정 | **맞지 않음** | 열로 직접 잰 사례를 찾지 못함 |

**막 두께의 하한**: 200 nm보다 얇아도 측정할 수 있습니다. 300 nm는 신 교수팀 논문이 시험한 Cu 시편 하나의 두께입니다 [5].

- **금속 막**: 다른 연구팀이 레이저 방식(열반사)으로 Cu 27 nm~5 µm [43], Mo, Co, Ir 25~100 nm [44]를 측정. 약 50 nm보다 얇으면 오차가 커짐 [44]
- **상용 장비의 기준**: 열저항은 1 nm 이상, 열전도도는 100 nm 이상 (제조사 사양 [47])
- **신 교수팀의 3ω**: 두께 하한이 논문 초록에 없어 직접 확인 필요. 막이 50 nm로 얇아지면 막을 따라 흐르는 열이 300 nm일 때의 1/6로 줄어 측정이 어려워짐
- **Cu보다 절연막이 유리**: Cu의 열전도도는 4점 저항 측정으로 대부분 추정 가능. Ru와 W는 전기저항만으로 추정하기 어려워 [52] 열 측정의 의미가 있음

**계면의 영향**: 막이 얇을수록 계면 열저항의 비중이 커집니다. 한 두께만 재서는 막이 달라진 것인지 계면이 달라진 것인지 알 수 없습니다. Al₂O₃ 막의 측정값(열전도도 1.73 W/mK, 전극과 기판 쪽 계면을 합친 열저항 0.021~0.037 mm²K/W [45])으로 직접 계산한 비중은 다음과 같습니다.

| 막 두께 | 막의 열저항 | 전체 열저항 중 계면의 비중 |
|---|---|---|
| 50 nm | 약 0.029 mm²K/W | 약 42~56% |
| 100 nm | 약 0.058 mm²K/W | 약 27~39% |
| 200 nm | 약 0.116 mm²K/W | 약 15~24% |

두께가 다른 시편을 3종 이상 재면, 두께에 따라 늘어나는 값은 막으로, 두께와 관계없이 남는 값은 계면으로 나눌 수 있습니다. 시편마다 막의 재질과 계면 상태가 같다고 가정한 방법입니다.

**상용 장비, 기존 방법과의 비교**

- **열전도도**: 상용 열반사 장비로 잴 수 있고 [47], 같은 회사가 시편을 받아 재 주는 위탁 측정도 제공 (표준 기간 2~3주 [69]). 100 nm보다 얇은 막은 두께가 다른 시편을 여러 장 재도록 안내 [47]
- **기공**: X선 반사율과 타원 기공 측정(ellipsometric porosimetry)이 low-k 막 분석에 쓰임 [68]
- **교수팀에 확인할 이점**: 100 nm보다 얇은 막의 오차, 시료 준비, 반복성이 상용 장비보다 나은지 (12절 질문)

**부분 검사**: 깊이 100 nm에 있는 void를 지름 1 µm 레이저로 볼 때 신호 변화는 void 지름 50 nm에서 약 0.02%, 100 nm에서 0.1%, 200 nm에서 1%입니다. 레이저 지름이 깊이의 10배라 그림 5보다 신호가 작습니다. void가 열을 완전히 막는다고 가정한 자체 계산이라 실제는 더 불리합니다. 탐침(SThM)으로 산화막 약 225 nm 아래의 void까지 본 사례가 있으나 [15], 탐침 방식은 영상 한 장에 6~22분이 걸립니다 [53].

**길이와 dimension 측정**

- **두께**: 레이저 방식으로 20~100 nm Au, Al 막의 두께와 열전도도를 함께 구해 AFM 값과 맞춘 사례가 있음 [46]. 유리처럼 열이 잘 퍼지지 않는 기판을 쓰고 막의 밀도를 안다고 가정한 결과
- **간접 측정의 한계**: 열로 얻는 값은 두께와 열전도도가 섞인 열저항. 열전도도를 5% 틀리면 100 nm 막에서 약 5 nm 오차 (자체 계산). 상용 열 측정 장비도 두께를 다른 장비로 먼저 재서 입력하도록 안내 [47]
- **기존 장비**: 투명 막은 타원계측이 두께 반복성 0.002 nm (제조사 사양 [50]), 금속 막은 피코초 초음파가 50 nm~3 µm 측정에 쓰임 [54]
- **선폭**: 레이저가 약 1 µm 영역을 평균하고 열도 옆으로 번져 선 하나를 구분하기 어려움. OCD 장비는 한 점을 2초 안에 측정 [49]

**측정 시간**

![측정 방식별 웨이퍼 한 장 측정 시간](figures/measure-time.svg)

*그림 6. 웨이퍼 한 장의 측정 시간. 점당 1~90초는 상용 열반사 장비의 사양 [47], 타원계측은 제조사 사양 [50], 초음파는 보고값입니다 [39]. 나머지는 직접 계산했습니다.*

- **몇 점만 재면 시간은 맞출 수 있음**: 9점 기준 9초~14분. 열파 방식 inline 장비도 점당 약 1초 [48]
- **시료 준비가 더 큰 걸림돌**: 열반사 장비는 보통 시료 위에 얇은 금속막을 입혀야 하고 [47], 3ω는 전극을 만들어야 함. 두 방식 모두 제품 웨이퍼가 아니라 monitor 웨이퍼나 시편에 맞음
- **웨이퍼 크기**: 위 상용 장비는 300 mm 웨이퍼에서 150×150 mm 영역만 측정 [47]
- **신 교수팀과의 거리**: 양산에 가까운 쪽은 비접촉 레이저 방식인데, 이 연구실이 레이저로 열물성을 잰 실적은 찾지 못함

**먼저 볼 만한 대상**

1. **low-k 절연막**: 기공이 30%가 되면 열전도도가 약 0.7에서 0.1 W/mK로 감소 [51]. 기공률 변화에 민감한 지표
2. **접합 절연막과 계면**: 두께가 같아도 접합이 약하면 열저항이 달라짐
3. **상변화 재료**: 신 교수팀이 Ge₂Sb₂Te₅를 다룬 경험이 있음 [6]
4. **Ru, W 배선 막**: 전기저항만으로 알 수 없는 열전도도 확인 [52]

## 7. HBM 후공정, 패키지에서의 활용

**HBM에서는 결함 찾기보다 접합층의 열저항 측정이 먼저입니다.** HBM의 bump, TSV, die는 µm 단위라 10~20 nm pattern보다 훨씬 유리합니다. 다만 열 신호는 결함의 크기가 아니라 **깊이에 견준 크기**로 정해지므로, 100 nm는 막 두께로는 다룰 수 있어도 묻혀 있는 결함의 크기로는 여전히 어렵습니다.

![HBM 구조의 크기와 열로 구분 가능한 void 크기](figures/hbm-scale.svg)

*그림 7. HBM 구조의 크기(로그 눈금)와 die 한 장 아래에서 구분 가능한 void. 출처: hybrid bonding 패드층(시험 시편) [20], TSV [58], bump와 적층 높이 [59], die 두께 [60], void 범위는 그림 5의 자체 계산. HBM4의 bump 크기는 전망치이고, 775 µm는 규격이 정한 전체 높이의 상한입니다.*

| HBM 구조, 공정 | 열로 얻는 정보 | 판단 |
|---|---|---|
| 접합층 (bump와 underfill, hybrid bonding 층) | 재료와 공정 조건별 열저항 비교. 초음파와 X선은 모양을 보는 방법이라 이 값을 주지 않음. 교수팀 실적은 미확인 | **사전 검토** |
| 접합 절연막 (두께 50~200 nm, 시험 시편) | 열전도도, 기공에 따른 변화 (6절). HBM 제품에 바로 쓸 수 있다는 뜻은 아님 | **가능성 높음** |
| 층간 박리, 넓은 void, 약한 접합 | die 한 장(50 µm) 아래에서 지름 약 10 µm(신호 변화 0.01%) 또는 50 µm(1%) 이상을 칩 단위로 선별 (자체 계산) | **사전 검토** |
| 발열 분포, 열전도 지도 | TSV와 접합층의 자리별 차이 [40] | **사전 검토** |
| 개별 microbump의 crack, void | 지름 10 µm void가 50 µm 아래에 있으면 신호 변화 약 0.01%. X선은 8단 HBM의 20 µm bump 안에서 void와 crack을 영상화 [62] | **우선순위 낮음** |
| 100 nm급 void (TSV 내부, hybrid bonding 계면) | 같은 깊이의 10 µm void보다 신호가 약 100만 배 작음 | **맞지 않음** |

**접합층을 먼저 보는 이유**

- **열저항이 큼**: hybrid bonding 패드층 두 장(450, 550 nm)의 열저항은 약 0.46~0.63 mm²K/W로, 두께 50 µm 실리콘(약 0.34 mm²K/W)보다 큼. 다른 연구팀의 열전도도 측정값 [20]으로 직접 환산했으며, 위쪽 층은 논문이 대표값으로 쓴 3 W/mK로 고정. 실리콘 웨이퍼끼리 붙인 산화막 접합층은 두께 200 nm에서 0.2, 470 nm에서 0.5 mm²K/W로 측정됨 [22]
- **공개된 수요가 있음**: HBM 제조사가 2026년 학회에서 열저항을 30% 넘게 줄이는 것을 목표로 발표 [61]
- **느려도 됨**: 재료와 공정 조건을 비교하는 개발 단계의 측정이라 웨이퍼 전수 검사의 시간 제약을 받지 않음
- **확인할 것**: 신 교수팀이 HBM 접합층을 측정한 실적은 찾지 못함. 위 측정값은 모두 다른 기관이 레이저 방식(열반사)으로 얻은 것

**접합 결함 선별의 조건**

- **측정 시점**: 한 장을 쌓은 직후에는 깊이가 die 한 장(30~50 µm)이지만, 적층을 마친 뒤 깊이를 700 µm로 가정하면 약 140~700 µm보다 큰 void만 구분 가능 (자체 계산). 공정 순서상 중간에 잴 수 있는지는 자사 담당팀 확인 필요
- **기존 장비와의 차이**: 초음파 검사의 한계는 약 10 µm로 알려져 있어 [59] 크기만으로는 열 측정이 앞서지 않음. 물에 담그지 않아도 되는지, 틈이 없는 약한 접합을 열저항 차이로 찾는지가 확인할 이점

HBM 전체의 열전도도를 잰 [2023년 논문](https://arxiv.org/abs/2303.06785)은 저자가 길이 눈금 오류로 철회해 근거로 쓰지 않았습니다.

## 8. HBM 외 활용 분야

**열 자체가 품질을 좌우하는 곳이라야 기존 장비보다 유리합니다.** 이 기준으로 고르면 교수팀의 기술과 가장 잘 맞는 추가 후보는 EUV pellicle입니다. 우선순위는 앞에서 다룬 MI 적용 분야가 먼저이고, 여기의 후보는 그다음입니다.

| 분야 | MI에서 잴 것 | 신 교수 기술과의 접점 | 판단 |
|---|---|---|---|
| EUV pellicle | 얇은 막의 방사율, 열처리나 사용에 따른 변화 | 100 nm 리본의 열복사를 직접 측정 [4, 6, 11] | **사전 검토** |
| 배선층, 후면 전력 배선(BSPDN) | 층별 열전도도 | 박막 열전도도 측정(3ω) [5]. 배선층 실적은 없음 | **사전 검토** |
| 웨이퍼 테스트의 온도 제어 | 고전력 테스트 중 칩 온도 | NUS와 TSMC의 열전 냉각 과제 참여 [3]. 이해 충돌 확인 필요 | **사전 검토** |
| 이종 기판 접합 (SiC 등) | 웨이퍼 위치별 계면 열저항 | 계면 열전달을 계산한 논문 [12]. 해당 제품이 있을 때만 의미 있음 | **우선순위 낮음** |
| 3D NAND 적층막 | 산화막과 질화막을 쌓은 층의 열전도도 | 박막 측정 기술은 맞으나 직접 측정한 사례를 찾지 못함 | **우선순위 낮음** |

**EUV pellicle이 맞는 이유**

- **열복사가 핵심**: pellicle은 진공 안에 떠 있는 얇은 막이라 열이 주로 복사로 빠져나감. 방사율이 낮으면 막이 더 뜨거워져 주름과 손상의 원인이 됨 [63]
- **공정에 따라 값이 바뀜**: 20 nm MoSi₂를 올린 막(10×10 mm)의 방사율은 열처리 조건에 따라 0.277~0.439. 같은 열(1.5 W/cm²)을 줬을 때 막 온도는 약 608~729 ℃로 달라짐 [63]. 열처리 조건의 차이는 방사율로 구분되지만, 사용에 따른 변화까지 모니터링할 수 있는지는 추가 검증이 필요
- **확인할 것**: 신 교수팀의 2023년 리본 측정은 100~400 K(최고 약 127 ℃) 범위 [6]. 600 ℃가 넘는 막을 잰 실적은 찾지 못함. 실제 막 온도에서 잴 수 있는지, 리본이 아닌 넓은 막도 되는지가 첫 질문

**나머지 후보의 근거**

- **BSPDN**: 80코어 서버 칩을 계산한 결과, 전력 배선을 뒷면으로 옮기면 hotspot 온도가 최대 14 ℃ 오를 수 있음(imec [64]). 배선층의 열전도도를 약 100 nm 깊이 단위로 잰 사례가 있으나 [65] 다른 연구팀의 레이저 방식
- **이종 기판 접합**: 4인치 Si/SiC 접합 웨이퍼에서 계면 열전달의 위치별 차이를 측정한 사례가 있음 [66]. 역시 다른 연구팀의 레이저 방식

pattern 결함, 선폭, overlay는 어느 분야든 기존 광학, E-beam 장비가 맞습니다.

## 9. 함께 해 볼 만한 주제

![열로 볼 수 있는 결함과 보기 어려운 결함](figures/thermal-principle.svg)

*그림 8. 열이 도움이 되는 문제와 아닌 문제 (직접 그린 개념도).*

**주제 A: 적층 칩 접합 결함 검사 (히트메트릭엑스)**. 관심사인 결함 검사에 가장 가깝지만 성능은 미검증. 웨이퍼 전수 검사가 아니라 칩 단위 선별로 범위를 한정

- **문제**: 접합 계면의 void와 박리는 겉에서 보이지 않음. 1 µm void를 inline으로 찾는다는 상용 장비도 있어(제조사 발표 [19]), 새 방식은 기존 장비가 못 하는 것을 보여야 함
- **제안**: void의 크기와 깊이를 알고 있는 비기밀 접합 시편을, 정답을 가린 채(blind) 측정하게 하고 초음파 검사 결과와 비교. 정답은 초음파가 아니라 시편을 만들 때 정하고 확인한 위치와 크기로 둠. void 지름은 깊이의 0.2배, 0.5배, 1배, 2배로 준비하면 그림 5의 한계를 바로 확인 가능
- **근거**: 접합 계면에 일부러 만든 결함을 열 신호(FDTR)로 영상화한 사례 [22], hybrid bonding 층의 열전도도를 깊이별로 잰 사례 [20], 접합 계면의 열 컨덕턴스를 잰 사례 [21]. 모두 다른 기관의 연구
- **성공 기준**: 검출한 최소 void 크기, 놓친 비율과 잘못 잡은 비율, 시편당 측정 시간. 필요 수준은 자사 담당팀 확인 필요

**주제 B: 박막과 HBM 접합층의 열물성 기준값 확보 (연구실 또는 회사의 측정 서비스)**. 박막 측정 실적이 있어 시작하기 쉬움

- **문제**: 막이 얇아질수록 열전도도가 bulk 값과 달라져, 발열 해석에 문헌값을 쓰면 오차 발생
- **제안**: 비기밀 test 시편(절연막, 상변화 재료, Ru와 W 배선 막)을 50, 100, 200 nm 두께로 준비해 측정하고 기존 분석값, 상용 열반사 장비의 값과 대조. 두께를 3종으로 두는 것은 막과 계면의 값을 나누기 위함 (6절). Cu는 전기저항 값과 맞는지 보는 기준 시편으로만 사용
- **HBM 확장**: 접합층(bump와 underfill, hybrid bonding 층)을 흉내 낸 비기밀 시편으로 재료와 공정 조건별 열저항을 비교 (7절)
- **성공 기준**: 같은 시편의 반복 측정 편차, 사내 또는 제3 기관 값과의 차이, 상용 장비보다 나은 점의 유무. 허용 오차는 자사 담당팀 확인 필요

## 10. 위험과 확인할 것

| 항목 | 내용 | 대응 |
|---|---|---|
| 경쟁사 과제 | 교수의 TSMC 후원 과제 참여 이력 | 진행 여부, 독점 조항, 결과물 소유권을 첫 미팅에서 확인 |
| 계약 상대 | 원천기술은 NUS에서 나왔고 [28] 교수가 회사 대표를 겸함 | 특허 권리자가 NUS인지 회사인지, 회사가 사용권을 가졌는지 확인 |
| 회사 규모 | 매출이 없는 초기 기업, 장비는 개발 중 | 장비 구매가 아니라 시편 검증부터 시작 |
| 정보 유출 | 방문 연구자가 많은 대학 연구실, 졸업생이 Applied Materials, Huawei 등 반도체 관련 기업으로 진출 [2] | NDA 전에는 공개 정보만 논의, 시편은 비기밀 test 구조로 한정 |
| 기술 범위 | 공개 논문에 웨이퍼 단위 측정, 결함 검출 실적 없음. 회사의 검출 성능도 미공개 | 정답을 아는 시편으로 성능을 확인한 뒤 과제 범위 결정 |
| 측정 품질 | 보유 장비와 정확도, 정밀도, 장비 간 일치가 공개되지 않음 | 12절의 질문지로 확인 |

## 11. 다음 단계

1. **사내 확인**: HBM 접합층의 열저항, 박막 열물성 값, 적층 칩의 접합 결함 검사, EUV pellicle의 방사율 값이 필요한 부서 확인 (자사 담당팀 확인 필요). 수요가 없으면 여기서 종료
2. **첫 연락**: 결함 검사는 회사(sales@heatmetric.com), 열물성 연구는 교수(mpeshin@nus.edu.sg). 공개 정보만으로 30분 온라인 미팅
3. **확인 요청**: 12절의 질문지를 교수와 회사에 보내 측정 품질과 기술 진척도를 확인. 특허 권리자와 TSMC 과제의 제약도 첫 미팅에서 함께 확인
4. **소규모 검증**: NDA 후 수요가 확인된 주제부터 비기밀 시편 3~5종을 blind로 측정, 기존 분석값이나 검사 결과와 대조. 접합 시편에는 결함이 없는 구역도 넣어 잘못 잡는 비율을 확인
5. **판단**: 시편 3~5종은 가능성 확인용이며, 양산 적용은 12절의 반복 재현성 평가 뒤에 판단. 박막은 반복 편차와 기준값과의 차이가 합의한 범위 안이고 상용 장비보다 나은 점이 있으면, 접합은 기존 장비가 못 찾는 결함을 찾거나 더 빠르면 공동 평가로 확대

**자사 담당팀이 정할 항목**

아래 값이 있어야 교수팀과 회사의 답을 받았을 때 합격 여부를 판단할 수 있습니다.

| 항목 | 정할 내용 | 쓰이는 곳 |
|---|---|---|
| 수요 부서와 일정 | 박막 열물성, 접합층 열저항, 접합 결함, pellicle 방사율 값이 필요한 부서와 단계별 시점 | 다음 단계 1 |
| 측정 품질 허용 기준 | 기준값과의 차이, 반복성 3σ, P/T, 장비 간 차이의 상한 | 9절 주제 B, 12절 |
| 구분할 공정 차이 | 기공, 두께, 접합 조건에서 꼭 구분해야 하는 최소 변화 | 12절 정밀도 질문 |
| 결함 검출 기준 | void의 최소 지름과 깊이, 미검출률과 오검출률의 상한 | 9절 주제 A, 12절 |
| 측정 시점 | HBM 적층 중간에 칩이나 웨이퍼를 잴 수 있는 공정 단계 | 7절 |
| 측정 시간 | 웨이퍼 한 장, 칩 하나에 쓸 수 있는 시간 | 5, 6절 |

## 12. 확인 요청 사항

반도체 계측에서는 정확도, 정밀도, 반복성, 장비 간 일치가 모두 맞아야 합니다. 특히 온도를 재는 방식은 주변 온도와 접촉 상태에 따라 값이 흔들리기 쉬워, **양산에 적용할 만한 반복 재현성이 있는지**가 첫 질문입니다. 공개 자료에는 이 값들이 없어 교수팀과 회사에 실측 자료를 요청합니다. 허용 기준(오차, 3σ, 장비 간 차이, 최소 검출 크기)은 자사 담당팀 확인이 필요하고, 미공개 자료는 NDA 후에 요청합니다.

**공통 질문: 측정 품질**

| 항목 | 뜻 | 질문 | 요청 자료 |
|---|---|---|---|
| **양산 반복 재현성** | 양산 조건에서도 같은 값이 나오는 정도 | 온도를 재는 방식이 주변 온도, 접촉 상태가 변해도 양산에 쓸 만큼 반복, 재현되는지 | 아래 조건의 평가 결과 또는 계획 |
| 정확도 | 기준값에 가까운 정도 | 기준 시편의 알려진 값과 평균 몇 % 차이인지, 교정 방법과 주기 | 기준 시편 측정값, 측정 불확도 |
| 정밀도 | 반복성과 재현성을 합친 측정값의 흔들림 | 흔들림이 허용 공차와 구분하려는 공정 차이보다 충분히 작은지 | GR&R 결과, 공차 대비 비율(P/T) |
| 반복성 | 같은 조건에서 연속 측정할 때의 흔들림 | 그대로 두고 10회, 시편을 다시 올리며 10회 측정한 값의 3σ | 회차별 원본 측정값 |
| 재현성 | 조건이 바뀔 때의 흔들림 | 날짜, 작업자가 바뀔 때의 3σ | 조건별 원본 측정값 |
| Tool to tool matching | 같은 시편이면 어느 장비로 재도 같은 값 | 장비(연구실은 소자) 2대 이상으로 같은 위치를 잰 값의 차이, 보정 전후 비교 | 보유 대수, 장비별 측정값 |

**교수팀: 기술적 가능성**

| 항목 | 질문 | 공개 자료로 확인한 내용 |
|---|---|---|
| 막 두께 하한 | 기판에 붙은 50, 100, 200 nm 절연막의 측정 가능 여부와 오차 | Cu 300 nm 실적 [5], 절연막 하한은 미확인 |
| 막과 계면 | 막의 열전도도와 계면 열저항을 나누어 측정하는 방법 | SiO₂ 막 실적 [4], 계면 측정 실적은 미확인 |
| 실제 시편 | 웨이퍼, 칩에 센서를 댄 상태의 온도 분해능 | 0.1 mK는 진공에서 띄운 시편 기준 [4] |
| 고온 측정 | 600 ℃ 이상에서 얇고 넓은 막의 방사율 측정 가능 여부 | 100~400 K 실적만 확인 [6] |
| 시료와 시간 | 필요한 전극, 시편 크기, 시편당 준비와 측정 시간 | 전극 제작 필요 [5], 시간은 미공개 |
| 상용 장비 대비 이점 | 상용 열반사 장비와 같은 시편을 쟀을 때 더 나은 점 (100 nm보다 얇은 막의 오차, 시료 준비, 반복성) | 비교 자료를 찾지 못함. 상용 장비의 열전도도 사양은 100 nm 이상 [47] |

**히트메트릭엑스: 기술 진척도**

| 항목 | 질문 | 공개 자료로 확인한 내용 |
|---|---|---|
| 개발 단계 | 원리 검증, 시제품, 고객 평가 중 현재 단계와 단계별 목표 시점 | 장비 개발 중 (2026-09 기준 [28]) |
| 검출 성능 | void 깊이와 크기별 검출확률, 정상 칩 오판율 | 미공개 |
| 실측 자료 | 단면 분석으로 확인한 정답 대비 검출, 누락, 오검출 건수 | 미공개, 제3자 검증 자료 미확인 |
| 측정 조건 | 칩 접촉 여부, 접촉 시 손상과 오염, 센서 수명 | 접촉 여부 설명 없음 [29] |
| 속도와 양산 | 정렬, 냉각을 포함한 칩당 시간, inline 전환 계획 | inline 확장 목표만 공개 [29] |
| 기존 기술 대비 이점 | lock-in thermography, 초음파 검사와 같은 시편을 쟀을 때 더 나은 점 | 비교 자료를 찾지 못함 |

**양산 반복 재현성 평가**

온도 분해능 0.1 mK는 띄운 소자 하나가 구분한 온도 차이이고, 반복 재현성이 아닙니다. 열전도도와 결함 판정이 매번 같게 나오는지는 공개 자료가 없습니다.

| 값이 흔들리는 요인 | 측정값에 주는 영향 | 요청 자료 |
|---|---|---|
| 주변, 웨이퍼 온도 | 기준 온도와 남은 열에 따라 온도 상승값이 달라짐 | 주변, chuck, 시편의 온도 기록과 안정화 조건 |
| 센서 접촉, 재장착 | 접촉 열저항과 위치 차이가 신호에 섞임 [14] | 접촉 압력, 재장착 전후 측정값 |
| 센서 drift, 교정 | 저항과 가열 전력이 변해 온도 환산값이 움직임 | 기준 시편 추이, 교정 주기, 센서 교체 이력 |
| 시편 표면, 금속막 | 거칠기, 오염, 금속막 두께에 따라 결과가 달라짐 | 표면 상태별 측정값, 금속막을 다시 입힌 결과 |
| 계산에 넣는 값 | 막 두께, 비열의 오차가 열전도도에 반영됨 | 입력값 목록과 결과에 주는 영향 |

| 평가 | 조건 (제안) | 확인할 지표 |
|---|---|---|
| 단기 반복 | 같은 시편, 같은 위치에서 고정 10회, 재장착 10회 | 반복성 3σ |
| 조건 간 재현 | 시편 10개 × 장비 2대 × 3일 × 작업자 2명 × 재장착 2회 (240회) | GR&R, P/T, 장비 간 차이 |
| 장기 안정성 | 4주 동안 교대마다 기준 시편 측정 | 장기 drift, 교정 전후 차이 |
| 결함 판정 | 정답을 가린 결함 칩과 정상 칩 | 검출확률, 정상 칩 오판율. 서로 다른 정상 칩 299개에서 오판이 0건이면 오판율 1% 미만으로 판단 가능 (95% 신뢰수준, 자체 계산) |

열을 쓰는 상용 장비의 공개 수치는 참고가 됩니다. 레이저 열반사 장비 FASTR은 동적 반복성 0.5% 미만(제조사 사양 [47]), 열파 방식 Therma-Probe는 이온 주입 후 열처리한 웨이퍼에서 장기 반복성 0.3% 미만(1σ)을 보고했습니다(제조사 발표 [67]). 대상과 통계 기준이 서로 달라 수치끼리 바로 비교할 수는 없습니다. 흔들리는 요인과 평가 조건은 직접 정리한 제안입니다.

## 별첨 A. 측정 용어 설명

**SiO₂ 리본**

SiO₂ 산화막을 얇고 긴 띠 모양으로 만들어 기판에서 띄운 시편입니다. 두께 100 nm, 폭 6~12 µm, 길이 50~600 µm입니다 [4]. 기판에 붙어 있으면 열이 대부분 기판으로 빠져나가므로 띄워서 잽니다. 진공에서 한쪽 끝을 가열하고 양 끝의 온도 상승을 비교하며, 짧은 리본에서는 열전도도를, 긴 리본에서는 열복사로 나가는 열을 확인합니다. 측정한 열전도도는 약 1.4 W/mK로 알려진 SiO₂ 값과 맞습니다.

이 값은 **막 자체의 값이고 계면 열저항은 들어 있지 않습니다**. 접촉 열저항의 영향을 없애려고 띠와 전극을 한 몸으로 만들었기 때문입니다. 제품 웨이퍼의 막이 아니라 따로 만든 시편이고, 논문의 원래 목적은 열복사 연구입니다.

**절연막과 계면**

| 구분 | 절연막 | 계면 |
|---|---|---|
| 뜻 | 전기를 막는 재료의 층 (SiO₂, low-k 등) | 두 층이 맞닿은 면 |
| 두께 | 있음 (관심 범위 50~200 nm) | 거의 없음 |
| 재는 값 | 열전도도 (W/mK) | 계면 열저항 (mm²K/W) |
| 확인 내용 | 기공, 조성, 공정 차이 | 접합 상태, 박리, 약한 접합 |
| 교수팀 실적 | SiO₂ 100 nm 측정 [4] | 측정 실적 미확인, 계산 논문 1편 [12] |

HBM 접합층은 접합막과 위아래 계면을 합친 층이라 열저항도 합쳐진 값으로 나옵니다.

**열전도와 열복사**

| 구분 | 열전도 (conduction) | 열복사 (radiation) |
|---|---|---|
| 열이 움직이는 방식 | 맞닿은 물질 안에서 원자의 진동과 전자가 전달 | 물체 표면이 내보내는 적외선 같은 빛(전자기파)이 전달 |
| 물질이 필요한지 | 필요 | 필요 없음. 진공에서도 전달 |
| 재료의 값 | 열전도도 (W/mK) | 방사율 (0~1) |
| 모양의 영향 | 굵고 짧을수록 많이 흐름 | 표면이 넓을수록 많이 나감 |
| 온도의 영향 | 온도 차이에 비례 | 절대온도의 네제곱 차이에 비례 |
| 생활 속 예 | 뜨거운 국에 담근 숟가락 손잡이가 뜨거워짐 | 떨어져 있어도 모닥불이 따뜻함 |
| MI에서의 쓰임 | 막과 계면의 열물성, void가 막은 열 확인 | 적외선 카메라로 닿지 않고 온도 측정 |

웨이퍼 위의 막은 열이 대부분 기판으로 전도되므로 **열전도가 중심**입니다. 반대로 기판에서 띄운 나노 시편은 길고 얇을수록 열복사 비중이 커집니다. 두께 100 nm, 폭 10 µm SiO₂ 리본으로 직접 계산하면 길이 100 µm에서는 전도 14, 복사 2.4 nW/K이고, 600 µm에서는 전도 2.3, 복사 14.7 nW/K로 뒤바뀝니다(실온, 방사율 0.2, 표면 전체가 같은 온도라고 가정, 두 경로에 1 K 차이를 따로 준 계산 예). 신 교수팀은 이 둘을 나누어 재는 연구를 해 왔습니다 [4, 6, 11].

**온도 분해능 (K, mK)**

- **단위**: 온도 차이로는 1 K = 1 ℃. 1 mK는 0.001 ℃
- **온도 분해능**: 구분할 수 있는 가장 작은 온도 차이. 실제 온도와 얼마나 맞는지를 뜻하는 **정확도**와 다른 지표

| 값 | ℃로 바꾼 값 | 해당 기술 | 0.1 ℃까지 표시하는 체온계 대비 |
|---|---|---|---|
| 0.1 mK | 0.0001 ℃ | 신 교수의 2019년 소자 | 1,000배 세밀 |
| 15 mK | 0.015 ℃ | 탐침형 SThM | 약 7배 세밀 |
| 200 mK | 0.2 ℃ | 공정용 센서 웨이퍼 (분해능이 아닌 정확도) | 직접 비교 불가 |

- **결함 신호와 비교**: 표면을 10 K 가열할 때 void가 만드는 온도 차이는 신호 변화 1%면 100 mK, 0.1%면 10 mK, 0.01%면 1 mK. 분해능 0.1 mK면 세 경우를 모두 읽을 수 있고, 15 mK면 신호 변화가 0.15%보다 커야 읽을 수 있음 (잡음과 배경 차이를 뺀 단순 비교)

**열 컨덕턴스 (W/K)**

양쪽 온도가 1 K 다를 때 1초에 흐르는 열의 양입니다. 작을수록 열이 잘 흐르지 않습니다. "작다"는 말은 두 가지로 나누어 봐야 합니다.

| 작은 값의 뜻 | 이점 | 적용 분야 |
|---|---|---|
| **측정 하한**이 작음 (0.25 pW/K, 장비 성능) | 열이 아주 조금 흐르는 시편도 측정 | 나노리본, 나노섬유, 원자층 재료를 하나씩 평가 |
| **소자나 재료의 값**이 작음 (단열) | 열이 갇혀 적은 전력으로 온도가 크게 오름. 1 nW를 흘리면 10 nW/K에서 0.1 K, 1 nW/K에서 1 K 차이 | 적외선 센서 [55], 상변화 메모리의 전환 에너지 절감 [56], 열전 소자 |

반대로 발열이 문제인 HBM과 logic 칩에서는 열이 빠져나가지 못해 불리합니다 [57]. 적외선 센서도 열 컨덕턴스가 작을수록 감도는 좋아지지만 응답은 느려집니다 [55].

## 별첨 B. 10~20 nm 결함을 자세히 볼 수 있는 싱가포르 기관

| 기관 | 할 수 있는 일 | 한계 |
|---|---|---|
| NTU FACTS [24] | SEM, TEM, X선 분석 공용 시설. 결함 단면 확인 | 위치를 아는 결함의 정밀 분석용 |
| A*STAR IMRE, Advanced Nanoanalysis [25] | 원자 분해능 TEM, 3차원 tomography, in-situ 가열 관찰 | 위와 같음 |

두 곳 모두 결함을 **찾는** 곳이 아니라 찾은 결함을 **자세히 보는** 곳입니다. 웨이퍼에서 10~20 nm 결함을 찾는 연구 그룹은 이번 조사에서 싱가포르 안에서 확인하지 못했습니다.

## 참고 자료

조사일은 2026년 12월 22일입니다. Codex와 Claude가 각각 조사해 대조했습니다. 더벨과 피렌체의식탁 기사는 대표 인터뷰이고, 피렌체의식탁 기사는 회사가 입주한 KTOA 벤처리움 쪽과 함께 제작한 기사입니다. 유료 논문은 초록까지만 확인했고, NUS 공식 사이트(cde.nus.edu.sg)는 자동 접속이 막혀 검색 색인의 내용으로 확인했습니다.

1. [HEAT Lab, PI 소개](https://sites.google.com/view/heatlabatnus/team/pi)
2. [HEAT Lab, Team](https://sites.google.com/view/heatlabatnus/team)
3. [SHINE and TSMC launch collaborative research initiative, NUS CDE (2024-05-30)](https://cde.nus.edu.sg/news/shine-and-tsmc-launch-collaborative-research-initiative/)
4. [Shin 외, Far-field coherent thermal emission from polaritonic resonance in individual anisotropic nanoribbons, Nat. Commun. (2019)](https://doi.org/10.1038/s41467-019-09378-5)
5. [Liu 외, A dual-domain 3ω method, Appl. Phys. Lett. (2023)](https://doi.org/10.1063/5.0154177)
6. [Li 외, Enhanced far-field coherent thermal emission using mid-infrared bilayer metasurfaces, Nanoscale (2023)](https://doi.org/10.1039/d3nr02079g)
7. [Zhang 외, Metal transducer-assisted acoustic deformation potential characterization, Photoacoustics (2023)](https://doi.org/10.1016/j.pacs.2023.100489)
8. [Li 외, Long Propagating Polaritonic Heat Transfer, ACS Nano (2024)](https://doi.org/10.1021/acsnano.4c04604)
9. [Li 외, Quasi-Ballistic Heat Conduction of Long-Range Surface Phonon Polaritons, ACS Nano (2025)](https://doi.org/10.1021/acsnano.5c04594)
10. [Wen 외, Thermal conductivity of individual single-crystalline F16CuPc nanoribbons, Nanoscale (2025)](https://doi.org/10.1039/d5nr02286j)
11. [Wen 외, Enhanced Far-Field Emission Via Dual Reststrahlen Bands in h-BN/SiO2 Bilayer, Nano Lett. (2026)](https://doi.org/10.1021/acs.nanolett.6c00126)
12. [Yu 외, Ultrahigh Interfacial Thermal Conductance across GaN/BAs Interfaces, Adv. Sci. (2026)](https://doi.org/10.1002/advs.77516)
13. [Bonam 외, E-beam inspection of EUV mask defects, IBM Research (2014, 10 nm 미만 결함 감도)](https://research.ibm.com/publications/e-beam-inspection-of-euv-mask-defects-to-etch-or-not-to-etch)
14. [Menges 외, Temperature mapping of operating nanoscale devices by scanning probe thermometry, Nat. Commun. (2016)](https://doi.org/10.1038/ncomms10874)
15. [Mills, Scanning thermal microscopy using nanofabricated probes, 학위논문 (1999, 40 nm 분해능, SiO2 아래 void)](https://theses.gla.ac.uk/3134/)
16. [Illienko 외, Characterization of Sub-Optical-Wavelength Structures through Optically Opaque Films Using Picosecond Ultrasonics, Nano Lett. (2025)](https://doi.org/10.1021/acs.nanolett.5c00800)
17. [Yang 외, Thermal Property Microscopy with Compressive Sensing Frequency-Domain Thermoreflectance, arXiv (2025)](https://arxiv.org/abs/2506.04728)
18. [Wang 외, High Thermal Conductive Liquid Crystal Elastomer Nanofibers, Nano Lett. (2024)](https://doi.org/10.1021/acs.nanolett.4c02752)
19. [Onto Innovation, 3D interconnect 공정 관리 제품 발표 (2025-01-14)](https://www.nasdaq.com/press-release/innovation-advances-process-control-suite-3d-interconnect-yields-2025-01-14)
20. [Chen 외, Thermal and Acoustic Measurements of Hybrid Bonding Stacks, arXiv (2026)](https://arxiv.org/abs/2611.22694)
21. [Zhang 외, Thermal conductance across bonded SiOx-SiOx interfaces in hybrid bonding process, arXiv (2026)](https://arxiv.org/abs/2601.03106)
22. [Zandavi 외, Assessing thermal resistance in fusion bond layers of 3D heterogeneous electronics packaging (2024)](https://doi.org/10.1063/5.0224398)
23. [Bahk 외, Ultra-fast Thermoreflectance Imaging 리뷰, NSF 공개 저장소 (2019, 표면 분해능 200~250 nm)](https://par.nsf.gov/servlets/purl/10180296)
24. [NTU FACTS, 전자현미경과 X선 분석 공용 시설](https://www.ntu.edu.sg/facts)
25. [A*STAR IMRE, Advanced Nanoanalysis](https://www.a-star.edu.sg/imre/research-departments/advanced-characterization-and-instrumentation/advanced-nanoanalysis)
26. [히트메트릭엑스, 회사소개](https://www.heatmetric.com/page/company.php)
27. [히트메트릭엑스, 홈페이지 (연혁과 측정 서비스)](https://heatmetric.com/)
28. [신선미 히트메트릭엑스 대표 "갇힌 열 읽어 불량 판정", 더벨 (2026-09-16)](https://www.thebell.co.kr/front/newsview.asp?key=202609161040301400101080)
29. [히트메트릭엑스, "열 데이터를 제조 품질의 새 지표로", 피렌체의식탁 (2026-12)](http://www.firenzedt.com/news/articleView.html?idxno=33365)
30. [Lin, Accurate Defect Localization of Stacked Die Devices by Lock-in Thermography, ISTFA (2018)](https://asm.confex.com/asm/istfa18/webprogram/Paper46354.html)
31. [Zheng 외, Sub-picowatt/kelvin resistive thermometry for probing nanoscale thermal transport, Rev. Sci. Instrum. (2013)](https://doi.org/10.1063/1.4826493)
32. [Kim 외, Ultra-High Vacuum Scanning Thermal Microscopy, ACS Nano (2012)](https://doi.org/10.1021/nn300774n)
33. [Sadat 외, Room temperature picowatt-resolution calorimetry, Appl. Phys. Lett. (2011)](https://doi.org/10.1063/1.3617473)
34. [Thermo Fisher, ELITE DX lock-in thermography 장비 사양](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/elite-dx-system-datasheet.pdf)
35. [Onto Innovation, Buried Void Inspection in High Bandwidth Memory with Picosecond Laser Acoustics, SPIE 발표 초록 (2026)](https://ontoinnovation.com/events/buried-void-inspection-in-high-bandwidth-memory-with-picosecond-laser-acoustics/)
36. [KLA-Tencor, Therma-Probe 이온 주입 계측 발표 자료 (2007)](https://nccavs-usergroups.avs.org/wp-content/uploads/JTG2007/JTG_2007_07_7Mitchell.pdf)
37. [Nagano 외, Origin of Voids at the SiO2/SiO2 and SiCN/SiCN Bonding Interface, ECS J. Solid State Sci. Technol. (2023)](https://doi.org/10.1149/2162-8777/acbe18)
38. [KLA-Tencor, 식각용 센서 웨이퍼 발표](https://ir.kla.com/news-events/press-releases/detail/348/kla-tencor-extends-metrology-portfolio-with-sensarray-etch)
39. [Nova, 3D NAND 계측의 과제 (초음파 검사 시간: 본문 10~20분, 그림 5는 20~40분)](https://www.novami.com/wp-content/uploads/2025/04/challenges-and-responses-of-metrology-technologies-for-the-new-wave-of-3d-nand-devices.pdf)
40. [Guo 외, Resolving the "Thermal Labyrinth" inside 3D-IC Stacks, arXiv (2026)](https://arxiv.org/abs/2610.26647)
41. [Bae 외, Lock-in thermography로 적층 실리콘 열원의 깊이를 추정한 연구 (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5677311/)
42. [Onto Innovation, 중적외선 CD 계측(IRCD) 소개, Semiconductor Engineering (2022)](https://semiengineering.com/critical-moves-advanced-logic-devices-and-cis-benefit-from-applications-using-ircd-metrology)
43. [Islam 외, Evaluating size effects on the thermal conductivity of copper thin films, Nat. Commun. (2024)](https://doi.org/10.1038/s41467-024-53441-9)
44. [Islam 외, A Transport Framework for Evaluating Nanoscale Interconnect Materials, arXiv (2026)](https://arxiv.org/abs/2609.06170)
45. [Paterson 외, Thermal conductivity and thermal boundary resistance of amorphous Al2O3 thin films, J. Appl. Phys. (2020)](https://doi.org/10.1063/5.0004576)
46. [Schmidt 외, Characterization of thin metal films via frequency-domain thermoreflectance, J. Appl. Phys. (2010)](https://doi.org/10.1063/1.3289907)
47. [Laser Thermal, FASTR 열반사 측정 장비 사양](https://laserthermal.com/products/fastr-thermal-metrology-instrument/)
48. [Petersen, Micro Four-Point Probe and Micro Hall Effect, DTU 학위논문 (2009, Therma-Probe 측정 시간 약 1초)](https://backend.orbit.dtu.dk/ws/portalfiles/portal/7831934/Dirch_Hjorth_Petersen_phdthesis_2009.pdf)
49. [KLA-Tencor, 2007 연차보고서 (SpectraCD-XT, 이동 포함 2초 미만, 시간당 100장 이상)](https://d1io3yog0oux5.cloudfront.net/_3695b1767b1d7e5550a3c21cb5c3e250/klatencor/db/1157/9971/annual_report/2007_AR.pdf)
50. [Film Sense, 자동 mapping 타원계측 장비 사양 (300 mm 웨이퍼 49점에 2.5분)](https://film-sense.com/film-sense-automated-mapping-systems/)
51. [Alam 외, Thermal Conductivity Measurement of Low-k Dielectric Films, J. Electron. Mater. (2014)](https://doi.org/10.1007/s11664-013-2949-5)
52. [Islam 외, Unveiling Phonon Contributions to Thermal Conductivity in Ruthenium and Tungsten Thin Films, Adv. Funct. Mater. (2025)](https://doi.org/10.1002/adfm.202511592)
53. [Vera-Londono 외, Nanoscale heat transport analysis by scanning thermal microscopy, Nanoscale Adv. (2022, 영상 한 장에 6~22분)](https://doi.org/10.1039/d2na00287f)
54. [Onto Innovation, 피코초 초음파로 뒷면 금속 막을 재는 방법, Semiconductor Engineering (2026)](https://semiengineering.com/advanced-metrology-for-backside-metallization-using-picosecond-laser-ultrasonics/)
55. [Yu 외, Low-Cost Microbolometer Type Infrared Detectors, Micromachines (2020)](https://doi.org/10.3390/mi11090800)
56. [Ning 외, Low Thermal Conductivity Phase Change Memory Superlattices, arXiv (2022, 열전도도를 낮춰 전환 에너지를 절반으로 줄임)](https://arxiv.org/abs/2209.15227)
57. [Lee 외, Thermal Issues Related to Hybrid Bonding of 3D-Stacked High Bandwidth Memory, Electronics (2025)](https://doi.org/10.3390/electronics14132682)
58. [TSV Complexity Leads To Manufacturing Bottleneck, Semiconductor Engineering (2026, HBM TSV 지름 2~5 µm, 깊이 30~60 µm)](https://semiengineering.com/tsv-complexity-leads-to-manufacturing-bottleneck/)
59. [HBM Leads The Way To Defect-Free Bumps, Semiconductor Engineering (2025, bump 크기, 초음파 한계 10 µm는 Onto Innovation 발언)](https://semiengineering.com/hbm-leads-the-way-to-defect-free-bumps/)
60. [HBM4 Sticks With Microbumps, Postponing Hybrid Bonding, Semiconductor Engineering (2026, die 두께 30~50 µm)](https://semiengineering.com/hbm4-sticks-with-microbumps-postponing-hybrid-bonding/)
61. [HBM packaging at Hot Chips 2026, ServeTheHome (2026)](https://www.servethehome.com/sk-hynix-hbm-packaging-at-hot-chips-2026/)
62. [Excillum, X선 nano-CT의 HBM microbump 관찰 사례 (2025)](https://www.excillum.com/metrology-for-hybrid-bonds-microbumps-and-tsvs-in-advanced-packaging-are-x-ray-methods-up-to-the-task/)
63. [Kim 외, Crystalline Phase-Dependent Emissivity of MoSi2 Nanomembranes for Extreme Ultraviolet Pellicle Applications, Nanomaterials (2025)](https://www.mdpi.com/2079-4991/15/19/1488)
64. [Future Chips Will Be Hotter Than Ever, IEEE Spectrum (2025, imec 기고)](https://spectrum.ieee.org/hot-chips)
65. [Huang 외, Predictive Structure to Thermal Conductivity Modeling Framework for BEOL Interconnect Stacks, arXiv (2026)](https://arxiv.org/abs/2609.20379)
66. [Guo 외, Enhancing and Mapping Thermal Boundary Conductance across Bonded Si/SiC Interface, arXiv (2024)](https://arxiv.org/abs/2406.17275)
67. [Bakshi 외, Non-destructive Therma-Probe Measurements on Annealed USJ Samples, ECS 학회 초록 (2002, 장기 반복성 0.3% 미만)](https://www.electrochem.org/dl/ma/201/pdfs/0738.pdf)
68. [Lin 외, Structure and Property Characterization of Porous Low-k Dielectric Constant Thin Films using X-ray Reflectivity and Small Angle Neutron Scattering, MRS Proc. 612 (2000, 타원 기공 측정도 함께 소개)](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=851750)
69. [Laser Thermal, 열물성 위탁 측정 서비스 (박막, 코팅, 계면)](https://laserthermal.com/contract-testing-laboratory-services/)
