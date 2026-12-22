---
tags: [nus, metrology, inspection, collaboration]
last_updated: 2026-12-22
note_kind: "조사 보고서"
---

# NUS Shin Sunmi 교수팀과의 MI 협력 가능성

> **결론**: 10~20 nm pattern 결함을 찾는 파트너로는 맞지 않습니다. 열로 깊은 층이나 층 사이의 결함을 보는 것은 가능하지만, **구분할 수 있는 결함 크기가 깊이에 비례해 커집니다**(자체 계산으로 깊이 50 µm면 약 10~50 µm). 따라서 웨이퍼 전체를 훑는 Inspection보다 **접합 품질 선별, 불량 분석, 박막 열물성 측정**에 맞습니다. 대상이 50~200 nm로 커져도 결함 크기나 선폭이라면 여전히 어렵고, **막 두께가 50~200 nm인 절연막과 계면의 열물성**이라면 쓸 수 있습니다. 신선미(Shin Sunmi) 교수가 2025년에 창업한 **히트메트릭엑스**가 적층 칩의 접합 결함 검사 장비를 개발하고 있으나 검출 성능을 공개하지 않아, 정답을 아는 시편으로 먼저 검증해야 합니다.

| 협력 주제 | 판단 | 근거 |
|---|---|---|
| 10~20 nm pattern 결함 검사 | **맞지 않음** | 관련 논문 0편, 열 신호로는 15 nm 결함 하나를 구분할 수 없음 (3절) |
| 깊은 층, 층간 결함의 웨이퍼 전수 검사 | **맞지 않음** | 깊을수록 작은 결함이 안 보이고, 센서 하나로는 웨이퍼 한 장에 약 79시간 (5절) |
| 절연막, 계면 열물성 계측 (offline) | **가능성 높음** | 100 nm SiO₂ 리본, 단일 나노리본을 직접 측정한 실적. 50~200 nm 두께도 측정 범위 안 (6절) |
| 막 두께, 선폭 등 dimension 계측 | **우선순위 낮음** | 두께는 간접 측정만 가능하고 기존 장비가 유리, 선폭은 사례를 찾지 못함 (6절) |
| 적층 칩의 접합 결함 선별 (칩 단위) | **사전 검토** | 히트메트릭엑스의 첫 제품 목표와 일치. 검출 크기와 속도는 미공개 (4, 5절) |
| 피코초 초음파로 매몰 구조 계측 | **우선순위 낮음** | 공동 저자로 참여한 분석 연구, 상용 장비가 이미 있음 |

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

핵심 기술은 **현수형 열측정 소자**(suspended device)입니다. 시편을 기판에서 띄운 뒤 한쪽을 가열하고 반대쪽 온도를 읽어, 나노 시편 하나를 지나는 열을 잽니다.

![현수형 열측정 소자의 구조와 SEM 사진](figures/shin-2019-suspended-device.png)

*그림 2. 현수형 열측정 소자의 구조(a)와 SEM 사진(b~f, 눈금 30 µm). 두께 100 nm SiO₂ 리본을 측정했고 온도 분해능은 약 0.1 mK입니다. 교수의 UC San Diego 시절 연구이며, 지금 연구실도 같은 계열의 소자를 씁니다. 출처: Shin 외, Nature Communications 10, 1377 (2019) [4], [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 원본 그대로 사용.*

**온도계의 분해능**

| 지표 | 값 | 비교 |
|---|---|---|
| 온도 | 약 0.1 mK (신 교수의 2019년 소자 [4]), 같은 계열의 방식으로 약 0.05 mK까지 (UC San Diego 지도교수 연구실, 2013년 [31]) | 탐침형 SThM 약 15 mK [32], 공정용 센서 웨이퍼의 정확도 약 200 mK [38]. 바이메탈 방식에는 약 0.004 mK 사례도 있음 [33] |
| 열 컨덕턴스 | 약 0.25 pW/K [4, 31] | NUS에서 2024년에 측정한 값 1.63 nW/K [8]보다 약 6,500배 작은 양 |
| 공간 | 센서와 시편 크기로 정해짐. 2019년 시편은 폭 6~12 µm, 길이 100~800 µm [4] | SThM 약 10 nm [32] |

온도는 매우 세밀하게 재지만 **위치를 세밀하게 나누는 기술은 아닙니다**. 위 값은 진공에서 기판과 떼어 놓은 소자로 얻은 것이므로, 센서를 웨이퍼에 대면 그대로 나오지 않습니다. NUS에서 만든 소자의 온도 분해능은 논문 초록에 없어 직접 확인해야 합니다.

MI와 닿는 최근 논문은 다음과 같습니다.

| 연도 | 논문 | 측정 내용 | MI 관점의 의미 |
|---|---|---|---|
| 2023 | Dual-domain 3ω, Appl. Phys. Lett. [5] | 300 nm Cu 박막의 면 방향 열전도도 346 W/mK | 금속 박막 측정 실적. Cu는 4점 저항 측정으로 대부분 추정할 수 있어 이점이 작음 (6절) |
| 2023 | Ge₂Sb₂Te₅/SiO₂ 나노리본, Nanoscale [6] | 열복사와 열전도를 분리, 열복사 3.5배 증가 | 상변화 메모리(PCM) 계열 재료를 다룬 경험 |
| 2023 | 음향 포논 분석, Photoacoustics [7] | 금속막을 올린 GaAs의 초고속 분광 | 피코초 초음파와 같은 계열의 신호 해석 |
| 2024 | 폴라리톤 열전달, ACS Nano [8] | 나노 구조의 열 컨덕턴스 1.63 nW/K | 매우 작은 열 신호의 분리 측정 |
| 2025 | 준탄도 열전도, ACS Nano [9] | grating을 넣은 열측정 소자, 1.5 W/mK | 미세 구조를 설계해 측정 감도를 높인 사례 |
| 2025 | F₁₆CuPc 나노리본, Nanoscale [10] | 나노리본 하나의 열전도도 약 0.3 W/mK | 나노 시편을 하나씩 옮겨 재는 기술 |
| 2026 | h-BN/SiO₂ 이중층, Nano Letters [11] | 단일층 h-BN 추가로 방사율 3.4배 증가 | 원자층 한 겹의 차이를 열로 구분 (평균값) |
| 2026 | GaN/BAs 계면, Advanced Science [12] | 계면 열전도 약 2,000 MW/m²K (**계산만**) | 접합 계면 해석 역량, 실측은 아님 |

## 3. 10~20 nm 결함 검사에 맞지 않는 이유

![우리 대상 크기와 각 기술이 다룬 크기 비교](figures/scale-map.svg)

*그림 3. 길이 비교(로그 눈금). 주황은 구분하거나 검출한 크기, 파랑은 측정한 시편의 크기라서 서로 다른 값입니다. 출처: E-beam [13], SThM [14, 15], 피코초 초음파 [16], 열반사 이미징 [17, 23], Shin 교수 연구 [4, 5, 18].*

1. **평균값을 재는 기술**: 시편 전체를 지나는 열 하나를 재므로 결함의 위치가 나오지 않음
2. **신호가 너무 작음**: 공개된 감도(약 0.25 pW/K [4])로 직접 계산하면, 100 nm 두께 리본 안의 15 nm void 하나는 측정 한계보다 **약 180~700배 작은 신호**. 구분 가능한 void는 약 85~135 nm부터 (자체 추정, 리본 폭 6.28 µm, 길이 50~100 µm 기준)
3. **검사 속도와 시편**: 전용 소자를 만들어 하나씩 재는 방식. 생산 웨이퍼를 그대로 훑는 inline 검사와 목적이 다름

열로 10 nm 미만을 구분한 사례는 있습니다. 탐침을 대는 SThM으로 동작 중인 소자의 온도를 잰 것이며 [14], 이 연구실의 SThM 실적은 찾지 못했습니다.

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

- **10~20 nm pattern 결함과는 다른 문제**: 회사가 겨냥하는 것은 칩과 칩 사이의 접합 불량. 앞의 판단은 그대로 유지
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
| 재료가 바뀌어 열 신호가 변함 | 이온 주입 손상, 막 품질 | **양산 inline 계측**. 열파(thermal wave) 방식이 20년 넘게 쓰임 [36]. 결함을 찾는 것이 아니라 표면 근처의 공정 변화를 감시 |

신 교수와 회사의 방식은 두 번째에 해당합니다. 이때 한계는 온도계가 아니라 **열의 번짐**에서 나옵니다.

![깊이에 따라 열로 구분할 수 있는 void 크기](figures/void-depth-limit.svg)

*그림 5. void 깊이와 구분 가능한 크기. 실리콘 안에 열이 통하지 않는 원판을 두고 직접 계산했습니다. 1%와 0.01%는 비교를 위해 정한 기준이며 회사의 사양이 아닙니다. 초음파 값은 300 mm 접합 웨이퍼용 inline 장비의 보고값입니다 [37].*

- **크기**: 결함 신호는 (void 지름 ÷ 깊이)의 세제곱에 가깝게 줄어듦. 지름이 깊이의 1/5이면 신호 변화는 0.01%, 깊이와 같으면 약 1%
- **온도 분해능의 의미**: 표면을 10 K 가열하면 0.01%는 1 mK. 0.1 mK급 온도계로 읽을 수 있는 크기지만, bump와 배선 때문에 생기는 자리별 차이가 이보다 크면 결함과 구분되지 않음
- **속도**: 50 µm 간격으로 한 점에 10 ms씩 재면 10×10 mm 칩 하나에 약 7분, 300 mm 웨이퍼 전체는 약 79시간 (센서 1개 가정). 초음파 검사는 웨이퍼 한 장에 10~20분 [39]. 신호를 평균해 잡음을 줄이는 방식이라 빨리 잴수록 온도 분해능은 나빠짐
- **유리한 조건**: 표면에서 수 µm 안의 얕은 계면, 넓게 퍼진 약한 접합, 열저항 자체가 관심인 경우

열만으로 웨이퍼 전체에서 모르는 결함을 찾는 상용 장비는 이번 조사에서 찾지 못했습니다.

**MI 적용 분야별 판단**

| 분야 | 열로 얻는 정보 | 신 교수 기술과의 접점 | 판단 |
|---|---|---|---|
| 절연막, 상변화 재료, 계면의 품질 감시 | 두께, 공정, 기공에 따른 열전도도 변화 | SiO₂ 리본 [4], Ge₂Sb₂Te₅ 나노리본 [6] 측정 | **가능성 높음** |
| 적층 칩의 열저항 지도 | TSV, 접합층의 자리별 열전도. 다른 기관이 0.2 µm 간격으로 측정한 사례 [40] | 마이크로 히터와 센서 제작, 3ω | **가능성 높음** |
| 접합 결함 선별 (칩 단위) | void, 박리, 약한 접합 | 히트메트릭엑스의 첫 제품 목표 [29] | **사전 검토** |
| 공정 중 웨이퍼, chuck 온도 | 식각, 접합 공정의 온도 분포. 센서 웨이퍼가 상용화되어 있음 [38] | MEMS 온도계 제작. 회사도 in-situ 온도 감시를 계획 [29] | **사전 검토** |
| short, leak 위치 찾기 | 발열 지점과 깊이. 시험 시편에서 깊이 오차 약 2 µm까지 보고 [41] | 신호 해석은 비슷하나 상용 장비가 있음 | **우선순위 낮음** |
| 이온 주입, anneal 감시 | 표면 근처의 손상과 활성화 | 실적 없음, 상용 장비가 있음 [36] | **우선순위 낮음** |
| 깊은 hole의 형상 계측 | 중적외선 흡수로 깊이별 CD 측정 [42] (열이 아닌 빛 계측) | 중적외선 재료 연구만 있고 계측 실적 없음 | **우선순위 낮음** |

## 6. 대상 크기가 50~200 nm일 때의 활용 범위

**50~200 nm가 막 두께를 뜻하면 쓸 곳이 있고, 결함 크기나 선폭을 뜻하면 여전히 어렵습니다.** 시간 조건을 맞추려면 웨이퍼 전체가 아니라 정해 둔 몇 점만 재야 합니다.

| 목적 | 판단 | 근거 |
|---|---|---|
| 절연막, 계면의 열물성 | **가능성 높음** | 3ω로 17~119 nm Al₂O₃ 막을 측정한 사례 [45] |
| 정해 둔 자리의 부분 검사 | **우선순위 낮음** | 100 nm void의 신호 변화가 약 0.1%. 표본 검사라 무작위로 생기는 결함은 놓침 |
| 막 두께 측정 | **우선순위 낮음** | 측정은 가능하지만 간접 방식이고, 더 빠르고 정밀한 장비가 있음 |
| 선폭, pitch, trench 깊이 측정 | **맞지 않음** | 열로 직접 잰 사례를 찾지 못함 |

**막 두께의 하한**: 200 nm보다 얇아도 측정할 수 있습니다. 300 nm는 신 교수팀 논문이 시험한 Cu 시편 하나의 두께입니다 [5].

- **금속 막**: 다른 연구팀이 레이저 방식(열반사)으로 Cu 27 nm~5 µm [43], Mo, Co, Ir 25~100 nm [44]를 측정. 약 50 nm보다 얇으면 오차가 커짐 [44]
- **상용 장비의 기준**: 열저항은 1 nm 이상, 열전도도는 100 nm 이상 (제조사 사양 [47])
- **신 교수팀의 3ω**: 두께 하한이 논문 초록에 없어 직접 확인 필요. 막이 50 nm로 얇아지면 막을 따라 흐르는 열이 300 nm일 때의 1/6로 줄어 측정이 어려워짐
- **Cu보다 절연막이 유리**: Cu의 열전도도는 4점 저항 측정으로 대부분 추정 가능. Ru와 W는 전기저항만으로 추정하기 어려워 [52] 열 측정의 의미가 있음

**부분 검사**: 깊이 100 nm에 있는 void를 지름 1 µm 레이저로 볼 때 신호 변화는 void 지름 50 nm에서 약 0.02%, 100 nm에서 0.1%, 200 nm에서 1%입니다. void가 열을 완전히 막는다고 가정한 자체 계산이라 실제는 더 불리합니다. 탐침(SThM)으로 산화막 약 225 nm 아래의 void까지 본 사례가 있으나 [15], 탐침 방식은 영상 한 장에 6~22분이 걸립니다 [53].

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

## 7. 함께 해 볼 만한 주제

![열로 볼 수 있는 결함과 보기 어려운 결함](figures/thermal-principle.svg)

*그림 7. 열이 도움이 되는 문제와 아닌 문제 (직접 그린 개념도).*

**주제 A: 적층 칩 접합 결함 검사 (히트메트릭엑스)**. 관심사인 결함 검사에 가장 가깝지만 성능은 미검증. 웨이퍼 전수 검사가 아니라 칩 단위 선별로 범위를 한정

- **문제**: 접합 계면의 void와 박리는 겉에서 보이지 않음. 1 µm void를 inline으로 찾는다는 상용 장비도 있어(제조사 발표 [19]), 새 방식은 기존 장비가 못 하는 것을 보여야 함
- **제안**: void의 크기와 깊이를 알고 있는 비기밀 접합 시편을, 정답을 가린 채(blind) 측정하게 하고 초음파 검사 결과와 대조. void 지름은 깊이의 0.2배, 0.5배, 1배, 2배로 준비하면 그림 5의 한계를 바로 확인 가능
- **근거**: 접합 계면에 일부러 만든 결함을 열 신호(FDTR)로 영상화한 사례 [22], hybrid bonding 층의 열전도도를 깊이별로 잰 사례 [20], 접합 계면의 열 컨덕턴스를 잰 사례 [21]. 모두 다른 기관의 연구
- **성공 기준**: 검출한 최소 void 크기, 놓친 비율과 잘못 잡은 비율, 시편당 측정 시간 ⟨확인: 필요 수준⟩

**주제 B: 박막과 적층 구조의 열물성 기준값 확보 (연구실 또는 회사의 측정 서비스)**. 실적이 있어 시작하기 쉬움

- **문제**: 막이 얇아질수록 열전도도가 bulk 값과 달라져, 발열 해석에 문헌값을 쓰면 오차 발생
- **제안**: 비기밀 test 시편(절연막, 상변화 재료, Ru와 W 배선 막)을 50, 100, 200 nm 두께로 준비해 측정하고 기존 분석값과 대조. Cu는 전기저항 값과 맞는지 보는 기준 시편으로만 사용
- **성공 기준**: 같은 시편의 반복 측정 편차, 사내 또는 제3 기관 값과의 차이 ⟨확인: 허용 오차⟩

## 8. 위험과 확인할 것

| 항목 | 내용 | 대응 |
|---|---|---|
| 경쟁사 과제 | 교수의 TSMC 후원 과제 참여 이력 | 진행 여부, 독점 조항, 결과물 소유권을 첫 미팅에서 확인 |
| 계약 상대 | 원천기술은 NUS에서 나왔고 [28] 교수가 회사 대표를 겸함 | 특허 권리자가 NUS인지 회사인지, 회사가 사용권을 가졌는지 확인 |
| 회사 규모 | 매출이 없는 초기 기업, 장비는 개발 중 | 장비 구매가 아니라 시편 검증부터 시작 |
| 정보 유출 | 방문 연구자가 많은 대학 연구실, 졸업생이 Applied Materials, Huawei 등 반도체 관련 기업으로 진출 [2] | NDA 전에는 공개 정보만 논의, 시편은 비기밀 test 구조로 한정 |
| 기술 범위 | 공개 논문에 웨이퍼 단위 측정, 결함 검출 실적 없음. 회사의 검출 성능도 미공개 | 정답을 아는 시편으로 성능을 확인한 뒤 과제 범위 결정 |
| 장비 | 보유 장비가 공개되지 않음 | 장비 목록과 측정 가능한 막 두께 범위 요청 |

## 9. 다음 단계

1. **사내 확인**: 적층 칩의 접합 결함 검사나 박막 열물성 값이 필요한 부서 확인 ⟨확인: 수요 부서⟩. 수요가 없으면 여기서 종료
2. **첫 연락**: 결함 검사는 회사(sales@heatmetric.com), 열물성 연구는 교수(mpeshin@nus.edu.sg). 공개 정보만으로 30분 온라인 미팅
3. **첫 미팅 질문**: 검출한 최소 void 크기와 깊이, 3ω로 잴 수 있는 막 두께의 하한과 시편당 측정 시간, 센서를 칩에 댄 상태의 온도 분해능과 측정 시간, 센서가 칩에 닿아야 하는지, 적층 시편의 실측 데이터, 특허 권리자와 TSMC 과제의 제약
4. **소규모 검증**: NDA 후 비기밀 시편 3~5종을 blind로 측정, 기존 검사 결과와 대조
5. **판단**: 기존 장비가 못 찾는 결함을 찾거나 더 빠르면 공동 평가로 확대

**10~20 nm 결함이 목적일 때의 대안 (싱가포르)**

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
13. [E-beam inspection of EUV mask defects, IBM Research (10 nm 미만 결함 감도)](https://research.ibm.com/publications/e-beam-inspection-of-euv-mask-defects-to-etch-or-not-to-etch)
14. [Menges 외, Temperature mapping of operating nanoscale devices by scanning probe thermometry, Nat. Commun. (2016)](https://doi.org/10.1038/ncomms10874)
15. [Mills, Scanning thermal microscopy using nanofabricated probes, 학위논문 (1999, 40 nm 분해능, SiO2 아래 void)](https://theses.gla.ac.uk/3134/)
16. [Characterization of Sub-Optical-Wavelength Structures through Optically Opaque Films Using Picosecond Ultrasonics, Nano Lett. (2025)](https://doi.org/10.1021/acs.nanolett.5c00800)
17. [Compressive Sensing Frequency-Domain Thermoreflectance, arXiv (2025)](https://arxiv.org/abs/2506.04728)
18. [Wang 외, High Thermal Conductive Liquid Crystal Elastomer Nanofibers, Nano Lett. (2024)](https://doi.org/10.1021/acs.nanolett.4c02752)
19. [Onto Innovation, 3D interconnect 공정 관리 제품 발표 (2025-01-14)](https://www.nasdaq.com/press-release/innovation-advances-process-control-suite-3d-interconnect-yields-2025-01-14)
20. [Thermal and Acoustic Measurements of Hybrid Bonding Stacks, arXiv (2026)](https://arxiv.org/abs/2611.22694)
21. [Thermal conductance across bonded SiOx-SiOx interfaces in hybrid bonding process, arXiv (2026)](https://arxiv.org/abs/2601.03106)
22. [Zandavi 외, Assessing thermal resistance in fusion bond layers of 3D heterogeneous electronics packaging (2024)](https://doi.org/10.1063/5.0224398)
23. [광학 열반사 이미징 리뷰, NSF 공개 저장소 (표면 분해능 200~250 nm)](https://par.nsf.gov/servlets/purl/10180296)
24. [NTU FACTS, 전자현미경과 X선 분석 공용 시설](https://www.ntu.edu.sg/facts)
25. [A*STAR IMRE, Advanced Nanoanalysis](https://www.a-star.edu.sg/imre/research-departments/advanced-characterization-and-instrumentation/advanced-nanoanalysis)
26. [히트메트릭엑스, 회사소개](https://www.heatmetric.com/page/company.php)
27. [히트메트릭엑스, 홈페이지 (연혁과 측정 서비스)](https://heatmetric.com/)
28. [신선미 히트메트릭엑스 대표 "갇힌 열 읽어 불량 판정", 더벨 (2026-09-16)](https://www.thebell.co.kr/front/newsview.asp?key=202609161040301400101080)
29. [히트메트릭엑스, "열 데이터를 제조 품질의 새 지표로", 피렌체의식탁 (2026-12)](http://www.firenzedt.com/news/articleView.html?idxno=33365)
30. [Accurate Defect Localization of Stacked Die Devices by Lock-in Thermography, ISTFA (2018)](https://asm.confex.com/asm/istfa18/webprogram/Paper46354.html)
31. [Zheng 외, Sub-picowatt/kelvin resistive thermometry for probing nanoscale thermal transport, Rev. Sci. Instrum. (2013)](https://doi.org/10.1063/1.4826493)
32. [Kim 외, Ultra-High Vacuum Scanning Thermal Microscopy, ACS Nano (2012)](https://doi.org/10.1021/nn300774n)
33. [Sadat 외, Room temperature picowatt-resolution calorimetry, Appl. Phys. Lett. (2011)](https://doi.org/10.1063/1.3617473)
34. [Thermo Fisher, ELITE DX lock-in thermography 장비 사양](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/elite-dx-system-datasheet.pdf)
35. [Onto Innovation, Buried Void Inspection in High Bandwidth Memory with Picosecond Laser Acoustics, SPIE 발표 초록 (2026)](https://ontoinnovation.com/events/buried-void-inspection-in-high-bandwidth-memory-with-picosecond-laser-acoustics/)
36. [KLA-Tencor, Therma-Probe 이온 주입 계측 발표 자료 (2007)](https://nccavs-usergroups.avs.org/wp-content/uploads/JTG2007/JTG_2007_07_7Mitchell.pdf)
37. [Nagano 외, Origin of Voids at the SiO2/SiO2 and SiCN/SiCN Bonding Interface, ECS J. Solid State Sci. Technol. (2023)](https://doi.org/10.1149/2162-8777/acbe18)
38. [KLA-Tencor, 식각용 센서 웨이퍼 발표](https://ir.kla.com/news-events/press-releases/detail/348/kla-tencor-extends-metrology-portfolio-with-sensarray-etch)
39. [Nova, 3D NAND 계측의 과제 (초음파 검사 시간 10~20분)](https://www.novami.com/wp-content/uploads/2025/04/challenges-and-responses-of-metrology-technologies-for-the-new-wave-of-3d-nand-devices.pdf)
40. [Guo 외, Resolving the "Thermal Labyrinth" inside 3D-IC Stacks, arXiv (2026)](https://arxiv.org/abs/2610.26647)
41. [Lock-in thermography로 적층 실리콘 열원의 깊이를 추정한 연구 (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5677311/)
42. [Onto Innovation, 중적외선 CD 계측(IRCD) 소개, Semiconductor Engineering (2022)](https://semiengineering.com/critical-moves-advanced-logic-devices-and-cis-benefit-from-applications-using-ircd-metrology)
43. [Islam 외, Evaluating size effects on the thermal conductivity of copper thin films, Nat. Commun. (2024)](https://doi.org/10.1038/s41467-024-53441-9)
44. [A Transport Framework for Evaluating Nanoscale Interconnect Materials, arXiv (2026)](https://arxiv.org/abs/2609.06170)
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
