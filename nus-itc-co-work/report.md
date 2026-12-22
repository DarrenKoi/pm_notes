---
tags: [nus, metrology, inspection, collaboration]
last_updated: 2026-12-22
note_kind: "조사 보고서"
---

# NUS Shin Sunmi 교수팀과의 MI 협력 가능성

> **결론**: 10~20 nm pattern 결함을 찾는 파트너로는 맞지 않습니다. 박막과 접합 계면의 **열물성을 재는 계측 파트너**로는 검토할 만합니다. 이 연구실은 TSMC 후원 과제에 참여한 이력이 있어, 기술 논의 전에 IP와 비밀유지 범위를 먼저 확인해야 합니다.

| 협력 주제 | 판단 | 근거 |
|---|---|---|
| 10~20 nm pattern 결함 검사 | **맞지 않음** | 관련 논문 0편, 열 신호로는 15 nm 결함 하나를 구분할 수 없음 (3절) |
| 박막, 계면 열물성 계측 (offline) | **가능성 높음** | 300 nm Cu 박막, 단일 나노리본을 직접 측정한 실적 |
| 접합 계면 void, 박리의 열 영향 평가 | **사전 검토** | 다른 기관이 원리를 입증, 이 연구실의 실적은 없음 |
| 피코초 초음파로 매몰 구조 계측 | **우선순위 낮음** | 공동 저자로 참여한 분석 연구, 상용 장비가 이미 있음 |

## 1. 교수와 연구실

- **소속**: 싱가포르국립대(NUS) 기계공학과 조교수, HEAT Lab 운영 [1]
- **경력**: UC San Diego 재료공학 박사(2019, 지도교수 Renkun Chen), 한양대 화학공학 학사와 석사 [1]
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

MI와 닿는 최근 논문은 다음과 같습니다.

| 연도 | 논문 | 측정 내용 | MI 관점의 의미 |
|---|---|---|---|
| 2023 | Dual-domain 3ω, Appl. Phys. Lett. [5] | 300 nm Cu 박막의 면 방향 열전도도 346 W/mK | **가장 직접적인 접점**. 금속 박막에 바로 적용 가능한 방법 |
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

## 4. 함께 해 볼 만한 주제

![열로 볼 수 있는 결함과 보기 어려운 결함](figures/thermal-principle.svg)

*그림 4. 열이 도움이 되는 문제와 아닌 문제 (직접 그린 개념도).*

**1순위: 박막과 계면의 열물성 기준값 확보**

- **문제**: 막이 얇아질수록 열전도도가 bulk 값과 달라져, 발열 해석에 문헌값을 쓰면 오차 발생
- **제안**: 비기밀 test 시편(금속, 절연막, 상변화 재료)을 3ω와 현수형 소자로 측정. 시편 정보를 가린 채(blind) 재고 기존 분석값과 대조
- **성공 기준**: 같은 시편의 반복 측정 편차, 사내 또는 제3 기관 값과의 차이 ⟨확인: 허용 오차⟩

**2순위: 접합 계면 void의 열 영향 평가**

- **문제**: void를 찾는 장비는 이미 있음. 1 µm void를 inline으로 찾는다는 상용 장비도 나옴(제조사 발표 [19]). 찾은 void가 열저항을 얼마나 키우는지는 별도 측정이 필요
- **제안**: void 크기를 일부러 다르게 만든 접합 시편으로 "void 크기와 열저항"의 관계 확인
- **근거**: 접합 계면에 일부러 만든 결함을 FDTR로 영상화한 사례 [22], hybrid bonding 층의 열전도도를 깊이별로 잰 사례 [20], 접합 계면의 열 컨덕턴스를 잰 사례 [21]. 모두 다른 기관의 연구
- **먼저 확인할 것**: 이 연구실이 열반사 측정 장비(TDTR, FDTR)를 쓸 수 있는지. 연구실 홈페이지에는 장비 목록이 없음

## 5. 위험과 확인할 것

| 항목 | 내용 | 대응 |
|---|---|---|
| 경쟁사 과제 | TSMC 후원 과제 참여 이력 | 진행 여부, 독점 조항, 결과물 소유권을 첫 미팅에서 확인 |
| 정보 유출 | 방문 연구자가 많은 대학 연구실, 졸업생이 Applied Materials, Huawei 등 반도체 관련 기업으로 진출 [2] | NDA 전에는 공개 정보만 논의, 시편은 비기밀 test 구조로 한정 |
| 기술 범위 | 공개 논문에 웨이퍼 단위 측정, 결함 검출 실적 없음 | 결함 검사 과제로 시작하지 않음 |
| 장비 | 보유 장비가 공개되지 않음 | 장비 목록과 측정 가능한 막 두께 범위 요청 |

## 6. 다음 단계

1. **사내 확인**: 열물성 값이 실제로 필요한 공정과 막 종류 정리 ⟨확인: 수요 부서⟩. 수요가 없으면 여기서 종료
2. **첫 연락** (mpeshin@nus.edu.sg): 공개 정보만으로 30분 온라인 미팅. 질문은 보유 장비, 최소 막 두께, 측정 오차, TSMC 과제의 제약 네 가지
3. **소규모 검증**: NDA 후 비기밀 시편 3~5종 측정, 기존 분석값과 대조
4. **판단**: 오차가 기준 안에 들면 접합 계면 과제로 확대

**10~20 nm 결함이 목적일 때의 대안 (싱가포르)**

| 기관 | 할 수 있는 일 | 한계 |
|---|---|---|
| NTU FACTS [24] | SEM, TEM, X선 분석 공용 시설. 결함 단면 확인 | 위치를 아는 결함의 정밀 분석용 |
| A*STAR IMRE, Advanced Nanoanalysis [25] | 원자 분해능 TEM, 3차원 tomography, in-situ 가열 관찰 | 위와 같음 |

두 곳 모두 결함을 **찾는** 곳이 아니라 찾은 결함을 **자세히 보는** 곳입니다. 웨이퍼에서 10~20 nm 결함을 찾는 연구 그룹은 이번 조사에서 싱가포르 안에서 확인하지 못했습니다.

## 참고 자료

조사일은 2026년 12월 22일입니다. Codex와 Claude가 각각 조사해 대조했습니다. 유료 논문은 초록까지만 확인했고, NUS 공식 사이트(cde.nus.edu.sg)는 자동 접속이 막혀 검색 색인의 내용으로 확인했습니다.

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
15. [Scanning thermal microscopy using nanofabricated probes, 학위논문 (40 nm 분해능, SiO2 아래 void)](https://www.osti.gov/etdeweb/biblio/20051058)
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
