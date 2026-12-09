---
tags: [vlm, semiconductor, defect-inspection, gui-agent, automation, lora]
level: intermediate
last_updated: 2026-12-09
---

# 반도체 이미지 인식과 장비 자동화

> 작은 VLM 파인튜닝은 결함, 계측 이미지의 설명과 질의응답, 장비 화면 조작 보조에서 실효성이 있다. 단순 분류와 정밀 계측은 전용 비전 모델이 여전히 낫다.

## Why: 이 영역에서 파인튜닝이 맞는 이유

- 공개 VLM은 SEM 이미지, 웨이퍼 맵, 장비 제어 화면을 거의 본 적이 없다. 프롬프트나 RAG로는 "보는 능력"을 바꿀 수 없다
- 이미지는 사내 반출이 안 되므로 외부 API를 쓸 수 없다. 사내 GPU에서 도는 작은 모델이 유일한 선택지다
- 분류 결과와 조치 이력이 업무 시스템에 이미 쌓여 있어 학습 데이터를 만들기 쉽다

## What: 과제별 실효성

### 이미지 인식

| 과제 | VLM 파인튜닝 적합도 | 설명 |
|---|---|---|
| 결함 유형 분류만 | 낮음 | 전용 모델이 낫다. 웨이퍼 맵 분류는 작은 ViT로 F1 98.4% 보고 (arXiv 2504.02494). VLM은 느리고 비싸다 |
| 결함 분류 + 자연어 설명 + 원인 후보 | 높음 | VLM의 장점. WaferSAGE가 4B 모델로 상용 모델에 근접 |
| 소량 샘플로 새 결함 유형 대응 | 중간에서 높음 | SEM-CLIP 같은 few-shot 접근, SPIE 발표의 VLM 파인튜닝 |
| 결함 위치 표시 (bounding box) | 중간 | 리소 결함에서 Qwen3-VL LoRA 사례. 2단계 교정이 필요했다는 점이 한계를 보여 준다 |
| 이미지에 대한 질의응답 ("이 패턴에서 이상한 곳은") | 높음 | 엔지니어 보조. 정답이 하나가 아니라 평가 설계가 어렵다 |
| 계측값 산출 (CD 등 수치) | 낮음 | VLM은 정밀한 수치 측정에 약하다. 측정은 기존 알고리즘, VLM은 이상 여부 판단과 설명 |
| 계측 이미지 품질 판정, 측정 실패 원인 분류 | 중간에서 높음 | 분류 + 사유 설명 형태라 VLM에 맞는다. 공개 사례는 찾지 못함 |
| 장비 매뉴얼, 도면, 표 읽기 | 높음 (기성 모델) | OCR VLM을 그대로 쓰고 필요한 양식만 추가 학습 |

핵심 구분: 숫자와 클래스 하나를 내는 일은 전용 모델, 여러 과제를 말로 묶어 설명하는 일은 VLM.

실용적인 구성은 둘을 같이 쓰는 것이다.

```
이미지 → 전용 분류, 검출 모델 (빠름, 전수)
        └ 신뢰도 낮음, 새 유형, 설명 필요 → 파인튜닝한 VLM (느림, 일부)
                                           └ 분류 근거, 유사 사례, 조치 후보 (RAG 결합)
```

### 장비 자동화

장비 자동화에서 LLM, VLM이 들어갈 수 있는 자리는 세 가지다.

| 방식 | 내용 | 파인튜닝 필요성 | 위험 |
|---|---|---|---|
| 인터페이스 기반 | 장비 통신 인터페이스나 사내 시스템 API를 도구로 감싸 에이전트가 호출 | 도구 호출 정확도용 LoRA (선택) | 낮음. 호출 범위를 코드로 제한할 수 있다 |
| 화면 기반 (GUI 에이전트) | API가 없는 장비 SW 화면을 보고 클릭, 입력 | 높음. 사내 화면에 맞춘 요소 위치 찾기 학습 필요 | 높음. 잘못 누르면 실제 장비가 움직인다 |
| 판단 보조 | 로그, 알람, 이미지를 읽고 조치 후보를 사람에게 제시 | 정형 추출, 분류 파인튜닝 | 낮음. 사람이 결정 |

화면 기반 방식의 현재 수준:

- 공개 GUI 모델(UI-TARS-1.5-7B, GUI-Owl-7B)은 일반 데스크톱과 웹 화면으로 학습됐다. 산업 장비 화면 평가는 공개된 것이 없다
- 일반 화면 벤치마크에서도 요소 찾기 정확도가 60%에서 80%대다. 수십 단계 작업을 사람 없이 끝내기에는 부족하다
- 따라서 현실적인 순서는 다음과 같다

| 단계 | 범위 | 장비 영향 |
|---|---|---|
| 1 | 화면 읽기: 캡처에서 상태, 값, 알람을 정형으로 추출 | 없음 |
| 2 | 다음 조작 제안: 사람이 보고 직접 누름 | 없음 |
| 3 | 오프라인 환경(시뮬레이터, 레시피 편집기)에서 자동 조작 | 없음 |
| 4 | 실제 장비에서 사람 승인 후 한 단계씩 실행 | 있음. 승인, 기록, 중단 수단 필수 |

1단계와 2단계만으로도 레시피 설정 확인, 값 대조 같은 반복 업무에 도움이 된다. 이 단계는 화면 캡처와 정답 값 쌍만 있으면 학습 데이터가 된다.

### 업계 동향

- 2026년 8월 보도: SK hynix가 청주 후공정 라인에 AI 에이전트를 단계적으로 투입, 장비 qualification 담당자 KPI에 AI 소프트웨어 검증과 투입을 반영. Samsung은 SoC 검증에 AI를 써 기간 단축 (TrendForce, 2차 보도)
- 사내 전용 모델을 어떤 구조로 학습했는지 공개된 자료는 찾지 못했다

## How: 개념 검증 설계

### 이미지 VLM

| 항목 | 권장 |
|---|---|
| 모델 | Qwen 계열 VLM 4B에서 8B. 27B는 그다음 |
| 방식 | QLoRA, vision과 language layer 모두 학습 (WaferSAGE 설정: r=16, alpha=16) |
| 데이터 | 유형별 수십에서 수백 장으로 시작. 이미지, 질문, 답(유형, 근거, 위치 설명) 형식 |
| 답 작성 | 기존 분류 라벨 + 엔지니어가 쓴 판정 기준을 teacher 모델(27B)로 문장화, 표본을 사람이 검수 |
| 기준선 | (가) 파인튜닝 전 같은 VLM, (나) 기존 전용 분류 모델 |
| 평가 | 분류는 정확도와 유형별 재현율, 설명은 엔지니어 채점 표본. 학습에 쓴 lot, 제품과 다른 것으로 평가셋 분리 |
| 통과 기준 | 분류 정확도가 전용 모델에 근접하고, 설명이 엔지니어 판단과 일치하는 비율이 사전에 정한 값 이상 |

주의:

- 평가 누출. 같은 웨이퍼, 같은 lot의 이미지가 학습과 평가에 나뉘어 들어가면 점수가 부풀려진다
- 유형 불균형. 드문 결함이 가장 중요한데 데이터가 가장 적다. 유형별 재현율을 따로 본다
- 설명 환각. VLM은 이미지에 없는 특징을 그럴듯하게 쓴다. 설명에 쓸 수 있는 특징 어휘를 제한하고 근거 영역을 같이 내게 한다
- 장비, 조건 변화. 배율, 장비 기종이 바뀌면 성능이 떨어진다. 조건별 평가를 둔다

### 화면 읽기

| 항목 | 권장 |
|---|---|
| 모델 | GUI 전용 VLM 7B 또는 Qwen 계열 VLM 4B에서 8B |
| 데이터 | 화면 캡처와 그 화면의 실제 값(로그, DB에서 가져옴) 쌍. 라벨을 사람이 붙이지 않아도 된다 |
| 평가 | 필드별 정확 일치율 |
| 범위 | 읽기 전용. 조작은 평가가 끝난 뒤 별도 승인 |

## References

- [WaferSAGE](https://arxiv.org/pdf/2604.27629)
- [Failure-Aware Refinement of VLM for Lithography Defect Detection](https://arxiv.org/abs/2606.08908)
- [SEM-CLIP](https://arxiv.org/html/2502.14884)
- [Semiconductor Wafer Map Defect Classification with Tiny Vision Transformers](https://arxiv.org/pdf/2504.02494)
- [GenAI applications of VLMs for semiconductor defect classification (SPIE)](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13426/3064772/GenAI-applications-of-vision-language-models-for-semiconductor-defect-classification/10.1117/12.3064772.short)
- [LNG 탱크 결함 검사 VLM](https://link.springer.com/article/10.1007/s00170-026-17818-y)
- [UI-TARS Desktop 정리](https://themenonlab.blog/blog/ui-tars-desktop-open-source-gui-agent)
- [Mobile-Agent-v3 (GUI-Owl)](https://arxiv.org/pdf/2508.15144)
- [AI Agents Enter Chipmaking (TrendForce)](https://www.trendforce.com/news/2026/08/13/news-ai-agents-enter-chipmaking-sk-hynix-tests-back-end-deployment-samsung-cuts-soc-verification-to-2-days/)

## 관련 문서

- [03. Hugging Face와 논문 공개 사례](./03-public-cases.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [목차](./README.md)
