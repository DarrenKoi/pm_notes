---
tags: [finetuning, dataset, evaluation, vlm, gui-grounding, embedding]
level: intermediate
last_updated: 2026-12-09
---

# 파인튜닝 데이터셋: 형태, 모으는 법, 필요한 양

> 한 건은 "입력, 기대 출력, 묶음 정보" 세 가지로 만든다. 양은 과제마다 다르며, 분류는 유형당 수십 장, 문체와 형식은 수백에서 천 건, 화면 요소 찾기는 수천에서 수만 건이 공개 근거가 있는 구간이다. 정확한 양은 학습 곡선을 그려 직접 정한다.

> [!info] 근거 수준 (2026-12-09)
> 건수는 논문, 공식 문서, 모델 카드에서 가져왔고 대부분 저자나 배포자가 스스로 보고한 값이다. 사내 데이터로 실험한 결과는 없다. 정렬 실패 이미지나 사내 장비 화면처럼 질문과 꼭 같은 조건의 공개 수치는 찾지 못했다. 가까운 분야의 결과를 옮긴 값은 "추정"으로 표시했다.

## Why: 데이터가 병목인 이유

- 학습 자체는 싸다. 32B 모델 LoRA가 GPU 한 장으로 1시간, 임베딩 모델은 몇 분이다 ([07 문서](./07-usecase-evaluation.md)의 연산량 표). 사람 시간이 드는 곳은 데이터와 평가셋이다
- 틀린 라벨이 섞이면 학습하지 않은 것보다 나빠진다. 학습 응답의 30%에 오류를 넣은 실험에서 파인튜닝한 모델이 원본 모델보다 8.9% 낮았다 (arXiv 2412.14922, 저자 보고)
- 공개 기반 모델은 몇 달마다 새로 나온다. 운영 모델을 바꾸면 어댑터는 다시 검증하거나 다시 만들어야 한다. 남는 자산은 데이터와 평가셋이다

## What: 공통 원칙과 과제별 요약

### 공통 원칙

1. 평가셋을 먼저 만들고 학습 데이터와 섞지 않는다. 학습, 검증, 최종 평가 셋으로 나눈다. 기준선 비교, 학습 곡선, 중단 판단은 검증셋으로 하고, 최종 평가셋은 모델과 수집량을 정한 뒤 한 번만 쓴다
2. 한 건에 묶음 정보(lot, wafer, 장비, 레시피, 날짜, 화면 버전)를 붙인다. 같은 묶음이 학습과 평가에 나뉘어 들어가면 점수가 부풀려진다
3. 양보다 일관성이다. 라벨 기준서를 먼저 쓰고, 두 사람이 같은 표본에 라벨을 붙여 일치율을 확인한 뒤 양을 늘린다
4. 원본(이미지, 문서, 화면)과 라벨을 따로 보관하고, 학습용 형식은 스크립트로 만든다. 모델이 바뀌면 형식만 다시 뽑는다
5. 사실(이번 주 수치, 공정 조건)은 학습 데이터의 정답으로 외우게 하지 않는다. 입력에 넣어 주고, 모델에는 읽고 쓰는 방식만 가르친다 ([01 문서](./01-finetuning-vs-rag.md))

### 과제별 요약

| 과제 | 한 건의 형태 | 시작할 수 있는 양 | 공개 결과에서 효과가 뚜렷한 양 | 근거 |
|---|---|---|---|---|
| 이미지 유형 분류 (고정 인코더 + 작은 분류기) | 이미지, 유형 라벨, 묶음 ID | 유형당 10장에서 16장 (다른 과제의 저표본 실험 지점을 빌린 설계안) | 유형당 50장과 100장 (검사 층 두 곳, 정확도 90% 초과), 인코더까지 학습하면 5장과 15장 | IBM SEM 결함 연구, SEM-CLIP, 연료전지 SEM 연구 |
| 이미지 유형 분류 (CNN, ViT 전체 학습) | 같음 | 유형당 수백 장 (추정) | 전체 수천 장 | 연료전지 SEM 연구 |
| 이미지 판독과 설명 (VLM 파인튜닝) | 대화 형식 + 이미지 | 분류와 같은 양으로 비교 (추정) | 800장 (웨이퍼 맵 결함 8종 분류), 16,000장 (결함 검출과 설명, 합성 6,000장 포함) | NVIDIA Cosmos 실험, OASIS |
| 보고서, 장표의 문체와 형식 | 대화 형식 (입력 자료, 승인된 결과물) | 50건에서 100건 | 과제마다 다름. 일반 지시 정렬 1,000건 (65B), 칩 설계 도메인 1,430건을 일반 지시 128,000건과 함께, 장표 코드 생성 약 7,000쌍 | OpenAI, Vertex, Unsloth 공식 문서, LIMA, ChipNeMo, AutoPresent |
| 용어 지식을 가중치에 넣기 (도메인 적응 사전학습) | 원문 텍스트 | 팀 단위로는 현실적이지 않음 | 231억 토큰 | ChipNeMo |
| 검색 모델 (임베딩, 리랭커) | 질의, 정답 문서, 헷갈리는 문서 | 1,000쌍에서 3,000쌍 (추정) | 3,000쌍에서 6,300쌍 | ChipNeMo, 공개 실습 글 |
| 화면 요소 찾기 | 화면 캡처, 지시문, 좌표 | 평가셋 200건에서 400건부터 (추정) | 20,000쌍 (공개 데이터로 미리 학습한 모델을 특정 앱에 맞춘 양), 약 80,000 단계 (Office 3종) | RePEEK, GUI-360 |
| 글 분류, 정형 추출, 도구 호출 | 대화 형식 또는 글과 라벨 | 200건 | 글 분류는 200건에서 500건 (그 뒤는 완만). 정형 추출과 도구 호출은 실험으로 정함 | 학습 크기 실험, NVIDIA Data Flywheel |
| 평가셋 | 학습과 묶음이 겹치지 않는 표본 | 139건 (정확도 90% 근처에서 ±5%p) | 385건 (±5%p), 1,068건 (±3%p) | 계산 |

## How: 과제별 형태와 모으는 법

### 1. 정렬 실패(align fail) 이미지 분류

분류만 할 때는 목록 파일 하나면 된다. 한 줄이 한 사건이다.

```json
{"image": "img/000123.png", "reference_image": "ref/recipe_a17.png", "label": "pattern_shift", "cause_status": "confirmed", "event_id": "E000123", "lot_id": "L01", "wafer_id": "W07", "tool_group": "T3", "recipe_group": "R12", "failure_code": "ADDR_ERR", "retry_result": "fail", "captured_at": "2026-11-03"}
```

VLM에 설명까지 시킬 때는 대화 형식으로 바꾼다. 이미지 입력 형식은 Qwen3-VL 모델 카드 기준이고, 답 쪽은 같은 꼴로 구성한 예시다.

```json
{"messages": [
  {"role": "user", "content": [
    {"type": "image", "image": "file:///data/img/000123.png"},
    {"type": "image", "image": "file:///data/ref/recipe_a17.png"},
    {"type": "text", "text": "첫 이미지는 실패 시점, 둘째는 기준 패턴이다. 유형을 하나 고르고 근거를 한 문장으로 써라. 유형: pattern_shift, low_contrast, defocus, wrong_site, unknown"}
  ]},
  {"role": "assistant", "content": [
    {"type": "text", "text": "{\"label\": \"pattern_shift\", \"evidence\": \"기준 패턴 대비 대상 패턴이 시야 오른쪽으로 밀려 일부가 잘림\"}"}
  ]}
]}
```

모으는 법:

- 새로 찍지 않는다. 장비가 이미 남기는 실패 코드, 매칭 점수, 재시도 결과와 그때의 이미지를 사건 ID로 묶는다. 장비사 선행 기술도 레시피와 장치 로그 특징으로 오류 원인을 추정하고, 오류 당시 영상을 함께 쓸 수 있다고 적는다 (Hitachi High-Tech 특허 US11899437B2). 로그만으로 갈리는 유형은 규칙으로 보내고, 이미지에서만 갈리는 유형을 학습 대상으로 삼는다
- 눈에 보이는 형태(label)와 확인된 원인(cause_status)을 따로 적는다. 같은 모양이 다른 원인에서 나오고, 원인은 나중에 뒤집히기도 한다
- 정상, 기타(unknown), 재촬영으로 해결된 사건을 반드시 넣는다. 유형이 정해진 사건만 모으면 새 유형을 기존 유형으로 밀어 넣는 모델이 된다
- 같은 사건에서 나온 여러 장은 한 건으로 센다. 표본 수는 독립 사건 수다
- 실패 예제가 모자라면 정상 예제에서 만든다. 한 장비사 특허는 정합이 맞은 영상 쌍과 일부러 어긋나게 만든 쌍으로 분류기를 학습한다 (Applied Materials Israel, US11022566B1). 다만 합성 예제는 학습에만 쓰고 평가는 실제 실패 사건으로 한다
- 유형 이름과 판정 기준을 한 쪽짜리 기준서로 먼저 쓰고, 엔지니어 두 명이 같은 100건에 라벨을 붙여 일치율을 본다. 일치율이 낮은 유형은 합치거나 기준을 고친다

얼마나:

| 근거 | 내용 |
|---|---|
| IBM, 실제 팹 SEM 결함 11종, 7,400장 이상 (arXiv 2506.03345) | 검사 층 두 곳에서 고정한 DINOv2 특징과 k-NN은 유형당 50장과 100장으로 정확도 90% 초과. 인코더까지 지도 미세조정하면 5장과 15장으로 같은 수준 |
| SEM-CLIP, 회색조 SEM 정상 226장과 결함 6종 1,106장 (arXiv 2502.14884) | 이상 여부 검출은 정상과 결함 유형마다 1장씩으로 iAUROC 98.0. 유형 분류는 유형당 10장으로 83.7%. CLIP에 변환층과 분류 헤드를 더해 학습한 구조 |
| 연료전지 SEM 조각 (MDPI Batteries 12권 450, 반도체 아님) | DINOv2 위 선형 분류기는 유형당 조각 16개로 Macro-F1 0.770, 128개로 전체 학습 ResNet-50의 95%에 도달. CLIP 위 선형 분류기는 512개가 필요. 단위는 원본 이미지가 아니라 잘라 낸 조각 |
| SK하이닉스와 POSTECH의 MT-former (Light: Advanced Manufacturing) | 실제 SEM 데이터의 정렬 오류 유형이 학습 178장, 시험 90장. 전용 모델의 판별 AUC 0.9534. 세부 유형 분류가 아니라 한 유형의 판별 |
| NVIDIA Cosmos Reason 7B, 웨이퍼 맵 8종 800장 | 정확도 14.37%에서 96.8%. 정상과 새 유형은 시험에 없었고 전용 분류기와 비교하지 않음 |
| OASIS (POSTECH과 삼성전자) | 실제 정상 1만 장과 합성 결함 6천 장. 합성은 실제를 대신하기보다 보탤 때 효과 |

읽을 점: 이상 여부를 가르는 데는 유형당 몇 장이면 되지만 유형까지 가르려면 유형당 수십 장이 든다. 권장은 유형당 독립 사건 5, 15, 50, 100건으로 학습 곡선을 그리는 것이다 (설계안). 곡선이 평평해지면 그 유형은 더 모으지 않는다. 드문 유형은 30건이 모여도 그 유형의 재현율을 ±11%p(재현율 90%일 때)에서 ±18%p(50%일 때)로밖에 말할 수 없다는 점을 감안한다.

### 2. 보고서와 장표: 문체, 형식

```json
{"messages": [
  {"role": "system", "content": "계측 조직 주간보고 양식으로 쓴다. 개조식, 문장 끝은 명사나 ~함. 입력에 없는 수치는 쓰지 않는다."},
  {"role": "user", "content": "용어집 v12 (발췌): ...\n이번 주 원자료:\n- 과제 A: ...\n- 측정 결과 표: ...\n양식: 제목 1줄, 진행 3줄, 이슈와 조치 2줄"},
  {"role": "assistant", "content": "□ 과제 A 진행 현황\n - ...\n - ..."}
]}
```

모으는 법:

- 정답은 승인된 최종본이다. 초안과 최종본이 둘 다 남아 있으면 수정 전후 쌍이 가장 좋은 재료다
- 입력에는 그 보고서를 쓸 때 실제로 보던 원자료(표, 메모, 지난주 보고)를 넣는다. 원자료 없이 최종본만 학습시키면 모델이 수치를 지어내는 버릇을 배운다
- 같은 보고서를 재사용한 판본은 한 묶음으로 보고 학습과 평가에 나누지 않는다. 평가는 기간과 조직을 달리한 묶음으로 한다
- 장표는 그림이 아니라 구조로 모은다. 슬라이드 제목, 요약문, 본문 항목, 표 값을 JSON으로 뽑고, 배치는 템플릿과 생성 코드(python-pptx 등)가 맡는다. 편집 가능한 슬라이드를 코드로 만들게 학습한 연구(AutoPresent)는 덱 300개에서 슬라이드별 지시와 코드 쌍을 만들어 썼다

얼마나:

| 근거 | 내용 |
|---|---|
| OpenAI 지도 파인튜닝 문서 | 최소 10건, 50건에서 100건에서 개선이 보이지만 과제에 따라 크게 다름. 이 서비스는 종료 절차 중이라 권장 건수의 참고로만 씀 |
| Google Vertex 문서 | 100건으로 시작해 필요하면 수천 건. 품질이 수량보다 훨씬 중요 |
| Unsloth 문서 | 최소 100행, 1,000행 초과 권장 |
| LIMA (arXiv 2305.11206) | 엄선한 1,000건으로 응답 형식 정렬. 기반 모델은 65B |
| ChipNeMo (arXiv 2311.00176 v5) | 전문가가 쓴 1,430건을 일반 대화 128,000건에 섞어 1 에폭. 도메인 지시만 여러 에폭 돌리면 과적합 |

읽을 점: 양식별 100건으로 시작하고 1,000건 근처까지 효과 곡선을 본다 (설계안). 한국어 주간보고에 필요한 최소량을 잰 공개 자료는 없다.

용어는 다르게 다룬다.

| 자산 | 형태 | 쓰는 곳 |
|---|---|---|
| 용어집 | 용어, 뜻, 풀어 쓴 이름, 틀리기 쉬운 쓰임, 예문, 개정 번호 | 프롬프트와 RAG. 바뀌면 그날 반영 |
| 용어 평가셋 | 약어 뜻 묻기, 문장 속 오용 찾기, 용어가 들어간 요약 200문항 안팎 | 모델을 바꿀 때마다 돌려 보는 기준 |
| 용어 학습 데이터 | 위 용어가 쓰인 승인 문서의 입력과 출력 쌍 | 문체 학습에 같이 섞음. 용어만 따로 외우게 하지 않음 |

용어 뜻을 가중치에 넣는 방식은 근거가 엇갈린다. 사내 말뭉치 231억 토큰으로 사전학습한 ChipNeMo는 효과를 보고했지만, 범용 모델이 도메인 파인튜닝 모델보다 전문 용어 과제에서 높았던 연구도 있다 (EMNLP 2026). 자세한 판정은 [07 문서](./07-usecase-evaluation.md).

기밀: 파인튜닝에 쓴 자료는 모델을 통해 새어 나갈 수 있다. 학습 데이터의 50% 이상을 뽑았다고 보고한 공격 논문(arXiv 2402.17012)이 있으나 실험 코드 오류로 저자가 철회해 수치는 근거로 쓰지 않는다. 접근 권한이 다른 문서를 한 어댑터에 섞지 않고, 어댑터 파일은 학습 데이터와 같은 등급으로 관리한다. DRM 문서는 학습용 캡처가 승인된 범위에서만 쓴다.

### 3. 검색 모델 (임베딩, 리랭커)

sentence-transformers 형식:

```json
{"anchor": "오버레이 잔차가 커지는 원인", "positive": "정답 문단 본문", "negative": "비슷해 보이지만 답이 아닌 문단"}
```

FlagEmbedding(BGE-M3) 형식:

```json
{"query": "오버레이 잔차가 커지는 원인", "pos": ["정답 문단 본문"], "neg": ["헷갈리는 문단 1", "헷갈리는 문단 2"]}
```

모으는 법: 문서 조각마다 사내 LLM으로 질문을 만들고, 현재 검색기가 상위로 올렸지만 답이 아닌 조각을 헷갈리는 문서로 쓴다 (FlagEmbedding의 hn_mine 스크립트). 실제 검색 로그와 자주 묻는 질문이 있으면 그것을 평가셋으로 따로 둔다. 합성 질문으로 평가하면 점수가 후하게 나온다.

얼마나: ChipNeMo는 자동 생성 3,000건으로 작은 임베딩 모델을 학습해 검색 적중률을 30% 올렸다. 공개 실습 글은 6,300쌍으로 NDCG@10 0.7684에서 0.8254 (GPU 한 장, 약 3분 30초). 두 라이브러리 모두 공식 최소 건수는 없다. 수천 쌍에서 시작해 사내 용어 질의 묶음의 점수를 본다.

### 4. 화면 요소 찾기 (GUI grounding)

```json
{"image": "shots/000045.png", "instruction": "Recipe 저장 버튼", "bbox_xyxy": [1412, 933, 1496, 961], "image_width": 1920, "image_height": 1080, "app_version": "5.2.1", "screen_state": "recipe_edit", "target_present": true, "element_enabled": true}
```

학습용으로 바꿀 때는 모델의 좌표 규칙에 맞춘다. 모델마다 다르므로 원본은 픽셀 좌표와 화면 크기로 보관한다.

| 모델 계열 | 좌표 규칙 |
|---|---|
| Qwen3-VL | 0에서 1000 사이 상대 좌표. 상자는 `bbox_2d`, 점은 `point_2d` (공식 cookbook) |
| Qwen2.5-VL | 크기를 바꾼 이미지의 절대 픽셀 |
| UI-TARS | `click(start_box='(x,y)')` 형식. 기반 모델에 따라 좌표 변환 필요 |

```json
{"messages": [
  {"role": "user", "content": [
    {"type": "image", "image": "file:///shots/000045.png"},
    {"type": "text", "text": "Recipe 저장 버튼의 위치를 point_2d로 답하라. 없으면 none."}
  ]},
  {"role": "assistant", "content": [{"type": "text", "text": "{\"point_2d\": [757, 877], \"label\": \"Recipe 저장\"}"}]}
]}
```

모으는 법:

- 사람이 평소 조작할 때 클릭 직전 화면과 클릭 좌표를 자동으로 남긴다. 좌표는 운영자가 화면과 대조해 검수한다
- 요소 정보가 노출되는 화면(Windows UI Automation)은 요소 이름과 상자를 자동으로 뽑는다. 다만 요소 정보가 다 나오는 화면이면 모델 없이 그 정보로 바로 누르는 편이 빠르고 정확하다. 학습 대상은 요소 정보가 안 나오는 화면이다
- 닮은 아이콘, 팝업이 가린 화면, 버튼이 없거나 꺼진 화면을 넣는다. 없는 버튼을 찍지 않는 것도 가르쳐야 한다
- 평가셋은 창 배치와 장비 소프트웨어 판이 학습과 겹치지 않게 둔다

얼마나:

| 근거 | 내용 |
|---|---|
| RePEEK (WeChat 앱 시험, ASE 2025) | 공개 데이터 약 32만 건으로 미리 학습한 모델을 과거 자동화 로그의 화면과 지시 20,000쌍으로 앱에 맞춤. WeChat 평가에서 기본 3B 79.9%, 좌표 파인튜닝 비교 모델 93.1%, RePEEK 94.2%. 비교 모델의 학습량은 따로 밝히지 않음 |
| GUI-360 (Word, Excel, PowerPoint, arXiv 2511.04307) | 요소 찾기 79,487 단계 학습. 7B가 35.78%에서 82.30% |
| ScreenHaystack (arXiv 2609.32036) | 8B LoRA, 약 101,000건. 전문 프로그램 화면(ScreenSpot-Pro) 50.28%에서 59.45% |
| UI-R1 (arXiv 2503.21620) | 모바일 화면 500건 지도 학습은 전문 데스크톱 평가에서 11.8%를 10.8%로 낮춤. 같은 연구의 강화학습 방식은 17.8%. 분야가 다른 소량 데이터의 지도 학습은 이 실험에서 도움이 되지 않음 |
| ScreenSpot-Pro | 평가 1,581건, 앱 23개. 대상이 화면 면적의 평균 0.07% |

읽을 점: 공개 근거가 있는 양은 수만 건이다. 수백 장의 사내 화면으로 전후를 비교한 연구는 찾지 못했다. 평가셋 200건에서 400건으로 기성 모델을 먼저 재고, 화면 종류가 적은 장비 한 종에서 수백 건, 수천 건으로 늘리며 판단한다 (설계안).

### 5. 글 분류, 정형 추출, 도구 호출

```json
{"messages": [
  {"role": "system", "content": "알람 문장을 읽고 JSON으로 답한다. 필드: category, component, action_needed"},
  {"role": "user", "content": "Stage vacuum error occurred during wafer load ..."},
  {"role": "assistant", "content": "{\"category\": \"vacuum\", \"component\": \"stage\", \"action_needed\": true}"}
]}
```

모으는 법: 운영 로그와 조치 이력에서 뽑는다. 큰 모델이 붙인 라벨을 사람이 표본 검수해 작은 모델의 학습 데이터로 쓰는 증류 방식이 잘 맞는다.

얼마나: 글 분류 네 사례의 학습 크기 실험에서 200건에서 500건을 지나며 개선 폭이 줄었다 (arXiv 2406.08660, 인코더 모델 기준). NVIDIA의 문의 라우팅 실험은 사용자 피드백으로 교정한 약 411건으로 8B가 70B와 같은 96%였다. 정형 추출과 실제 도구 호출에 필요한 양을 잰 근거는 따로 없으므로 과제별 실험으로 정한다. 유형이 한쪽으로 쏠린 데이터는 정확도가 높게 나와도 많은 쪽만 찍은 결과일 수 있으므로 유형별 평균(Macro-F1)으로 본다.

### 6. 평가셋 크기와 나누기

정확도의 95% 신뢰구간 폭으로 필요한 건수를 정한다 (정규 근사, n = 1.96² × p × (1 − p) ÷ 오차²).

| 예상 정확도 | ±5%p | ±3%p | ±2%p |
|---|---|---|---|
| 50% (가장 불리한 경우) | 385 | 1,068 | 2,401 |
| 80% | 246 | 683 | 1,537 |
| 90% | 139 | 385 | 865 |
| 95% | 73 | 203 | 457 |

- 100건 중 90건을 맞히면 실제 정확도는 82.6%에서 94.5% 사이다 (Wilson 구간). 200건 중 180건이면 85.1%에서 93.4%
- 이 계산은 유형마다 따로 적용된다. 드문 유형이 30건이면 그 유형의 재현율은 90%일 때 ±11%p, 50%일 때 ±18%p 수준으로밖에 말할 수 없다. 30건 중 27건을 맞힌 경우의 Wilson 구간은 74.4%에서 96.5%다
- 파인튜닝 전후처럼 같은 평가셋으로 두 모델을 비교할 때는 문항별 정오답을 짝지어 본다 (McNemar 검정). 두 모델의 답이 엇갈린 문항 수가 판정을 정한다. 100건에서 3%p 차이는 엇갈린 문항이 몇 건뿐이라 대개 구별되지 않는다. 보고 싶은 개선 폭에 맞춰 건수를 정한다
- 나눌 때는 묶음 단위로 나눈다. scikit-learn의 `GroupKFold`, 유형 비율까지 맞추려면 `StratifiedGroupKFold`. 17개 분야 329편의 논문에서 학습과 평가 사이의 정보 누출이 발견됐고, 서로 의존하는 표본을 무시한 분할이 그 유형에 포함된다 (Kapoor, Narayanan, arXiv 2207.07048)

### 7. 모으는 순서

```
1. 과제 하나를 고르고 판정 기준서를 한 쪽으로 쓴다
2. 이미 쌓인 로그와 이력에서 먼저 500건을 뽑아 기준서와 기준선을 점검한다 (새로 만들지 않는다)
3. 두 사람이 100건에 라벨을 붙여 일치율을 본다 → 낮으면 기준서를 고친다
4. 묶음 단위로 최종 평가셋(위 표의 건수)과 검증셋을 떼고 최종 평가셋은 잠근다.
   전체 수집량 = 최종 평가셋 + 검증셋 + 목표 학습량. 500건으로 모자라면 더 뽑는다
5. 학습 없이 기성 모델, 규칙, 전용 모델의 점수를 검증셋으로 잰다 (기준선)
6. 학습량을 5, 15, 50, 100... 으로 늘리며 곡선을 그린다
7. 곡선이 평평해지거나 기준선을 못 넘으면 멈춘다
8. 모델과 수집량을 정한 뒤 최종 평가셋으로 한 번 잰다
```

합성 데이터와 큰 모델 라벨은 양을 늘리는 수단이지 정답의 출처가 아니다. 판정 기준이 주관적일수록 LLM이 만든 합성 데이터의 효과가 떨어진다 (arXiv 2310.07849). 평가셋은 사람이 확인한 실제 사례로만 만든다.

## 한계

- 건수 근거의 대부분은 저자나 배포자 보고다. 제3자 근거는 연료전지 SEM 연구, 글 분류 학습 크기 실험 정도다
- 논문은 해당 구절을 열어 확인했고 전체를 통독하지는 않았다
- 정렬 실패 이미지, 사내 장비 화면, 한국어 주간보고에 필요한 최소량을 잰 공개 자료는 없다. 위의 "설계안"과 "추정"은 사내 학습 곡선으로 확인해야 한다
- JSON 예시의 필드 이름과 유형 이름은 설명용이다. 실제 장비 코드나 사내 분류 체계가 아니다

## References

- [Deep Learning for SEM defect classification with DINOv2 (IBM), arXiv 2506.03345](https://arxiv.org/abs/2506.03345)
- [SEM-CLIP, arXiv 2502.14884](https://arxiv.org/html/2502.14884v1)
- [연료전지 SEM few-shot 연구, MDPI Batteries 12(11) 450](https://www.mdpi.com/2313-0105/12/11/450)
- [MT-former, Light: Advanced Manufacturing](https://www.light-am.com/article/doi/10.37188/lam.2025.032)
- [NVIDIA Cosmos Reason 웨이퍼 맵 실험](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html)
- [OASIS, BMVC 2026](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01086.pdf)
- [Hitachi High-Tech 특허 US11899437B2](https://patents.google.com/patent/US11899437B2/en)
- [OpenAI 지도 파인튜닝 문서](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)
- [Google Vertex 튜닝 데이터 준비 문서](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare)
- [Unsloth 데이터셋 가이드](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide)
- [LIMA, arXiv 2305.11206](https://arxiv.org/abs/2305.11206)
- [ChipNeMo v5, arXiv 2311.00176](https://arxiv.org/html/2311.00176v5)
- [AutoPresent](https://nlp.cs.berkeley.edu/pubs/Ge-Wang-Zhou-Peng-Subramanian-Tan-Sap-Suhr-Fried-Neubig-Darrell_2025_AutoPresent_paper.pdf)
- [Domain-Specific Jargon in LLMs, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.833/)
- [학습 데이터 추출 공격, arXiv 2402.17012](https://arxiv.org/pdf/2402.17012)
- [sentence-transformers 데이터셋 형식](https://sbert.net/docs/sentence_transformer/dataset_overview.html)
- [FlagEmbedding 임베딩 파인튜닝 안내](https://github.com/FlagOpen/FlagEmbedding/blob/master/examples/finetune/embedder/README.md)
- [임베딩 파인튜닝 실습 (Philipp Schmid)](https://www.philschmid.de/fine-tune-embedding-model-for-rag)
- [Qwen3-VL 2D grounding cookbook](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb)
- [UI-TARS 저장소](https://github.com/bytedance/UI-TARS)
- [RePEEK, ASE 2025](https://tsingpig.github.io/files/ASE%202025%20papers/ASE%202025/pdfs/ASE2025-5DQL9ko9OwpjaORDC0qal7/573300d580/573300d580.pdf)
- [GUI-360, arXiv 2511.04307](https://arxiv.org/pdf/2511.04307)
- [ScreenHaystack, arXiv 2609.32036](https://arxiv.org/html/2609.32036v1)
- [UI-R1, arXiv 2503.21620](https://arxiv.org/html/2503.21620v5)
- [ScreenSpot-Pro, arXiv 2504.07981](https://arxiv.org/pdf/2504.07981)
- [글 분류 학습 크기 실험, arXiv 2406.08660](https://arxiv.org/pdf/2406.08660)
- [학습 응답 노이즈와 파인튜닝, arXiv 2412.14922](https://arxiv.org/pdf/2412.14922)
- [합성 데이터와 주관성, arXiv 2310.07849](https://arxiv.org/abs/2310.07849)
- [scikit-learn 교차 검증 문서](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Leakage and the Reproducibility Crisis, arXiv 2207.07048](https://arxiv.org/pdf/2207.07048)

## 관련 문서

- [07. 파인튜닝한 소형 모델의 효용: 세 가지 사용처 평가](./07-usecase-evaluation.md)
- [04. 업무에 도움이 되는 파인튜닝 영역](./04-high-value-areas.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [09. 읽다가 생긴 질문과 답](./09-reader-questions.md)
- [목차](./README.md)
