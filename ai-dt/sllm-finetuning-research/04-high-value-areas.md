---
tags: [finetuning, sllm, vlm, embedding, use-case]
level: intermediate
last_updated: 2026-12-13
---

# 업무에 도움이 되는 파인튜닝 영역

> 파인튜닝 효과가 확실한 순서는 검색 모델, 도메인 이미지, 정형 출력과 분류, 도구 호출, 문서 읽기 행동이다. 순서는 공개 근거의 강도 순이다. 여섯 영역 모두 학습 없는 수단을 먼저 써 보고 남는 오류에만 쓰는 조건부다 ([09 문서](./09-reader-questions.md)의 질문 16, 17). 사내 지식 암기는 목록에 없다.

## Why: 영역을 가르는 이유

파인튜닝은 데이터 준비, 학습, 평가, 재학습까지 사람 시간이 든다. 같은 노력으로 효과가 큰 곳을 먼저 골라야 한다. 기준은 세 가지다.

1. 공개 모델이 그 입력을 본 적이 없는가 (사내 이미지, 사내 화면, 사내 양식)
2. 정답이 분명해서 평가할 수 있는가
3. 같은 유형의 작업이 반복되는가

## What: 영역별 평가

| 순위 | 영역 | 효과 | 데이터 | 권장 모델 | 근거 수준 |
|---|---|---|---|---|---|
| 1 | 검색 모델 (임베딩, 리랭커) (조건부) | 사내 용어 질의의 검색 적중률 향상. 환각 감소에 직접 연결 | 문서에서 만든 합성 질문과 문서 쌍 수천 건 | 임베딩, 리랭커 | 높음. ChipNeMo, Databricks, Cisco IT, Dell, 한국어 법률 사례. 향상 폭은 Recall@10 기준 2점에서 26점까지 데이터에 따라 크게 다름. 같은 평가에서 기성 리랭커가 학습을 앞선 경우(DocsQA 0.892 대 0.884)와 합성 질의만으로 학습해 실제 질의에서 떨어진 경우(0.604에서 0.578)가 있어 조건부 |
| 2 | 도메인 이미지 판독 (SEM, 웨이퍼 맵, 결함) (조건부) | 공개 모델이 못 읽는 이미지를 분류하고 설명 | 라벨 이미지 수백에서 수천 장. 정상 이미지와 합성 결함도 쓸 수 있음 | VLM 0.5B에서 8B | 중간에서 높음. 실제 SEM에서 탐지 F1 18.1에서 75.2 (OASIS, POSTECH과 삼성전자). 유형과 위치까지 함께 맞히는 비율은 아직 낮음. 판정은 같은 평가에서 인코더와 작은 분류기가 더 높고(F1 83.00 대 64.71), 설명의 사실 여부를 학습 전후로 잰 결과는 없어 조건부 |
| 3 | 정형 추출과 분류 (조건부) | 로그, 알람, 보고서에서 필드 추출, 유형 분류. 작은 모델로 빠르고 일관되게 | 입력과 정답 쌍 수백에서 수천 | 1B에서 8B | 조건부. 같은 8B의 슬롯 추출 F1이 2.0%에서 86.2%로 오른 비교가 있으나 학습한 RoBERTa-large도 85.0% (arXiv 2412.08587). 파서, 구조화 출력, 전용 분류기를 먼저 본다 |
| 4 | 도구 호출, 에이전트 행동 | 사내 도구를 적은 시도로 정확히 호출. 토큰과 시간 절감 | 성공한 실행 기록 수백에서 수천 | 좁은 호출은 1B 이하도 가능, 여러 단계 에이전트는 8B에서 27B | 중간에서 높음. harness adapter 39.5%에서 55.8%, NVIDIA Data Flywheel, FunctionGemma. 모두 배포자 보고. 다른 실행 환경에서의 효과는 어댑터마다 엇갈림 |
| 5 | 문서 읽기 행동 (RAFT), 조건부 | 정답 문서를 받고도 틀리는 오류 줄이기, 문서 인용 | 질문, 문서(정답 포함과 방해 문서), 인용 답. 공개 사례는 4천 건에서 2.7만 건 | 공개 사례는 7B와 8B. 27B 근거 없음 | 중간. 재현 결과가 갈린다. 정답 문서를 준 조건에서 8B의 이득이 과제마다 -5.6에서 +18.3 (CRAFT, DKL) |
| 6 | 화면 조작 (조건부) | 장비, 사내 시스템 화면에서 요소를 찾아 조작 | 화면 캡처와 동작 기록 | GUI 전용 VLM 4B에서 8B, 또는 27B | 낮음에서 중간. 일반 데스크톱에서는 27B 지도 학습으로 평균 63.19에서 68.30 (Harness Tax). 반도체 장비 화면 공개 평가 없음 |
| 7 | 문서 OCR, 파싱 | 사내 양식, 표, 도면 글자 추출 | 기성 모델이 틀리는 양식 수백 장 | OCR VLM 1B에서 8B | 높음 (기성 모델). 한국어 산업 문서는 추가 학습 효과가 보고됨 (BizOnAI-OCR) |
| 제외 | 사내 지식 암기 | 환각 증가 위험, 갱신 불가, 출처 없음 | | | [01 문서](./01-finetuning-vs-rag.md) |

### 1. 검색 모델

환각 문제에 가장 직접 닿는 영역이다. RAG가 틀리는 원인의 상당수는 생성이 아니라 검색이다. 공개 임베딩 모델은 사내 약어와 장비명을 모르므로 "A 장비 B 알람 조치"를 물어도 관련 없는 문서를 가져온다.

- 방법: 사내 문서 조각마다 LLM으로 질문을 만들고 (질문, 정답 문서, 헷갈리는 문서) 묶음으로 학습
- 장점: 모델이 작아 학습이 빠르고, 생성 모델은 그대로 둔다. 실패해도 잃는 것이 적다
- 주의: 리랭커 학습은 LLM이 만든 합성 질의와 hard negative 라벨만으로도 가능하다는 보고가 있다 (arXiv 2510.01229)

최근 공개 사례 (수치는 모두 배포자나 저자 보고값):

| 사례 | 내용 | 결과 |
|---|---|---|
| Cisco IT (Cisco 블로그) | NVIDIA NV-EmbedQA 1B를 합성 도메인 데이터로 파인튜닝. 합성 데이터 생성, hard negative 선별, 대조 학습, 평가까지 GPU 한 장에서 몇 시간 | NDCG@1 약 7점 상승 (상대 10%에서 11%). Cisco는 최적화 전 초기 기준선이라고 밝힘. 리랭커는 다음 단계 |
| Databricks (블로그) | 공개 임베딩 모델(gte)을 합성 질의로 파인튜닝 | Recall@10이 FinanceBench 0.293에서 0.552, DocsQA 0.849에서 0.884. 기성 리랭커만 붙인 값은 각각 0.423, 0.892로, 금융 문서에서는 학습이 높고 DocsQA에서는 리랭커가 높음 |
| CustomIR (arXiv 2510.21729) | 사람 라벨 없이 LLM이 만든 질의와 문서 쌍으로 작은 임베딩 모델 학습. 기업 이메일과 메신저 데이터 | Recall@10 최대 약 2.1%p 상승 (본문 표 기준. 초록은 2.3으로 표기) |
| Dell 발표 (InfoQ) | 사내 용어 검색 실패를 고치려고 공개 임베딩 모델 파인튜닝. hard negative 준비, InfoNCE 학습, LLM 채점. 전문가가 검증한 300문항으로 평가 | 발표자 언급 기준 정답 출처 검색 약 12%, 답변 일치 4% 초과 개선. 정확한 지표와 절대, 상대 구분은 확인하지 못함 |
| `ysmeta/EVE-Embed-1.0-Legal` (한국어, 법률) | BGE-M3 한국어 파생 모델을 판례 검색용으로 파인튜닝 | 판례 검색 자체 평가(단일 정답 기준)에서 nDCG@10 0.6982에서 0.7800. 등급 관련도로 다시 평가한 2.0판에서는 0.6557에서 0.7223. 일반 한국어 검색 점수는 약 0.87로 유지. 따로 고른 hard negative 없이 배치 내 음성 예제로 학습 |
| `sttempler/KORPatent-BGE` (한국어, 특허) | BGE-M3에 단계별 triplet 학습. 분류 코드와 키워드 규칙으로 hard negative 선별. 일반 성능 유지를 위해 KURE-v1과 가중치 보간 | 수치는 검색 요약에서 확인하지 못함 |

읽을 점:

- 한국어 도메인 임베딩 파인튜닝은 BGE-M3나 그 한국어 파생 모델(KURE-v1, BGE-m3-ko)에서 출발해 도메인 질의와 문서 쌍으로 대조 학습하는 방식이 공통이다. hard negative를 따로 고르는 사례(특허)와 배치 내 음성 예제만 쓰는 사례(법률)가 있다
- 도메인 점수만 보지 않는다. 일반 검색 점수가 떨어지지 않았는지 같이 잰다 (위 법률 사례의 방식)
- 향상 폭은 데이터에 따라 2점에서 26점까지 다르다. 공개 수치로 목표를 정할 수 없으므로 사내 기준선을 먼저 잰다. 평가셋에 사내 용어 질의를 따로 묶어 두고, 검색 점수와 최종 답변 정확도를 따로 본다

### 2. 도메인 이미지

공개 모델을 그대로는 못 쓰고 사내 이미지로 학습해야 하는 영역이다. SEM 이미지, 웨이퍼 맵은 공개 VLM 학습 데이터에 거의 없다. 다만 학습 대상이 꼭 VLM은 아니다. 유형 분류만이면 고정한 비전 인코더(DINOv2 등)와 작은 분류기가 기준선이고, VLM은 설명, 새 유형 대응, 조치 후보가 필요할 때 얹는다. 근거는 [07 문서](./07-usecase-evaluation.md)의 (가), 과제별 실효성은 [05 문서](./05-semiconductor-vlm-automation.md)에 있다.

### 3. 정형 추출과 분류

큰 모델에 프롬프트로도 되는 작업이지만, 호출량이 많거나 응답 속도가 중요하면 작은 모델을 파인튜닝하는 쪽이 유리하다. 큰 모델이 만든 정답으로 작은 모델을 학습시키는 증류(distillation) 방식이 잘 맞는다.

- 예: 장비 알람 문장의 원인 유형 분류, 작업 이력에서 조치 항목 추출, 문의 유형별 담당 조직 분류
- 평가가 쉽다. 정답이 필드 값이라 자동 채점이 된다
- 운영 로그를 학습 데이터로 쓰는 방식이 2025년 이후 정형화됐다. NVIDIA Data Flywheel Blueprint는 운영 로그에서 모은 데이터로 작은 모델을 LoRA로 학습한다. 문의 분류(routing) 실험은 운영 기록 729건에 LLM 판정으로 교정한 32건을 더해 중복을 뺀 685건을 학습 60, 테스트 40으로 나눠 (학습 약 411건) 8B가 70B와 같은 96%, 1B가 94%였다 (NVIDIA의 EACL 2026 논문)

### 4. 도구 호출

사내 에이전트가 쓰는 도구 목록과 호출 형식은 공개 모델이 본 적이 없다. 프롬프트에 설명을 넣으면 되지만, 도구가 많아질수록 프롬프트가 길어지고 잘못된 호출이 늘어난다. 성공한 실행 기록으로 LoRA를 학습하면 시도 횟수와 토큰이 줄어든다.

| 사례 | 내용 | 결과 (배포자, 저자 보고) |
|---|---|---|
| Hugging Face harness adapter (2026-11) | Qwen3.8-27B 고정, 에이전트 실행 환경별 LoRA(rank 32)를 강화학습으로 학습 | Terminal-Bench 2.1 통과율 39.5%에서 55.8%, 생성 토큰 중앙값 약 절반. 실행 방식이 다른 평가에서는 기반 모델보다 높기도 낮기도 했다 ([03 문서](./03-public-cases.md)의 1절) |
| OpenPipe ART (공개 도구) | 강화학습(GRPO)으로 LoRA 학습. 보상은 직접 설계하거나 LLM 채점(RULER)으로 대체. 이메일 검색 에이전트 과제 | Qwen2.5-14B 최종 학습 한 번에 H100 한 장, 약 80달러. 같은 이메일 평가에서 직접 설계 보상 96%, RULER 95%, OpenAI o3 90%. 도구 제작사 보고 |
| NVIDIA Data Flywheel Blueprint | 70B 모델의 운영 로그로 Llama-3.2-1B를 LoRA 학습 | 사내 HR 챗봇의 단순 도구 라우팅에서 70B 정확도의 약 98%, 추론 비용 최대 98.6% 절감 |
| FunctionGemma 270M (Google, 2025-12) | 함수 호출 전용 0.27B 모델. 파인튜닝해서 쓰는 것을 전제로 배포 | Mobile Actions 평가 58%에서 85% |
| AWS, "Small Language Models for Efficient Agentic Tool Calling" (arXiv 2512.15943) | 0.35B 모델을 ToolBench로 파인튜닝 | 통과율 77.55%. 비교 대상이 구형 모델이고 워크숍 논문이라 참고 수준 |
| Qwen3.6-27B QLoRA 학습 (Hugging Face 커뮤니티 글, 2026-06) | 상위 모델의 실행 기록을 지도 학습 | 학습본이 기반 모델보다 낮게 나옴 ([01 문서](./01-finetuning-vs-rag.md)의 한계 절) |

읽을 점:

- 어댑터 효과는 실행 환경과 기반 모델에 따라 달라진다. 사내 에이전트 플랫폼에서 직접 평가한다.
- 호출할 도구가 정해진 좁은 과제(분류 후 호출, 인자 채우기)는 1B 이하 모델로 내려갈 수 있다. 여러 단계를 스스로 계획하는 에이전트는 27B급이 필요하다
- 잘된 기록을 따라 하게 하는 지도 학습만으로는 오르지 않을 수 있다. 마지막 사례처럼 오히려 떨어지기도 한다. 성과가 뚜렷한 harness adapter는 실행 환경 안에서 과제 성공 여부를 보상으로 주는 강화학습을 썼다
- 사내 적용은 좁은 호출부터 한다. 성공 여부를 자동으로 판정할 수 있는 과제여야 평가와 학습이 모두 된다

### 5. 문서 읽기 행동

RAG를 붙이고 검색을 고친 뒤에도 정답 문서를 받고 틀리는 오류가 반복될 때 검토한다. 거절까지 가르치려면 "정답 문서가 없는 경우"를 섞고 그 건의 정답 글을 거절 문장으로 바꾼다. 실제 실패 예와 재현 결과는 [09 문서](./09-reader-questions.md)의 질문 5에 있다.

근거는 [01 문서](./01-finetuning-vs-rag.md)의 "파인튜닝이 효과를 내는 곳" 표에 있다. RAFT 자체는 거절을 가르치지 않으므로 거절 예제를 따로 넣는다 ([09 문서](./09-reader-questions.md)의 질문 5). 요점은 세 가지다.

- 거절은 프롬프트가 먼저다. 학습하지 않은 작은 모델도 정답 근거가 없는 문서만 있을 때는 거절 지시로 잘 거절한다. 틀린 값이 적힌 문서를 믿는 것은 거절 학습이 아니라 문서 관리로 푼다. 학습은 주제는 같고 대상이 다른 문서에 속는 실패가 남을 때 검토한다 ([09 문서](./09-reader-questions.md)의 질문 12)
- 학습하면 작은 모델이 큰 모델과 겨룬다. 답할 수 없는 경우를 섞은 합성 데이터로 학습한 작은 모델이 일부 지표에서 2배에서 6배 큰 모델보다 근거 충실도와 거절이 높았다
- 부작용은 과잉 거절이다. 거절률만 보지 말고 답할 수 있는 질문의 정답률을 같이 잰다

### 6. 화면 조작과 7. 문서 OCR

두 영역 모두 기성 모델을 사내 화면과 문서로 먼저 평가한다. 사례는 [03 문서](./03-public-cases.md)의 4절과 5절에 있다.

- 문서 OCR: Qwen3-VL-8B를 한국어 산업 문서로 파인튜닝한 BizOnAI-OCR이 같은 카드에서 비교한 초기 PaddleOCR-VL보다 전체와 표 점수 모두 높았다 ([03 문서](./03-public-cases.md)의 4절). 표가 많은 한국어 문서는 추가 학습 후보다. 전체 점수와 표 점수를 따로 본다
- 화면 조작: 범용 데스크톱에서는 파인튜닝 효과가 확인됐다. 장비 화면은 공개 평가가 없으므로 읽기 전용 필드 추출부터 한다 ([05 문서](./05-semiconductor-vlm-automation.md)). 과학 장비 화면 시뮬레이터 평가(LabOSBench, arXiv 2606.16802)에서는 범용 멀티모달 모델 일곱 중 둘이 GUI 전용 모델보다 높았으므로, 위 표의 "GUI 전용 VLM 4B에서 8B"는 출발점일 뿐이고 사내 범용 VLM도 같은 평가셋에 올린다. 속도가 목적이면 요소 정보로 직접 누르는 방식이 먼저다 ([07 문서](./07-usecase-evaluation.md))

## How: 영역을 고르는 순서

```
1. 지금 가장 아픈 문제가 무엇인가
   ├ 답이 틀린다 (환각)        → 검색 평가부터. 검색이 문제면 1번, 생성이 문제면 5번
   ├ 이미지를 못 읽는다        → 2번
   ├ 느리다, 비싸다, 형식이 깨진다 → 3번
   └ 에이전트가 도구를 헤맨다   → 4번
2. 평가셋을 만들 수 있는가      → 없으면 평가셋 구축이 첫 과제
3. 학습 데이터가 있는가         → 로그, 이력, 라벨이 이미 쌓인 영역을 먼저
```

### 데이터가 이미 있는 곳을 찾는다

파인튜닝 과제의 성패는 대부분 데이터에서 갈린다. 새로 라벨을 붙이는 과제보다, 업무 과정에서 이미 정답이 쌓인 과제가 훨씬 쉽다.

| 이미 쌓여 있을 가능성이 큰 데이터 | 쓸 수 있는 영역 |
|---|---|
| 분류 결과가 붙은 결함, 계측 이미지 | 2 |
| 알람과 조치 이력, 작업 보고서 | 3 |
| 에이전트 실행 로그 | 4 |
| 사내 문서와 검색 로그, 자주 묻는 질문 | 1, 5 |

## References

- [ChipNeMo](https://arxiv.org/abs/2311.00176)
- [Improving Retrieval and RAG with Embedding Model Finetuning (Databricks)](https://www.databricks.com/en/blog/improving-retrieval-and-rag-embedding-model-finetuning)
- [REFINE on Scarce Data](https://arxiv.org/pdf/2410.12890)
- [Enhancing Transformer-Based Rerankers with Synthetic Data](https://arxiv.org/html/2510.01229v1)
- [LoRA Land](https://arxiv.org/abs/2405.00732)
- [RAFT](https://arxiv.org/abs/2403.10131)
- [Hugging Face harness adapters (InfoQ)](https://infoq.com/news/2026/12/huggingface-harness-adapters)
- [Fine-Tuning Embedding Models for Enterprise Retrieval (Cisco 블로그)](https://blogs.cisco.com/ai/fine-tuning-embedding-models-for-enterprise-retrieval-a-practical-guide-with-nvidia-nemotron-recipe)
- [CustomIR: Unsupervised Fine-Tuning of Dense Embeddings for Known Document Corpora](https://arxiv.org/html/2510.21729v1)
- [Fine-tune enterprise RAG embeddings (Dell 발표, InfoQ)](https://www.infoq.com/presentations/fine-tune-enterprise-rag-embeddings/)
- [ysmeta/EVE-Embed-1.0-Legal](https://huggingface.co/ysmeta/EVE-Embed-1.0-Legal), [sttempler/KORPatent-BGE](https://huggingface.co/sttempler/KORPatent-BGE), [nlpai-lab/KURE-v1](https://huggingface.co/nlpai-lab/KURE-v1), [EVE-Bench-Legal-2.0](https://huggingface.co/datasets/ysmeta/EVE-Bench-Legal-2.0#reference-results)
- [NVIDIA Data Flywheel Blueprint 공식 저장소](https://github.com/NVIDIA-AI-Blueprints/data-flywheel/blob/main/README.md#real-world-results-and-what-to-expect), [NVIDIA EACL 2026 논문](https://aclanthology.org/2026.eacl-industry.33.pdf#page=6)
- [FunctionGemma model card (Google)](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=en)
- [Small Language Models for Efficient Agentic Tool Calling (AWS)](https://arxiv.org/abs/2512.15943)
- [QLoRA SFT Distillation Effects on Qwen3.6 27B (Hugging Face 커뮤니티 글)](https://huggingface.co/blog/bytkim/qwen36-27b-reasoning)
- [Hugging Face harness adapter 해설 (MarkTechPost)](https://www.marktechpost.com/2026/11/18/hugging-face-qwen3-8-27b-pi-adapted-lora/)
- [Hugging Face Harness Adapters 공식 발표](https://huggingface.co/blog/harness-adapters-at-scale)
- [OASIS (BMVC 2026)](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01086.pdf), [Harness Tax for GUI Agents](https://arxiv.org/html/2611.36377v1), [BizOnAI-OCR 모델 카드](https://huggingface.co/ONTHEIT/BizOnAI-OCR)
- [OpenPipe ART](https://github.com/openpipe/art), [이메일 에이전트 발표](https://openpipe.ai/blog/art-e-mail-agent), [RULER 결과](https://openpipe.ai/blog/ruler)
- [OCC-RAG](https://arxiv.org/pdf/2606.00683), [GRAB-RAG (AACL 2026)](https://aclanthology.org/2026.aacl-long.153.pdf)

## 관련 문서

- [01. 파인튜닝과 RAG](./01-finetuning-vs-rag.md)
- [05. 반도체 이미지 인식과 장비 자동화](./05-semiconductor-vlm-automation.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [목차](./README.md)
