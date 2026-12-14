---
tags: [finetuning, rag, hallucination, raft, sllm]
level: intermediate
last_updated: 2026-12-13
---

# 파인튜닝과 RAG: 환각은 무엇으로 줄이는가

> 사내 지식을 모델에 외우게 하는 파인튜닝은 환각을 줄이지 못한다. 지식은 RAG로 넣고, 파인튜닝은 그 지식을 다루는 행동을 가르치는 데 쓴다.

## Why: 사내 정보에서 환각이 나는 이유

사내 정보는 외부에 공개되지 않으므로 어떤 공개 모델도 학습한 적이 없다. 모델은 모르는 질문을 받아도 그럴듯한 문장을 만들도록 학습되어 있어서, 사내 용어, 장비명, 공정 조건을 물으면 일반 지식으로 빈칸을 채운다. 이것이 환각이다.

해결 방향은 두 가지로 보인다.

1. 사내 문서로 모델을 파인튜닝해 지식을 가중치에 넣는다
2. 질문할 때 관련 문서를 찾아 프롬프트에 넣는다 (RAG)

직관적으로는 1번이 근본 해결처럼 보이지만, 연구 결과는 반대다.

## What: 연구가 말하는 것

### 지식을 가중치에 넣는 방식의 한계

| 연구 | 핵심 결과 |
|---|---|
| Ovadia 외, "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs" (2023, arXiv 2312.05934) | 새 지식과 기존 지식 모두에서 RAG가 비지도 파인튜닝보다 일관되게 높았다. 모델은 파인튜닝만으로 새 사실을 잘 배우지 못했다 |
| Gekhman 외, "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?" (EMNLP 2024, arXiv 2405.05904) | 모델이 모르던 사실이 담긴 학습 예제는 훨씬 느리게 학습된다. 결국 그 예제를 외우게 되면 기존 지식에 대한 환각이 선형으로 늘어난다. 저자들은 파인튜닝이 새 지식 주입보다 기존 지식 활용을 높이는 데 더 적합하다고 결론 |
| "Establishing Performance Baselines in Fine-Tuning, RAG and Soft-Prompting for Non-Specialist LLM Users" (arXiv 2311.05903) | RAG가 파인튜닝 모델보다 정확했고, 파인튜닝 모델은 원본 모델보다 환각이 더 많았다. 모르는 질문을 거절하는 성향이 파인튜닝으로 약해진 것으로 추정 |
| "Investigating the performance of RAG and fine-tuning" (arXiv 2403.09727) | 환각 지표에서 RAG가 뚜렷하게 우세 |
| SemiKong (반도체 특화 LLM, arXiv 2411.13802) | 70B는 기반 모델 대비 22.35에서 24.02로 올랐지만 8B는 20.49에서 20.81로 차이가 거의 없다. 작은 모델에 도메인 지식을 넣는 효과가 제한적이라는 신호 |

### 후속 연구 (2024년에서 2026년): 지식 주입은 되지만 조건이 붙는다

위 결과가 이후에도 유지되는지 2024년 이후 후속 연구를 따로 찾았다. 큰 방향은 같고, "되기는 하는데 조건이 까다롭다"는 쪽으로 구체화됐다. 지도 학습이 RAG보다 높게 나온 연구도 있다.

| 연구 | 핵심 결과 | 읽을 점 |
|---|---|---|
| Soudani, Kanoulas, Hasibi, "Fine Tuning vs. RAG for Less Popular Knowledge" (SIGIR-AP 2024, arXiv 2403.01432) | Wikipedia의 저빈도 개체에 대한 질문에서 RAG가 파인튜닝보다 뚜렷하게 높음. 파인튜닝 효과는 작은 모델에서 더 크고, 파인튜닝한 작은 모델에 RAG를 붙이면 훨씬 큰 모델과 비슷하거나 높음 | 사내 지식도 공개 모델이 거의 본 적 없다는 점에서 조건이 비슷하다. 작은 모델은 파인튜닝과 RAG를 같이 쓸 때 이득이 크다 |
| Yang 외, "Synthetic continued pretraining" (EntiGraph, ICLR 2025, arXiv 2409.07431) | 130만 토큰 문서 묶음을 개체 관계 중심으로 4.55억 토큰 합성 문서로 불린 뒤 Llama 3 8B를 추가 사전학습. QuALITY 정확도 향상이 추가 사전학습 16.73%p, RAG 20.86%p로 전자가 후자의 약 80%. 이 모델에 RAG를 붙이면 기반 모델 RAG보다 높음 | 이 실험은 원문을 약 350배 분량의 합성 문서로 불렸다. 그래도 RAG를 대체하지 못하고 보완한다 |
| Meta FAIR, UC Berkeley, "Active Reading" (arXiv 2508.09494) | 모델이 스스로 학습 전략(바꿔 쓰기, 연결하기, 자기 질문)을 정해 합성 데이터를 만들게 함. 단순 파인튜닝과 다른 증강보다 전문 도메인 지식 흡수가 높고, 합성 분량을 약 40억 단어까지 늘려도 계속 오름 | 합성 데이터를 얼마나 만드느냐가 성능을 좌우한다. 생성 비용과 학습 비용의 비교는 논문에 없다 |
| Yang 외, "Fine-Tuning vs. RAG for Multi-Hop QA with Novel Knowledge" (arXiv 2601.07054, 2026-01) | 학습 시점 이후의 새 지식으로 만든 다단계 질문에서 비지도 파인튜닝은 기반 모델 대비 향상이 작음. 2024년 사건 질문 정확도는 RAG 65.4%에서 75.3%, 객관식 질문과 답으로 지도 학습한 모델이 검색 없이 81.3%에서 88.4% | 문서를 그냥 읽히는 것으로는 부족하다. 질문과 답 쌍을 충분히 만들 수 있으면 지도 학습이 RAG를 넘기도 한다. 이 문서의 논지와 다른 방향의 결과다 |
| "SPA: A Simple but Tough-to-Beat Baseline for Knowledge Injection" (arXiv 2603.22213, 2026-03) | 같은 합성 토큰 예산(4.55억)의 QuALITY 정확도가 EntiGraph 56.22%, Active Reading 51.75%, SPA 57.03%. 합성에 쓴 생성 모델은 서로 다름 | 지식 주입은 2026년에도 "합성 데이터를 얼마나 잘, 많이 만드느냐"의 연구 주제다 |

사내 프로젝트 관점의 결론: 지식 주입은 불가능한 것이 아니라 조건이 붙는 것이다. 대량의 합성 문서나 질문과 답 쌍을 만드는 작업, 문서가 바뀔 때마다의 재학습, 출처와 권한 문제를 감수할 이유가 있을 때만 한다. 후보는 거의 바뀌지 않고 모든 사용자에게 열려 있는 지식(용어집, 약어, 공정 기본 개념)이다. 이것도 RAG를 떼는 용도가 아니라 RAG와 같이 쓴다.

정리하면 다음과 같다.

- 사실 하나를 안정적으로 외우게 하려면 같은 사실을 여러 표현으로 많이 보여 줘야 한다. 사내 문서는 대개 한 사실이 한 번만 나온다
- 외우는 과정에서 기존 지식이 흔들린다 (환각 증가, 망각)
- 문서가 바뀌면 다시 학습해야 한다. 공정 조건, 장비 사양처럼 자주 바뀌는 정보와 맞지 않는다
- 답의 출처를 보여 줄 수 없다. 사내 업무에서는 근거 문서가 필요하다
- 접근 권한을 나눌 수 없다. 가중치에 들어간 정보는 모든 사용자에게 열린다

### 파인튜닝이 효과를 내는 곳

지식이 아니라 행동을 가르칠 때 결과가 좋다.

| 가르치는 행동 | 근거 |
|---|---|
| 검색된 문서 중 관련 없는 것을 무시하고, 근거 문장을 인용해 답하기 | RAFT (Berkeley, arXiv 2403.10131). LLaMA2-7B의 다섯 과제에서 일반 도메인 파인튜닝과 RAG 조합보다 답 점수가 높음 (인용 정확도는 재지 않음). 다른 연구의 재현에서는 정답 문서를 준 조건의 이득이 과제마다 갈렸다 ([09 문서](./09-reader-questions.md)의 질문 5) |
| 근거가 없으면 모른다고 답하기 | "Honest AI" (KDD Cup 2024, arXiv 2410.09699). 작은 모델에 거절을 학습시키고 RAG와 결합. CRAG의 전제가 틀린 질문 부문(Task 2)에서 1위 |
| 같은 행동의 2026년 근거 | OCC-RAG (arXiv 2606.00683): 합성 질문과 답 약 325만 건(단일 단계 278만, 다단계 42.7만, 거절 4.3만)으로 작은 모델을 학습. 2배에서 6배 큰 Qwen3 모델과 비교해 일부 모델과 지표에서 근거 충실도와 거절이 높음 (저자 보고). Rajapakse, de Rijke (SIGIR 2026): 보상 설계로 3B 모델의 점수가 정답 근거를 방해 문서로 바꾼 조건에서 0.627에서 0.903, 방해 문서를 더한 조건에서 0.400에서 0.535 (표 3. 초록은 상대 43.3%, 39.8%로 적었으나 표로 다시 계산하면 44.0%, 33.8%). 별도 연구인 GRAB-RAG (AACL 2026): 학습하지 않은 3.8B에서 8B 모델은 답이 없는 문서만 주면 거절 지시로 99% 이상 거절한다. 정답 구절의 값을 틀리게 바꾼 문서를 넣으면 지시를 줘도 41.6%에 답한다 (지시가 없으면 58.2%). 이것은 틀린 문서를 믿은 것이라 거절 학습의 근거로 쓸 수 없다 ([09 문서](./09-reader-questions.md)의 질문 12) |
| 도메인 용어와 문체 이해 | ChipNeMo (NVIDIA, arXiv 2311.00176). 도메인 적응 사전학습이 성능 향상의 주된 요인이고, 도메인 데이터로 검색 모델을 파인튜닝하자 적중률이 크게 올랐다. LoRA가 아니라 사내 말뭉치 231억 토큰 사전학습이다. 평가 수치는 [03 문서](./03-public-cases.md)의 2절, 학습에 든 GPU시간은 [09 문서](./09-reader-questions.md)의 질문 2 |
| 도구를 적게, 정확하게 호출하기 | Hugging Face harness adapter (2026-11). Qwen3.8-27B에 LoRA를 붙여 Terminal-Bench 2.1 통과율 39.5%에서 55.8%, 생성 토큰은 약 절반 (배포자 보고). 다른 실행 환경과 새 기반 모델에서는 효과가 엇갈린다 ([03 문서](./03-public-cases.md)의 1절) |
| 작은 모델로 도구 호출 옮기기 | 운영 로그로 학습한 1B 모델이 단순 도구 라우팅에서 70B 정확도의 약 98% (NVIDIA Data Flywheel), 함수 호출 전용 0.27B 모델이 파인튜닝으로 58%에서 85% (FunctionGemma). 모두 배포자 보고 ([04 문서](./04-high-value-areas.md)의 4절) |
| 좁은 과제의 정확도 | LoRA Land (arXiv 2405.00732). 310개 LoRA 모델 중 224개가 당시 GPT-4를 넘음. 2024년 기준이고 벤치마크형 과제라는 한계 |

## How: 판단 기준

### 문제 유형별 처방

| 겪는 증상 | 원인 | 처방 |
|---|---|---|
| 사내 용어, 장비, 조건을 지어냄 | 모델이 그 정보를 본 적 없음 | RAG. 문서를 찾아 넣는다 |
| 문서를 넣어 줬는데도 틀린 답 | 검색이 엉뚱한 문서를 가져옴 | 임베딩, 리랭커 파인튜닝 (가장 싸고 효과가 확실) |
| 정답 문서가 들어갔는데도 틀리게 답함 | 비슷한 값, 적용 대상, 주석을 혼동. 사내 지식처럼 모델이 처음 보는 사실에서는 자기 기억을 믿어서라고 보기 어렵다 | 문서 수 줄이기, 리랭커, 조건 대조 지시를 먼저 쓴다. 같은 오류가 반복되면 RAFT 방식 학습을 학습 전과 비교한다 |
| 근거가 없는데도 답을 만듦 | 거절 행동 부족 | 프롬프트와 답하기 전 충분성 판정을 먼저 쓴다. 답이 없는 문서는 프롬프트로 거절된다 (GRAB-RAG). 연도나 대상이 다른 문서에 속는 실패가 남으면 거절 예제 학습을 검토한다 |
| 사내 약어를 다른 뜻으로 해석 | 용어 모름 | 용어집을 프롬프트나 RAG에 넣기. 양이 많으면 도메인 적응 |
| 출력 형식이 자주 깨짐 | 형식 준수 부족 | 구조화 출력 기능 먼저, 부족하면 파인튜닝 |
| 이미지(SEM, 웨이퍼 맵)를 못 읽음 | 도메인 이미지에 약함 (본 적이 없어서라는 원인은 확인되지 않음) | 기성 모델에 정상 이미지와 유사 사례를 보여 주는 방법을 먼저 본다. 유형 분류만이면 고정한 비전 인코더와 작은 분류기가 기준선이고, 설명이나 새 유형 대응까지 필요하면 VLM 파인튜닝 ([07 문서](./07-usecase-evaluation.md)) |

### 파인튜닝을 시작하기 전 확인 순서

1. 평가셋이 있는가. 실제 질문 100개에서 300개와 정답. 없으면 개선됐는지 알 수 없다
2. 프롬프트 개선과 RAG로 어디까지 되는가. 기준선 점수를 적는다. 검색이 맞는 문서를 가져왔는지와 답이 맞는지를 따로 잰다 (자체 검색으로 답한 점수와 정답 근거를 직접 넣어 준 점수를 같이 재는 방식. 반도체 문헌 RAG 평가인 FAB-Bench가 이 설계를 제안했으나 검색 지표와 차이 수치는 보고하지 않았다. arXiv 2605.26476, [09 문서](./09-reader-questions.md))
3. 남은 오류가 지식 부족인가, 행동 문제인가. 오류 50개를 직접 읽고 분류한다
4. 행동 문제가 많고 같은 유형이 반복될 때 파인튜닝을 시작한다

### 지식과 행동을 같이 쓰는 구조

```
질문
 └ 검색 (파인튜닝한 임베딩, 리랭커)  ... 사내 지식은 여기서 들어옴, 갱신은 색인만 다시
     └ 생성 (RAFT 방식으로 파인튜닝한 sLLM)  ... 문서를 읽고 인용, 근거 없으면 거절
         └ 답 + 근거 문서
```

지식은 색인에, 행동은 가중치에 둔다. 문서가 바뀌어도 모델을 다시 학습하지 않아도 된다.

## 한계

- 초기 연구는 2023년에서 2024년의 작은 모델이나 구형 모델로 실험했다. 최신 27B급 모델에서 수치는 다를 수 있다. 2025년에서 2026년 연구도 방향은 같다 (위 후속 연구 절)
- 어댑터 효과는 기반 모델과 설정마다 다시 재야 한다. [03 문서](./03-public-cases.md)의 실행 환경별 평가를 참고한다.
- 파인튜닝이 항상 올리는 것도 아니다. Qwen3.6-27B에 상위 모델의 실행 기록을 QLoRA로 학습시킨 공개 실험(Hugging Face 커뮤니티 글, 2026-06)에서는 Terminal-Bench 2.0 통과율이 기반 모델 42.70%, 1차 학습본(추론 기록 없는 실행 기록 위주) 28.09%, 2차 학습본(추론 기록 포함) 40.45%로 기반 모델이 가장 높았다 (89문제, 1회 실행). 실행마다 시간 제한이 달라(기반 모델 3시간, 2차 학습본 1시간) 엄밀한 비교는 아니다. 기반 모델과 같은 평가셋, 같은 조건으로 비교하지 않으면 나빠진 것을 모른다
- 거절 학습에는 부작용이 있다. RAG를 붙인 모델은 답할 수 있는 질문까지 거절하는 과잉 거절을 보이고, 거절 학습 방식에 따라 이것이 더 커진다 (arXiv 2509.01476). 거절률과 정답률을 같이 본다
- "RAG가 항상 이긴다"는 뜻은 아니다. 검색이 나쁘면 RAG도 환각을 낸다. 검색 품질 평가가 먼저다
- 고객 지원 과제 8종, 모델 13개를 비교한 Dialpad 연구(arXiv 2609.27262)는 여러 과제를 한 번에 학습하는 전체 파인튜닝이 가장 안정적인 기본값이라고 보고한다. 과제가 여러 개면 따로 학습하는 것보다 묶어서 학습하는 편이 낫다

## References

- [Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs](https://arxiv.org/abs/2312.05934)
- [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904)
- [Establishing Performance Baselines in Fine-Tuning, RAG and Soft-Prompting](https://arxiv.org/pdf/2311.05903)
- [Investigating the performance of RAG and fine-tuning](https://arxiv.org/pdf/2403.09727)
- [RAFT: Adapting Language Model to Domain Specific RAG](https://arxiv.org/abs/2403.10131)
- [Honest AI: Fine-Tuning "Small" Language Models to Say "I Don't Know"](https://arxiv.org/pdf/2410.09699)
- [ChipNeMo: Domain-Adapted LLMs for Chip Design](https://arxiv.org/abs/2311.00176)
- [SemiKong](https://arxiv.org/abs/2411.13802)
- [LoRA Land: 310 Fine-tuned LLMs that Rival GPT-4](https://arxiv.org/abs/2405.00732)
- [Can One Adapted Model Do It All?](https://arxiv.org/pdf/2609.27262)
- [Hugging Face harness adapters 기사 (InfoQ)](https://infoq.com/news/2026/12/huggingface-harness-adapters)
- [Fine Tuning vs. RAG for Less Popular Knowledge](https://arxiv.org/html/2403.01432v3)
- [Synthetic continued pretraining (EntiGraph)](https://arxiv.org/abs/2409.07431)
- [Active Reading (Meta FAIR, UC Berkeley)](https://arxiv.org/html/2508.09494v1)
- [Fine-Tuning vs. RAG for Multi-Hop Question Answering with Novel Knowledge](https://arxiv.org/abs/2601.07054)
- [SPA: A Simple but Tough-to-Beat Baseline for Knowledge Injection](https://arxiv.org/pdf/2603.22213)
- [OCC-RAG: Optimal Cognitive Core for Faithful Question Answering](https://arxiv.org/pdf/2606.00683)
- [Rajapakse, de Rijke: 작은 모델의 거절 보상 설계 (SIGIR 2026)](https://doi.org/10.1145/3805712.3809891)
- [GRAB-RAG (AACL 2026)](https://aclanthology.org/2026.aacl-long.153.pdf)
- [Do Retrieval Augmented Language Models Know When They Don't Know?](https://arxiv.org/html/2509.01476v3)
- [QLoRA SFT Distillation Effects on Qwen3.6 27B Agentic Coding Harness Fluency (Hugging Face 커뮤니티 글)](https://huggingface.co/blog/bytkim/qwen36-27b-reasoning)
- [FAB-Bench 공정 문서 RAG 평가](https://arxiv.org/abs/2605.26476)
- [Hugging Face Harness Adapters 공식 발표](https://huggingface.co/blog/harness-adapters-at-scale)
- [NVIDIA Data Flywheel Blueprint 공식 저장소](https://github.com/NVIDIA-AI-Blueprints/data-flywheel/blob/main/README.md#real-world-results-and-what-to-expect)
- [FunctionGemma model card (Google)](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=en)

## 관련 문서

- [04. 업무에 도움이 되는 파인튜닝 영역](./04-high-value-areas.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [목차](./README.md)
