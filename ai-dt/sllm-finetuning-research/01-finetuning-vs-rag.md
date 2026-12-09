---
tags: [finetuning, rag, hallucination, raft, sllm]
level: intermediate
last_updated: 2026-12-09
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
| 검색된 문서 중 관련 없는 것을 무시하고, 근거 문장을 인용해 답하기 | RAFT (Berkeley, arXiv 2403.10131). PubMed, HotpotQA 등에서 일반 도메인 파인튜닝과 RAG 조합보다 높음 |
| 근거가 없으면 모른다고 답하기 | "Honest AI" (KDD Cup 2024, arXiv 2410.09699). 작은 모델에 거절을 학습시키고 RAG와 결합했을 때 CRAG 벤치마크에서 가장 높음 |
| 도메인 용어와 문체 이해 | ChipNeMo (NVIDIA, arXiv 2311.00176). 도메인 적응 사전학습이 성능 향상의 주된 요인. 도메인 데이터로 검색 모델을 파인튜닝하자 적중률이 크게 오름 |
| 도구를 적게, 정확하게 호출하기 | Hugging Face harness adapter (2026-11). Qwen3.8-27B에 LoRA를 붙여 Terminal-Bench 2.1 통과율 39%에서 55%, 과제당 토큰은 약 절반 (배포자 보고값) |
| 좁은 과제의 정확도 | LoRA Land (arXiv 2405.00732). 310개 LoRA 모델 중 224개가 당시 GPT-4를 넘음. 2024년 기준이고 벤치마크형 과제라는 한계 |

## How: 판단 기준

### 문제 유형별 처방

| 겪는 증상 | 원인 | 처방 |
|---|---|---|
| 사내 용어, 장비, 조건을 지어냄 | 모델이 그 정보를 본 적 없음 | RAG. 문서를 찾아 넣는다 |
| 문서를 넣어 줬는데도 틀린 답 | 검색이 엉뚱한 문서를 가져옴 | 임베딩, 리랭커 파인튜닝 (가장 싸고 효과가 확실) |
| 맞는 문서가 들어갔는데도 무시하고 지어냄 | 모델이 문서보다 자기 기억을 믿음 | RAFT 방식 파인튜닝 |
| 근거가 없는데도 답을 만듦 | 거절 행동 부족 | 프롬프트로 먼저 시도, 부족하면 거절 예제로 파인튜닝 |
| 사내 약어를 다른 뜻으로 해석 | 용어 모름 | 용어집을 프롬프트나 RAG에 넣기. 양이 많으면 도메인 적응 |
| 출력 형식이 자주 깨짐 | 형식 준수 부족 | 구조화 출력 기능 먼저, 부족하면 파인튜닝 |
| 이미지(SEM, 웨이퍼 맵)를 못 읽음 | 도메인 이미지를 본 적 없음 | VLM 파인튜닝. 이 경우는 파인튜닝이 사실상 유일한 길 |

### 파인튜닝을 시작하기 전 확인 순서

1. 평가셋이 있는가. 실제 질문 100개에서 300개와 정답. 없으면 개선됐는지 알 수 없다
2. 프롬프트 개선과 RAG로 어디까지 되는가. 기준선 점수를 적는다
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

- 위 연구는 대부분 2023년에서 2024년의 작은 모델이나 구형 모델로 실험했다. 최신 27B급 모델에서 수치는 다를 수 있다. 방향은 최근 연구에서도 유지된다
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

## 관련 문서

- [04. 업무에 도움이 되는 파인튜닝 영역](./04-high-value-areas.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [목차](./README.md)
