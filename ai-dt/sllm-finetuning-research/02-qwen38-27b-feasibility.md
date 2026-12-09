---
tags: [qwen, finetuning, qlora, lora, gpu, license]
level: intermediate
last_updated: 2026-12-09
---

# Qwen3.8-27B 파인튜닝 가능성

> Qwen3.8-27B는 라이선스와 기술 양쪽에서 파인튜닝에 문제가 없다. 24GB GPU 한 장에서 QLoRA가 돈다. 다만 과제가 좁으면 더 작은 모델이 낫다.

## Why: 확인이 필요한 이유

사내에서 모델을 고쳐 쓰려면 세 가지가 맞아야 한다. 라이선스가 수정과 사내 사용을 허용하는지, 가진 GPU로 학습이 되는지, 폐쇄망에서 운영할 수 있는지다.

## What: 모델 정보

| 항목 | 내용 |
|---|---|
| 공개 | Alibaba, 2026년 8월 (발표 8월 3일, 가중치 공개 8월 13일에서 14일) |
| 구조 | 27B dense, 이미지 입력을 받는 VLM |
| 컨텍스트 | 기본 262,144 토큰, 1M까지 확장 가능 |
| 라이선스 | Apache 2.0. 상업적 사용, 수정, 재배포 허용 |
| 같은 계열 | Qwen3.5-27B (2026-02), Qwen3.6-27B (2026-04) 모두 Apache 2.0 |
| 후속 | Qwen4-Max (2026-11-16)는 가중치 비공개. 공개 가중치는 Qwen4-35B-A3B (2026-12-04, Apache 2.0)가 처음. Qwen 4의 27B dense 모델은 확인되지 않음. 아래 "후속 모델" 절 참고 |

27B는 "작은 모델"의 위쪽 끝이다. GPU 한 장에서 돌아간다는 뜻에서 작지만, 과제 하나를 위한 모델로는 크다.

### 후속 모델: Qwen 4 (2026-12-09 기준)

| 모델 | 공개 | 가중치 | 비고 |
|---|---|---|---|
| Qwen4-Max | 2026-11-16 | 비공개. QwenCloud API와 자사 제품(QwenWork, QwenStudio)으로 제공 | Qwen3.8-Max는 가중치를 공개했으나 Qwen4-Max에서 다시 비공개로 돌아감 |
| Qwen4-35B-A3B | 2026-12-04 | 공개, Apache 2.0 | MoE 구조. 모델 카드 기준 언어부 35B, 토큰당 활성 3B. 그 외 n-gram 임베딩 20B와 다중 토큰 예측(MTP) 2B를 따로 표기 (BF16 저장소는 57B로 표시). 글자, 이미지, 영상 입력, 컨텍스트 1M. BF16, FP8, GGUF 제공. vLLM, SGLang, llama.cpp 지원 |
| 그 외 크기 | 미정 | | Alibaba는 작은 공개 모델을 "곧" 낸다고만 밝힘. 27B, Plus, Flash 같은 이름은 일부 자료에만 있고 공식 확인 안 됨 |

프로젝트에 주는 의미:

- Qwen4-35B-A3B는 공개 직후부터 파인튜닝 자료가 나왔다. Hugging Face가 공개 당일 파인튜닝 실험 글을 냈고, Unsloth 2026.12로 학습한 커뮤니티 LoRA도 있다 (추론 예제 12,392개, 96GB GPU 한 장, 약 1.2시간. 성능 비교는 없음)
- 다만 효과는 아직 엇갈린다. Hugging Face의 Pi 환경 프리뷰 어댑터는 Terminal-Bench 2.1 공통 84과제의 3회 평균 성공률이 기반 모델 79.4%, 어댑터 74.6%로 오르지 않았다 (차이의 95% 신뢰구간 -12.9에서 +3.6%p). 줄어든 것은 출력 토큰이다 (양쪽이 성공한 70과제 평균 38,300개에서 22,100개). 같은 글의 보안 알림 분류 실험에서는 별도 평가 12과제 중 기반 모델 4개, 50회 갱신 어댑터 6개, 100회 갱신 어댑터 3개 통과였다. 표본이 작아 판단하기 이르다
- Qwen3.8-27B 어댑터(39.5%에서 55.8%)와는 추론 설정과 집계 방식이 달라 직접 비교할 수 없다. 새 기반 모델에서는 어댑터 효과를 처음부터 다시 잰다
- 메모리는 다시 재야 한다. 활성 3B는 토큰당 계산량이고 메모리는 전체 가중치가 차지한다. n-gram 임베딩과 MTP 가중치까지 올리면 27B dense보다 크다. Qwen3.8-27B의 24GB QLoRA 수치를 그대로 옮기지 않는다
- 권장: 사례와 가이드가 쌓인 Qwen3.8-27B로 시작한다. 평가셋이 준비되면 Qwen4-35B-A3B를 파인튜닝 없이 같은 평가셋에 돌려 비교하고, 그 결과로 기반 모델을 정한다
- 기반 모델은 2개월에서 4개월 간격으로 바뀐다 (3.5는 2월, 3.6은 4월, 3.8은 8월, 4는 12월). 어댑터는 기반 모델에 묶이므로 모델이 바뀌면 다시 학습한다. 학습 데이터와 평가셋을 모델과 무관하게 관리하면 재학습은 며칠 일이다
- 가중치 공개 정책도 바뀔 수 있다. 최상위 모델은 공개와 비공개를 오갔다. 사내에 반입한 가중치와 라이선스 사본은 버전별로 보관한다

### 라이선스

Apache 2.0은 파인튜닝한 결과물을 사내에서 쓰는 데 제약이 없다. 가중치를 외부에 배포하지 않는 한 고지 의무도 사내 사용에는 걸리지 않는다. 사내 반입 전에 모델 카드의 LICENSE 파일을 직접 확인한다 (이번 조사는 기사와 요약 기준).

### 필요한 GPU

| 방식 | VRAM | 출처 |
|---|---|---|
| QLoRA (4bit) | 24GB | Unsloth 공식 Qwen3.8 가이드 |
| LoRA (16bit) | 36GB 초과 | 같은 가이드 |
| 전체 파인튜닝 | LoRA의 약 4배 | 같은 가이드 |
| 실측 사례: RTX 4090 한 장 QLoRA | 최대 21.5GiB | 개인 블로그 (shimin.io) |
| 실측 사례: 4bit 가중치만 | 24GiB 중 16GiB | Towards Data Science 글 |

- 24GB에서는 여유가 거의 없다. 4bit 가중치만 16GiB라 gradient checkpointing과 loss chunking을 써야 들어간다 (학습 시간 약 22% 증가)
- 이미지 학습은 이미지 토큰만큼 메모리가 더 든다. 공식 문서에 이미지 학습 전용 수치는 없다. 고해상도 이미지를 쓰려면 48GB 이상을 잡는 편이 안전하다. 한 공개 레시피는 회로도 이미지 학습에 96GB GPU 한 장과 16bit LoRA를 썼다
- 학습 시간 감각: 예제 2,000개 QLoRA가 RTX 4090에서 하룻밤

### 도구

Unsloth가 Qwen3.8 전용 학습 가이드와 4bit 체크포인트(`Qwen3.8-27B-unsloth-bnb-4bit`)를 제공한다. 이미지 학습은 vision layer를 켜고 `UnslothVisionDataCollator`와 대화형 이미지 데이터셋을 쓴다. 텍스트만 학습할 때는 `finetune_vision_layers=False`.

## How: 문제가 없는지 따져 보는 항목

| 항목 | 판단 | 설명 |
|---|---|---|
| 라이선스 | 문제 없음 | Apache 2.0 |
| 학습 가능성 | 문제 없음 | 24GB QLoRA부터 가능. 공개 어댑터가 이미 여러 개 |
| 성능 손상 | 관리 필요 | LoRA는 원본 가중치를 건드리지 않으므로 어댑터만 떼면 원래대로 돌아온다. 과적합하면 일반 능력이 떨어지므로 원본과 같은 평가셋으로 비교. 같은 계열 Qwen3.6-27B QLoRA 공개 실험에서 학습본이 기반 모델보다 낮게 나온 사례가 있다 (Terminal-Bench 2.0 기준 42.70% 대 28.09%, 재학습 후 40.45%. 실행마다 시간 제한이 달라 참고 수준) |
| 환각 | 관리 필요 | 새 사실을 외우게 하는 데이터는 환각을 늘린다. [01 문서](./01-finetuning-vs-rag.md) 참고 |
| 기밀 | 관리 필요 | 학습 데이터가 어댑터 가중치에 남는다. 어댑터 파일은 학습 데이터와 같은 등급으로 관리. 접근 권한이 다른 문서를 한 어댑터에 섞지 않는다 |
| 폐쇄망 반입 | 절차 필요 | 가중치(수십 GB), 4bit 체크포인트, 학습 라이브러리와 의존 패키지를 사내 절차로 반입. 버전 조합을 고정해 기록 |
| 추론 비용 | 검토 필요 | 27B는 추론도 GPU 한 장을 거의 다 쓴다. 호출이 많은 과제면 작은 모델이 유리 |

### 27B가 맞는 경우와 아닌 경우

| 과제 | 권장 크기 | 이유 |
|---|---|---|
| 여러 문서를 읽고 추론해 답하는 RAG 생성기, 코딩과 도구 호출 에이전트 | 27B | 추론력과 긴 컨텍스트가 필요 |
| 결함 이미지 분류와 설명, 문서 OCR, 화면 요소 찾기 | 2B에서 8B | 공개 사례 대부분이 이 크기. 학습과 추론이 훨씬 빠름 |
| 분류, 정형 추출, 라우팅 | 1B에서 4B | 좁은 과제는 작은 모델로 충분 |
| 검색 | 임베딩, 리랭커 모델 (0.5B 안팎) | 생성 모델이 아닌 검색 모델을 학습 |

권장: 27B는 파인튜닝 없이 RAG 생성기와 합성 데이터 생성용 teacher로 먼저 쓰고, 파인튜닝은 작은 모델부터 시작한다. 27B 파인튜닝은 작은 모델로 부족하다는 것이 평가로 확인된 뒤에 한다.

## References

- [Qwen3.8-27B 공개 기사 (GIGAZINE)](https://gigazine.net/gsc_news/en/20260817-qwen3-8-27b/)
- [Qwen3.8-27B Apache 2.0 공개 정리](https://techjacksolutions.com/ai-brief/qwen3-8-27b-open-source-apache-2-multimodal-release/)
- [Qwen (Wikipedia)](https://en.wikipedia.org/wiki/Qwen)
- [Unsloth Qwen3.8 Fine-tuning Guide](https://unsloth.ai/docs/models/qwen3.8/train)
- [Unsloth changelog](https://unsloth.ai/docs/new/changelog)
- [QLoRA Fine-Tuning on One RTX 4090 (Towards Data Science)](https://towardsdatascience.com/qlora-fine-tuning-on-one-rtx-4090-doubled-qwens-working-blender-scripts/)
- [Fine-Tuning Local Models for the GPU Poor](https://shimin.io/journal/fine-tuning-local-models-for-the-gpu-poor/)
- [talk-to-schematic: Qwen3.8-27B vision 학습 레시피](https://github.com/tkarcheski/talk-to-schematic-unsloth)
- [Qwen4-35B-A3B 공식 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Hugging Face 공개 및 파인튜닝 실험 글](https://huggingface.co/blog/qwen4), [Qwen4 Pi 프리뷰 어댑터](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted-xhigh-preview), [Unsloth로 학습한 커뮤니티 LoRA](https://huggingface.co/rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled)
- [Alibaba opens Qwen4-35B-A3B (TechNode)](https://technode.com/2026/12/04/alibaba-opens-qwen4-35b-a3b-with-multimodal-input-and-million-token-context/)
- [Alibaba Qwen4-35B-A3B open-weight MoE (MarkTechPost)](https://www.marktechpost.com/2026/12/04/alibaba-qwen4-35b-a3b-open-weight-moe-1m-context/)
- [Alibaba launches Qwen4-Max without open weights (The Next Web)](https://thenextweb.com/news/alibaba-launches-qwen4-max-flagship-ai-model-without-open-weights)
- [Alibaba Unveils Qwen4-Max (Alibaba Cloud)](https://www.alibabacloud.com/press-room/alibaba-unveils-qwen4-max)
- [QLoRA SFT Distillation Effects on Qwen3.6 27B (Hugging Face 커뮤니티 글)](https://huggingface.co/blog/bytkim/qwen36-27b-reasoning)

## 관련 문서

- [03. Hugging Face와 논문 공개 사례](./03-public-cases.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [목차](./README.md)
