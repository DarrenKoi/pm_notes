---
tags: [huggingface, lora, vlm, qwen, case-study, semiconductor]
level: intermediate
last_updated: 2026-12-09
---

# Hugging Face와 논문 공개 사례

> Qwen 계열을 파인튜닝한 공개 사례를 영역별로 모았다. 작은 VLM(2B에서 8B)에 LoRA를 붙인 사례가 가장 많고, 27B는 코딩 에이전트용 어댑터가 대표적이다.

> [!info] 확인 수준
> 모델 카드 원문은 이 세션에서 열지 못했다. 아래 내용은 검색 결과에 나온 모델 카드, 논문 요약, 기사 인용 기준이다. 다운로드 수, 최종 수정일, 유지 여부는 확인하지 못했다. 수치는 모두 배포자나 저자 보고값이다.

## Why: 사례를 보는 이유

"된다더라"와 "누가 어떤 데이터로 어떤 결과를 냈다"는 다르다. 프로젝트 범위를 정하려면 모델 크기, 데이터 양, 결과 수준을 실제 사례에서 가져와야 한다.

## What: 영역별 사례

### 1. Qwen3.8-27B 직접 파인튜닝

| 모델, 저장소 | 무엇을 했나 | 결과 |
|---|---|---|
| `harness-hub/Qwen3.8-27B-pi-adapted`, `-opencode-adapted` (Hugging Face 공식, 2026-11) | 코딩 에이전트 실행 환경(Pi, OpenCode, Hermes Agent) 안에서 강화학습으로 LoRA 학습. 기반 모델은 고정 | Pi 환경 Terminal-Bench 2.1: 39%에서 55%, 과제당 토큰 2.9K에서 1.5K. SWE-bench Pro 어려운 51문제: 39.2%에서 64.7%. AutomationBench 300문제는 기반 모델과 비슷 |
| `PixelProof/qwen3.8-27b-pixelproof-lora-adapters` | 이미지 질문 데이터로 지도 학습한 LoRA 12종 | 수치 확인 못함 |
| `tkarcheski/talk-to-schematic-unsloth` (GitHub) | 회로도 이미지를 읽고 검토하는 vision LoRA 레시피. 96GB GPU, 16bit LoRA | 수치 확인 못함 |
| Towards Data Science 글 (Shimin Zhang) | RTX 4090 한 장, QLoRA, 예제 2,000개(상위 모델이 작성한 Blender 스크립트) | 제목 기준 동작하는 스크립트 비율 약 2배 |

모델 카드의 model tree에는 Qwen3.8-27B 파생 모델이 수십 개 표시된다 (어댑터, 병합, 양자화 포함 수치일 수 있음).

읽을 점: 27B 파인튜닝 사례는 지식 주입이 아니라 도구 사용 행동과 특정 출력 생성에 집중되어 있다. harness adapter는 "모델이 쓰이는 환경에 맞춰 행동을 고친다"는 방향의 대표 사례다. 사내 에이전트 플랫폼의 도구 호출에도 같은 방식을 쓸 수 있다.

### 2. 반도체

| 사례 | 내용 | 결과와 한계 |
|---|---|---|
| WaferSAGE (arXiv 2604.27629), `youknowho/qwen3vl-wafer-defect-lora`, 데이터 `Niraya666/wafermap-vqa-2602` | Qwen3-VL-4B에 LoRA(r=16, alpha=16, vision과 language layer 모두). 합성 웨이퍼 맵 질의응답 데이터로 학습 후 채점 기준표 기반 강화학습 | LLM 채점 10점 만점에서 6.49. Gemini-3-Flash 7.15에 근접. 평가셋은 웨이퍼 맵 54장으로 작다. 사내 설치용 대안으로 제시 |
| Failure-Aware Refinement (arXiv 2606.08908, 2026-06, 국내 연구진) | Qwen3-VL에 LoRA. 리소그래피 이미지에서 결함 수, 종류, 위치 상자 예측. 2단계에서 1단계 오류를 교정 | 수치 확인 못함. 분류가 아닌 위치 검출까지 VLM으로 한 사례 |
| SEM-CLIP (arXiv 2502.14884) | CLIP 기반 few-shot SEM 결함 분류와 분할. 소수 샘플로 일부 층만 학습 | VLM 생성 모델이 아닌 CLIP 계열. SEM 이미지 소량 데이터 접근의 기준 사례 |
| SPIE 발표 "GenAI applications of vision-language models for semiconductor defect classification" | VLM을 반도체 이미지로 파인튜닝해 적은 학습 샘플로 분류 | 초록만 확인 |
| SemiKong (Aitomatic, Llama 3 계열 8B와 70B) | 반도체 공정 문서로 사전학습과 파인튜닝. 식각 공정 중심 | 전문가 기준표 987문항: 70B 24.02 대 기반 22.35, 8B 20.81 대 기반 20.49. 작은 모델은 차이가 미미 |
| ChipNeMo (NVIDIA) | 칩 설계 문서로 도메인 적응 사전학습, 검색 모델 파인튜닝 | 70B가 엔지니어 챗봇과 EDA 스크립트에서 당시 GPT-4를 넘음. 사내 데이터 규모가 큰 회사의 사례 |

### 3. 산업 결함 검사

| 사례 | 내용 | 결과 |
|---|---|---|
| LNG 탱크 제조 검사 (Springer, Int J Adv Manuf Technol, 2026) | Qwen, Gemma-3, LLaVA 계열 VLM 7종을 24GB GPU 제약에서 QLoRA | Qwen3-VL-8B가 모든 지표에서 가장 높음 |
| 송전 설비 결함 등급 (arXiv 2605.28822) | Qwen3-VL-8B LoRA (rank 32, alpha 128) | 수치 확인 못함 |
| 철강 표면 결함 (Qwen2.5-VL LoRA) | 결함 설명과 위치 표시 | 수치 확인 못함 |
| `NonomiyaIzumi/qwen3-8b-defect-agent-lora` | 결함 분석 에이전트용 LoRA | 수치 확인 못함 |

읽을 점: 24GB GPU, 8B 이하 VLM, QLoRA 조합이 제조 현장 검사의 사실상 표준 구성이다.

### 4. 문서 OCR과 파싱

| 모델 | 기반 | 특징 |
|---|---|---|
| olmOCR 2 (Allen AI) | Qwen2.5-VL-7B 파인튜닝, Apache 2.0 | olmOCR-Bench 82.4. 영어 중심 |
| PaddleOCR-VL | 레이아웃 검출 + 0.9B VLM | 글자, 표, 수식, 차트. 100개 이상 언어 |
| dots.ocr | 1.7B | 레이아웃과 글자를 JSON으로, 표는 HTML로. MIT |
| Nanonets-OCR2-3B | 3B | Markdown과 HTML 표 출력 |
| `JackChew/Qwen2-VL-2B-OCR` | Qwen2-VL-2B | 급여명세서, 송장 같은 특정 양식 추출 개선 |

읽을 점: 문서 파싱은 이미 좋은 공개 모델이 많다. 처음부터 학습하지 말고 기성 모델을 사내 문서로 평가한 뒤, 틀리는 양식에만 추가 학습한다.

### 5. 화면 조작 (GUI) 에이전트

| 모델 | 내용 |
|---|---|
| UI-TARS-1.5-7B (ByteDance) | Qwen2-VL 기반. 화면 캡처만 보고 클릭, 입력 동작 생성. Apache 2.0, 자체 설치 가능. 가장 강한 버전은 비공개 유료 |
| GUI-Owl-7B, OpenCUA, ScaleCUA | 공개 대안. MMBench-GUI-L2에서 GUI-Owl-7B 80.49, UI-TARS-1.5-7B 64.32 |
| `zaid646/multimodal-vision-agent-lora` | Qwen2.5-7B QLoRA. 화면 지시를 브라우저 동작(click, type, scroll)으로 변환 |
| `Vokturz/Loyca-Qwen3-VL-2B-Instruct-OCR` | 화면 캡처와 UI 글자 인식용 2B |
| `kugelblytz/qwen-vla-libero-lora` (GitHub) | Qwen3.5-4B, 2B에 LoRA를 붙여 로봇 조작 정책으로 사용. LIBERO-Object 성공 19/100에서 63/100 |

읽을 점: 산업 장비 HMI나 장비 제어 화면에서 평가한 공개 사례는 찾지 못했다. 사내 화면으로 직접 평가해야 한다.

## How: 사례에서 가져올 기준

| 항목 | 공개 사례의 범위 |
|---|---|
| 모델 크기 | 이미지 과제 2B에서 8B, 추론과 에이전트 과제 27B |
| 방식 | LoRA, QLoRA가 대부분. rank 16에서 32 |
| 데이터 | 수백에서 수천 건. 상위 모델로 만든 합성 데이터를 많이 씀 |
| GPU | 24GB 한 장이 기준선 |
| 평가 | LLM 채점이 많고 평가셋이 작다. 사내 프로젝트는 사람이 확인한 평가셋을 따로 둬야 한다 |
| 비교 대상 | 상용 대형 모델에 "근접"이 일반적. 좁은 과제에서만 넘어선다 |

## References

- [Hugging Face harness adapters (InfoQ)](https://infoq.com/news/2026/12/huggingface-harness-adapters)
- [harness-hub/Qwen3.8-27B-opencode-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-opencode-adapted)
- [PixelProof/qwen3.8-27b-pixelproof-lora-adapters](https://huggingface.co/PixelProof/qwen3.8-27b-pixelproof-lora-adapters)
- [WaferSAGE](https://arxiv.org/pdf/2604.27629), [youknowho/qwen3vl-wafer-defect-lora](https://huggingface.co/youknowho/qwen3vl-wafer-defect-lora)
- [Failure-Aware Refinement of VLM for Lithography Defect Detection](https://arxiv.org/abs/2606.08908)
- [SEM-CLIP](https://arxiv.org/html/2502.14884)
- [GenAI applications of VLMs for semiconductor defect classification (SPIE)](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13426/3064772/GenAI-applications-of-vision-language-models-for-semiconductor-defect-classification/10.1117/12.3064772.short)
- [SemiKong](https://arxiv.org/abs/2411.13802), [ChipNeMo](https://arxiv.org/abs/2311.00176)
- [LNG 탱크 결함 검사 VLM](https://link.springer.com/article/10.1007/s00170-026-17818-y)
- [NonomiyaIzumi/qwen3-8b-defect-agent-lora](https://huggingface.co/NonomiyaIzumi/qwen3-8b-defect-agent-lora)
- [Supercharge your OCR Pipelines with Open Models (Hugging Face)](https://huggingface.co/blog/ocr-open-models)
- [JackChew/Qwen2-VL-2B-OCR](https://huggingface.co/JackChew/Qwen2-VL-2B-OCR)
- [UI-TARS Desktop 정리](https://themenonlab.blog/blog/ui-tars-desktop-open-source-gui-agent), [Mobile-Agent-v3 (GUI-Owl)](https://arxiv.org/pdf/2508.15144)
- [zaid646/multimodal-vision-agent-lora](https://huggingface.co/zaid646/multimodal-vision-agent-lora)
- [qwen-vla-libero-lora](https://github.com/kugelblytz/qwen-vla-libero-lora)

## 관련 문서

- [05. 반도체 이미지 인식과 장비 자동화](./05-semiconductor-vlm-automation.md)
- [02. Qwen3.8-27B 파인튜닝 가능성](./02-qwen38-27b-feasibility.md)
- [목차](./README.md)
