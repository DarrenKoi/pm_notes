---
tags: [huggingface, lora, vlm, qwen, case-study, semiconductor]
level: intermediate
last_updated: 2026-12-09
---

# Hugging Face와 논문 공개 사례

> 2026년 하반기 공개 사례를 중심으로, 작은 언어 모델(sLLM)과 비전-언어 모델(VLM)을 업무 과제에 맞춰 학습시킨 방법과 평가 결과를 모았다.

> [!info] 확인 수준
> 2026-12-09 기준으로 모델 카드, 논문 본문, 공식 발표를 열어 확인했다. 검색 결과에 표시된 초록이나 제목만 확인한 경우에는 표에 표시했다. 수치와 학습 조건은 저자나 배포자 보고값이며, 벤치마크를 재실행하거나 생산 현장 적용을 별도로 검증하지 않았다.

## Why: 사례를 보는 이유

과제를 정할 때는 모델 크기와 함께 어떤 데이터를 쓰고 어떤 오류를 줄였는지 봐야 한다. 같은 모델도 입력 이미지, 출력 형식, 실행 환경이 바뀌면 학습 효과가 달라질 수 있다.

## What: 영역별 사례

### 1. Qwen3.8-27B와 Qwen4 직접 파인튜닝

| 모델, 저장소 | 무엇을 했나 | 결과 |
|---|---|---|
| Hugging Face Harness Adapters (2026-11-20) [1] | Pi, OpenCode, Hermes Agent에서 Qwen3.8-27B의 저랭크 적응(LoRA) 어댑터를 강화학습(RL) | Pi에서 추론 모드 끔. Terminal-Bench 2.1 공통 86문제 통과율 39.5%에서 55.8%, 두 모델이 모두 푼 32문제의 생성 토큰 중앙값 2,900개에서 1,500개. SWE-bench Pro 어려운 51문제는 39.2%에서 64.7% |
| `harness-hub/Qwen3.8-27B-super-adapter` (2026-11) [1] | 세 실행 환경의 어댑터를 LoRA 하나로 병합 | 추론 모드를 켠 채 세 환경과 두 벤치마크 조합의 평균 pass@1이 55.5%에서 63.5%. 업무 자동화 300과제(AutomationBench)에서 병합형 23.7%, 기반 모델 23.0% |
| PixelProof (2026-12-02 논문) [2] | 장면 명세에서 계산한 답을 렌더링된 이미지에서 독립적으로 복원해 합성 정답을 검증. Qwen3.8-27B의 언어 층에만 지도 미세조정(SFT) LoRA 적용 | 생성 규칙 단위로 분리한 합성 평가에서 Qwen3.8-27B 정확도 59.8%에서 70.2%(4개 분할 평균). 논문 v1의 외부 15개 벤치마크는 세 모델 평균 +1.3%p |
| `tkarcheski/talk-to-schematic-mono` [3] | Qwen3.8-27B가 회로도 이미지를 읽고 검토하도록 학습하는 Unsloth 레시피 | 저장소의 학습 절차 확인. 기반 모델과 비교할 정량 평가 미확인 |
| Shimin Zhang의 Blender 실험 (2026-11) [4] | RTX 4090 한 장으로 Qwen3.8-27B를 QLoRA 학습. 상위 모델이 생성한 Blender 스크립트 2,000개 사용 | 별도 테스트 100개에서 오류 없이 실행한 스크립트 42개에서 85개. 실행 여부를 센 결과 |
| Qwen4-35B-A3B Pi 프리뷰 (Hugging Face, 2026-12) [5] | Pi 실행 환경과 `xhigh` 추론 설정에 맞춘 강화학습 LoRA | Terminal-Bench 2.1 공통 84과제의 3회 시도 평균 성공률 79.4%에서 74.6%(차이의 95% 신뢰구간 -12.9에서 +3.6%p). 양쪽이 성공한 70과제의 평균 출력 토큰은 38,300개에서 22,100개 |
| Hugging Face Qwen4 알림 분류 실험 (2026-12-04) [5] | 보안 알림 분류와 근거 인용으로 LoRA 강화학습 | 별도 방어 벤치마크 12과제에서 기반 모델 4개, 50회 업데이트 모델 6개, 100회 업데이트 모델 3개 통과 |
| `rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled` (2026-12) [5] | 커뮤니티 텍스트 LoRA. 추론 예제 12,392개, RTX PRO 6000 96GB 한 장으로 학습 | 배포자 기록상 학습 약 1.2시간. 기반 모델과 성능 비교, 이미지 평가 미실시 |
| `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (2026-12) [5] | 릿지 회귀(Ridge Regression)로 출력층 저랭크 가중치를 계산해 외국어 문자 혼입을 완화한 어댑터 | 배포자 자체 한국어 45문항에서 의도하지 않은 한자 혼입 31건에서 0건. 경사하강법으로 학습한 LoRA와는 별개 |

Qwen 팀은 11월 16일 Qwen4-Max를 발표했고, 12월 4일 Qwen4-35B-A3B 가중치가 Apache 2.0으로 공개됐다. Qwen 모델 카드는 언어부 35B, 활성 3B 외에 n-gram 임베딩 20B와 다중 토큰 예측(MTP) 2B를 별도로 표기한다. 활성 파라미터는 토큰당 계산량을 설명하는 수치다. 학습 메모리는 전체 가중치 저장 방식, 학습 대상 층, 입력 길이도 고려해야 한다. [5]

읽을 점: 27B급 파인튜닝 사례는 지식 주입이 아니라 실행 환경에 맞춘 행동 학습과 특정 출력 생성에 집중되어 있다. 효과는 기반 모델과 설정마다 다르다. Qwen4 프리뷰 어댑터는 통과율이 오르지 않았고 토큰 절감만 남았다 (Qwen3.8 사례와는 추론 설정과 집계 방식이 다름).

코딩 환경에서 얻은 향상은 실행 환경이 바뀌면 작아질 수 있다. 다른 실행 루프를 쓰는 AutomationBench에서 Pi, OpenCode, Hermes 전용 LoRA의 pass@1은 각각 27.0%, 25.3%, 17.7%였고 기반 모델은 23.0%였다. [1]

### 2. 반도체

| 사례 | 내용 | 결과와 한계 |
|---|---|---|
| OASIS (POSTECH, 삼성전자, BMVC 2026) [6] | 실제 정상 주사전자현미경(SEM) 이미지 10,000장과 합성 결함 6,000장으로 시각 지시 학습(Visual Instruction Tuning) | 실제 SEM 평가셋 MIIC의 결함 탐지 F1이 LLaVA-OV 18.1에서 75.2, Anomaly-OV 4.7에서 60.9. 제품과 공정이 다른 경우의 적응도 별도 평가 |
| WaferMapVQA (SEMI ASMC, 2026-05) [7] | WM811K에서 탐지, 분류, 위치, 외형, 원인 분석을 5단계 객관식 시각 질의응답으로 구성. SFT 후 단계별 보상으로 GRPO 학습 | IEEE 검색 결과에 표시된 초록 확인. 질문 정확도, 이미지 단위 정답, 결함 누락과 오경보를 평가. 상세 수치 미확인 |
| WaferSAGE (2026-04, v4 2026-05) [8] | Qwen3-VL-4B의 시각 층과 언어 층에 LoRA(rank 16, alpha 16)를 적용하고, 채점 기준표 기반 강화학습(GSPO)을 추가 | 모델 채점(LLM-as-Judge, 10점 척도)에서 SFT 6.484, GSPO 6.493, Gemini 3 Flash 7.149. v4 평가는 웨이퍼 맵 54장, 질의 324개 |
| `youknowho/qwen3vl-wafer-defect-lora` [8] | WaferSAGE 공개 데이터 15,253건으로 별도 SFT. LoRA(rank 16, alpha 32)를 Qwen3-VL-4B에 병합 | 평가 질문 306개에서 결함 클래스 집합 F1(엄격 별칭)이 23.7에서 58.3. 평가 이미지가 질문과 불일치하면 38.6 |
| Failure-Aware Refinement (국내 연구진, 2026-06-08) [9] | Qwen3-VL에 LoRA를 붙여 리소그래피 결함 수, 종류, 위치 상자를 생성하고 2차 모델로 교정 | 단순 패턴 mAP@0.5 0.554에서 0.597. Pinch AP@0.5는 0.670에서 0.661. 실제 노광한 인쇄 배선 기판(PWB)의 복잡 패턴은 정성 예시 |
| SEM-CLIP (2025) [9] | CLIP 계열로 소량 예제 기반(Few-Shot) SEM 결함 분류와 분할 | BSL 1-shot 이미지 AUROC 98.0%, 픽셀 AUROC 96.7%. 생성형 설명을 평가할 때 탐지 기준선으로 사용 가능 |
| GenAI Applications of VLMs for Semiconductor Defect Classification (SPIE 2025) [9] | 반도체 결함 분류 VLM 발표 | 공개 목차에서 발표 제목 확인. SPIE 원문은 열리지 않아 학습 샘플 수와 성능 미확인 |
| SemiKong (Aitomatic, 2024) [10] | Llama 3 8B와 70B를 식각(Etch) 중심 문서로 도메인 사전학습하고 SFT | 전문가 검토 987문항, 기준표 기반 모델 채점. 6개 지표 합계 70B 22.35에서 24.02, 8B 20.49에서 20.81 |
| ChipNeMo (NVIDIA, 2023) [10] | 칩 설계 도메인 사전학습, SFT, 검색 모델 파인튜닝을 적용 | 엔지니어 챗봇 인간 평가에서 ChipNeMo 13B 도메인 SFT는 5.21, RAG 병행 시 7.40(10점 척도). Llama 2 70B + RAG도 7.40. 여기까지는 논문 v3 기준이다. 최종판 v5의 표 14(70B 모델, 캡션은 7점 척도)에서는 도메인 적응 모델 + RAG 5.26, 범용 Llama 2 70B + RAG 3.86, GPT-4 + RAG 4.52로 도메인 적응 쪽이 높다. EDA 스크립트 생성과 버그 요약은 별도 평가 |

### 3. 산업 결함 검사

| 사례 | 내용 | 결과 |
|---|---|---|
| SF-DST (2026-12) [11] | InternVL3-8B에 주파수 특징과 이상 탐지용 어댑터(A-LoRA)를 추가 | MVTec-AD에서 이미지 AUROC 98.3%, 픽셀 AUROC 97.5%. 같은 구조의 일반 LoRA는 95.5%, 95.7% |
| InspectorGPT (2026-08) [11] | Qwen2.5-VL-7B에서 정상 참조 이미지와 비교하는 설명 모델과 LoRA 분할 모델을 학습해 결합 | MMAD의 7개 시각 질의응답 과제 평균 정확도 72.19%에서 82.38%, 위치 60.35%에서 75.91% |
| LNG 탱크 제조 검사 (2026-04-27) [12] | RTX 4090 24GB 한 장, 이미지 512×512에서 Qwen, Gemma, LLaVA 계열을 QLoRA. 결함 위치와 검사 보고서 JSON 생성 | 테스트 이미지 7,500장에서 Qwen3-VL-8B mAP@50 87.42%, BLEU-4 84.55%. 두 지표와 여러 메타데이터 필드 F1에서 비교 모델 중 최고 |
| 송전 설비 결함 등급 (2026-05) [12] | Qwen3-VL-8B의 언어 층에 LoRA(rank 32, alpha 128) | 3개 과제 정확도 63.06%에서 92.63%, 34.79%에서 85.85%, 30.61%에서 77.04%. 논문의 학습 환경은 가용 VRAM 640GB |
| 철강 표면 결함 (2025-09) [12] | Qwen2.5-VL-3B LoRA로 결함 6종의 설명과 위치 예측 | 정성 비교 예시. 전체 평가셋에서의 향상 폭 미확인 |
| `NonomiyaIzumi/qwen3-8b-defect-agent-lora` [12] | PCB, 금속, 휴대전화 결함 보고서와 질의응답 데이터 1,809건으로 언어 모델 QLoRA. 한국어, 베트남어, 영어 포함 | RTX 3060 12GB 한 장. 모델 카드에 성능 평가 미실시로 명시 |

읽을 점: 제조 검사 사례는 8B 이하 VLM에 LoRA를 붙인 구성이 대부분이다. 24GB GPU 한 장으로 된 사례는 512×512 같은 낮은 해상도 조건이었다.

탐지, 위치, 설명은 각각 평가해야 한다. 2026년 10월 MMAD 연구에서는 일부 도메인 학습 모델이 결함 존재 판정에서 기반 모델보다 낮은 정확도를 보였다. 위치 판정에서는 해당 연구가 비교한 학습 모델 최고 75.5%, 전문가 92.3%였다. [11]

### 4. 문서 OCR과 파싱

| 모델 | 기반 | 특징 |
|---|---|---|
| PaddleOCR-VL-1.8 (2026-12-03) [13] | PP-DocLayoutV4 + 0.9B 인식 VLM | OmniDocBench v1.6 97.44%, MDPBench 91.02%. 페이지 기하 보정과 페이지를 넘는 표 복원 지원 |
| ONTHEIT BizOnAI-OCR (한국 기업) [14] | Qwen3-VL-8B를 한국어 산업 문서로 파인튜닝 | 한국어 산업 PDF 804개(KDoc-OCRBench) 전체 83.0, 표 68.0. 카드에서 비교한 초기 PaddleOCR-VL은 78.4와 57.6. 1.8과 동일 조건 비교 미확인 |
| HyperCLOVA X KETI-HAECHI-32B (2026, 국내 파생 모델) [14] | NAVER HyperCLOVA X SEED Think 32B를 한국 문화유산 인식, 도구 호출 등에 맞춰 학습 | 한글 글꼴 OCR 완전 일치율(Exact Match) 18.36%에서 20.96%, 실외 OCR 33.59%에서 38.87%, 공공문서 OCR 2.47%에서 1.69% |
| dots.ocr, dots.mocr (후속 논문 2026-03) [15] | dots.ocr의 언어부 1.7B, dots.mocr 전체 모델 3B | 원본은 레이아웃과 텍스트를 JSON으로 출력. 후속은 차트와 도해를 SVG로 변환. dots.mocr 카드의 자체 olmOCR-Bench 평가 83.9±0.9 |
| olmOCR 2 (Ai2) [15] | Qwen2.5-VL-7B 파인튜닝, Apache 2.0 | 영어 문서 중심. 공식 저장소의 olmOCR v0.4.0 결과는 olmOCR-Bench 82.4±1.1 |
| Nanonets-OCR2-3B [15] | Qwen2.5-VL-3B-Instruct | Markdown과 HTML 표 출력 |
| `JackChew/Qwen2-VL-2B-OCR` [15] | Qwen2-VL-2B | 급여명세서 공제 항목을 추출한 전후 예시. 카드의 OCRBench 794는 기반 모델 수치 |

읽을 점: 같은 문서 묶음에서 공개 OCR의 문자 오류율, 표 구조, 중요 필드 정답률을 비교한 뒤 반복적으로 틀리는 양식을 학습 대상으로 잡는다. 공개 벤치마크 점수는 언어와 채점 조건이 같을 때 비교한다.

### 5. 화면 조작 (GUI) 에이전트

| 모델, 연구 | 내용 |
|---|---|
| Harness Tax for GUI Agents (2026-11-26) [16] | Qwen3.8-27B를 화면 조작 단계 데이터 약 30만 건으로 SFT. OSWorld 55과제와 실행 설정 126개에서 평균 63.19점에서 68.30점(100점 척도), 95개 설정에서 향상 |
| AGW-35B (AutoGUIWorld, 2026년 하반기) [16] | Qwen3.5-35B-A3B를 합성 화면 조작 단계 79,266건으로 SFT, BF16 가중치 공개. OSWorld 부분 점수 포함 평균 33.0에서 40.8, 361과제 |
| ScaleCUA (2026-07-13) [17] | 검증 가능한 합성 데스크톱 과제로 온라인 강화학습. Qwen3.5-9B 기반 OSWorld SFT 체크포인트와 후속 RL 모델 공개 |
| Qwen-UI-Agent (2026-07) [17] | 27B 기술 보고서 기준 OSWorld-Verified 79.5%, OSWorld-v2 완수율 13.9%, 부분 점수 40.0%. 공개 가중치는 확인하지 못했다 |
| GUI-Owl, GUI-Owl-1.5, OpenCUA [18] | GUI-Owl-7B와 UI-TARS-1.5-7B의 MMBench-GUI-L2 화면 위치 찾기(Grounding) 점수는 80.49와 64.32. 후속 GUI-Owl-1.5-8B-Instruct 모델 카드는 OSWorld-Verified 52.3을 보고 |
| UI-TARS-1.5-7B (ByteDance) [18] | Qwen2.5-VL 계열의 공개 가중치(Apache 2.0). 화면 캡처와 지시로 클릭, 입력 등 동작을 생성 |
| `zaid646/multimodal-vision-agent-lora`, `Vokturz/Loyca-Qwen3-VL-2B-Instruct-OCR` [19] | 전자는 텍스트 모델 Qwen2.5-7B-Instruct에 지시-동작 짝 28건을 학습한 브라우저 동작 어댑터. 후자는 화면 캡처 약 1,100건으로 학습한 Qwen3-VL-2B 화면 OCR 어댑터 |
| Schall 산업 제어 연구 (2026-06) [19] | 감시 제어 및 데이터 수집(SCADA) 상태와 작업 절차를 텍스트로 처리하고, 제안은 운전자 화면(HMI)에 표시하는 구조. 합성 시나리오 5개에서 검증 |

읽을 점: 범용 GUI 점수는 화면 요소 위치 찾기와 전체 작업 완수율을 구분해 읽는다. SCADA 연구는 구조화된 장비 상태를 사용하는 사례다. 반도체 실장비 화면에서 파인튜닝 전후의 클릭과 상태 변경 성공률을 비교한 공개 자료는 확인하지 못했다. [16][17][18][19]

## How: 사례에서 가져올 기준

| 항목 | 공개 사례를 적용하는 방법 |
|---|---|
| 모델 크기 | 2B에서 8B는 OCR과 이미지 검사 기준선으로 둔다. 화면 조작과 추론은 같은 과제에서 27B급과 비교한다 |
| 학습 방식 | LoRA, 양자화 기반 LoRA(QLoRA), 지도 미세조정의 효과를 기반 모델과 같은 입력, 프롬프트, 실행 조건에서 비교한다 |
| 학습 데이터 | 합성 데이터는 생성 규칙이나 원본 이미지가 평가셋과 겹치지 않게 나눈다. 실제 이미지, 미학습 제품, 용도가 다른 문서를 별도로 평가한다 |
| GPU | 24GB 한 장은 LNG 사례의 512×512 QLoRA 조건이다. 후보 모델별로 해상도, 컨텍스트 길이, 배치 크기를 정해 최대 VRAM을 실측한다 |
| 평가 | 탐지, 위치, 설명과 작업 완료를 각각 측정한다. 업무 자동화는 토큰 수와 함께 실패 복구와 완료 상태 확인도 평가한다 |
| 비교 대상 | 파인튜닝 전 모델, 기성 OCR 또는 전용 검출 모델, 필요할 경우 검색 증강 생성(RAG)이나 규칙 기반 실행을 같은 평가셋에 넣는다 |

## References

1. [Hugging Face Harness Adapters 공식 발표](https://huggingface.co/blog/harness-adapters-at-scale), [Pi](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted), [OpenCode](https://huggingface.co/harness-hub/Qwen3.8-27B-opencode-adapted), [Super-adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)
2. [PixelProof 논문 v1](https://arxiv.org/html/2612.04657v1), [Qwen3.8-27B 어댑터 모델 카드](https://huggingface.co/PixelProof/qwen3.8-27b-pixelproof-lora-adapters)
3. [Talk to Schematic 공개 레시피](https://github.com/tkarcheski/talk-to-schematic-mono)
4. [Shimin Zhang의 Blender QLoRA 실험](https://shimin.io/journal/fine-tuning-local-models-for-the-gpu-poor/)
5. [Qwen4-Max 공식 발표](https://qwen.ai/blog?id=qwen4-max), [Qwen4-35B-A3B 공식 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Hugging Face 공개 및 파인튜닝 실험](https://huggingface.co/blog/qwen4), [Qwen4 Pi 프리뷰](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted-xhigh-preview), [텍스트 LoRA 사례](https://huggingface.co/rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled), [Multilingual Fix 모델 카드](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
6. [OASIS BMVC 논문 PDF](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01086.pdf), [POSTECH 연구 소개](https://ai.postech.ac.kr/research/view/id/922)
7. [WaferMapVQA IEEE 초록](https://ieeexplore.ieee.org/abstract/document/11551195)
8. [WaferSAGE 논문 v4](https://arxiv.org/html/2604.27629v4), [별도 SFT 모델 카드](https://huggingface.co/youknowho/qwen3vl-wafer-defect-lora), [WaferSAGE 학습 데이터](https://huggingface.co/datasets/Niraya666/WaferSAGE-Wafermap-VQA-Dataset)
9. [Failure-Aware Refinement 논문](https://arxiv.org/html/2606.08908v1), [SEM-CLIP 논문](https://arxiv.org/html/2502.14884), [SPIE 발표가 수록된 목차](https://www.proceedings.com/content/080/080884webtoc.pdf#page=4)
10. [SemiKong 논문](https://arxiv.org/html/2411.13802v1), [ChipNeMo 논문 v3](https://arxiv.org/html/2311.00176v3), [v5](https://arxiv.org/html/2311.00176v5)
11. [SF-DST 논문](https://arxiv.org/html/2612.01552v1), [InspectorGPT 논문](https://arxiv.org/html/2608.29783v1), [MMAD 도메인 학습 비교 연구](https://arxiv.org/abs/2610.12310)
12. [LNG 탱크 결함 검사 논문](https://link.springer.com/article/10.1007/s00170-026-17818-y), [송전 설비 결함 등급 논문](https://arxiv.org/html/2605.28822v1), [철강 결함 논문](https://aei.ewapub.com/article/view/26796), [결함 보고서 LoRA 모델 카드](https://huggingface.co/NonomiyaIzumi/qwen3-8b-defect-agent-lora)
13. [PaddleOCR 3.8.0 릴리스](https://github.com/PaddlePaddle/PaddleOCR/releases/tag/v3.8.0), [VL-1.8 모델 카드](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)
14. [BizOnAI-OCR 모델 카드](https://huggingface.co/ONTHEIT/BizOnAI-OCR), [KETI-HAECHI-32B 모델 카드](https://huggingface.co/KETI-NLP/HyperCLOVA-X-KETI-HAECHI-32B)
15. [dots.ocr](https://huggingface.co/dots-studio/dots.ocr), [dots.mocr 모델 카드](https://huggingface.co/dots-studio/dots.mocr), [dots.mocr 논문](https://arxiv.org/abs/2603.13032), [olmOCR 2 모델 카드](https://huggingface.co/allenai/olmOCR-2-7B-1025), [Ai2 공식 저장소 평가표](https://github.com/allenai/olmocr), [Nanonets-OCR2-3B](https://huggingface.co/nanonets/Nanonets-OCR2-3B), [JackChew/Qwen2-VL-2B-OCR](https://huggingface.co/JackChew/Qwen2-VL-2B-OCR)
16. [Harness Tax for GUI Agents 논문](https://arxiv.org/html/2611.36377v1), [AutoGUIWorld AGW-35B 모델 카드](https://huggingface.co/YangC777/AGW-35B)
17. [ScaleCUA 논문](https://arxiv.org/html/2607.11185v1), [ScaleCUA 공개 체크포인트 안내](https://github.com/THUDM/SCALE-CUA), [Qwen-UI-Agent 기술 보고서](https://arxiv.org/html/2607.28227v1)
18. [Mobile-Agent-v3 논문](https://arxiv.org/html/2508.15144), [GUI-Owl-1.5-8B-Instruct 모델 카드](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct), [OpenCUA 프로젝트](https://github.com/xlang-ai/OpenCUA), [UI-TARS-1.5-7B 모델 카드](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B)
19. [브라우저 동작 LoRA](https://huggingface.co/zaid646/multimodal-vision-agent-lora), [Loyca 화면 OCR](https://huggingface.co/Vokturz/Loyca-Qwen3-VL-2B-Instruct-OCR), [Schall의 SCADA와 HMI 연구](https://link.springer.com/article/10.1007/s43684-026-00136-1)

## 관련 문서

- [05. 반도체 이미지 인식과 장비 자동화](./05-semiconductor-vlm-automation.md)
- [02. Qwen3.8-27B 파인튜닝 가능성](./02-qwen38-27b-feasibility.md)
- [목차](./README.md)
