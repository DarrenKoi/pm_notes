---
tags: [vlm, semiconductor, defect-inspection, gui-agent, automation, lora]
level: intermediate
last_updated: 2026-12-13
---

# 반도체 이미지 인식과 장비 자동화

> 작은 비전 언어 모델(VLM)의 결함 판독과 설명은 공개 실험에서 개선됐다. 정밀 계측은 전용 알고리즘을 기준으로 삼고, 장비 화면은 읽기 전용 과제부터 검증한다.

## CD-SEM에서 판단을 나누는 기준

| 시점 | 사용할 증거 | 자동화할 출력 | 사람이 확인할 것 |
|---|---|---|---|
| 레시피 등록 전 | 새 조건, 대상 장비의 과거 정지 편차 | 유사 정상 이력과 다른 항목 표시 | 패턴과 배율이 비교 가능한가 |
| Addressing 직후 | 저배율 원본, 템플릿, 검출 좌표와 점수 | 기준 패턴 누락, 중복 후보를 검토함으로 분류 | 잘못된 위치를 정상으로 통과시켰는가 |
| 자동 초점(AF) 직후 | 순서가 있는 프레임, 소요 시간 | 프레임 간 이동과 선명도 변화 표시 | 초점 저하와 영상 이동이 함께 발생했는가 |
| 복구 후 | 변경 전후 조건과 재계측 결과 | 사건별 근거와 조치 이력 연결 | 같은 지점을 의도대로 측정했는가 |

[특허의 데이터 출처](./12-cd-sem-patents.md)를 확인한 뒤 [분류 실험](./11-sem-classifier.md)에서 로그만 쓸 때 놓친 사건을 이미지로 구제할 수 있는지 센다. 예컨대 반복 패턴에서는 점수가 높아도 옆 셀을 찾을 수 있다. 이때는 검출 위치와 설계 좌표를 함께 대조한다.

> [!info] 확인 수준 (2026-12-09)
> 2026년 하반기 사례를 중심으로 논문 본문, 학회 발표 초록, 모델 카드, 기업 발표를 직접 확인했다. 검색 결과에서만 읽을 수 있었던 자료와 2차 보도는 표에 표시했다. 실험 수치는 저자 또는 배포자 보고값이다. 학습, 추론, 실제 설비 동작은 검증하지 않았다.

## Why: 이 영역에서 파인튜닝이 맞는 이유

- 범용 VLM의 주사전자현미경(SEM) 이미지 판독은 도메인 학습 전후 차이가 크다. 기성 모델과 입력 해상도, 정상 참조 이미지로 기준선을 잡은 뒤 자주 틀리는 유형을 학습 후보로 삼는다.
- 반출 제한이 있는 이미지와 화면은 허용된 환경에서 처리해야 한다. 작은 공개 가중치 모델로 사내 추론과 학습 비용을 비교할 수 있다.
- 분류 결과와 조치 이력은 학습 후보 데이터다. 이미지와 이력의 연결 여부, 판정 기준 일관성, 드문 결함의 표본 수를 먼저 확인한다.

## What: 과제별 실효성

### 이미지 인식

| 과제 | VLM 파인튜닝 적합도 | 설명 |
|---|---|---|
| 결함 유형 분류만 | 낮음 | 2026년 8월 ViT-Tiny 논문 표 5에서 WM-38K의 macro F1 0.984 ± 0.003, 정확도 0.984 ± 0.002 (5회). 전용 분류 기준선 |
| 결함 분류 + 자연어 설명 + 원인 후보 | 높음 | WaferSAGE(2026년 4월)의 Qwen3-VL-4B는 웨이퍼 맵 질의응답에서 LLM 채점 6.484(지도 파인튜닝, SFT), 6.493(후속 강화학습). Gemini-3-Flash는 7.149 |
| 소량 샘플로 새 결함 유형 대응 | 중간에서 높음 | SEM-CLIP은 BSL 데이터 1-shot에서 이미지 AUROC 98.0%, 픽셀 AUROC 96.7%, F1-max 69.6%. 생성형 설명과 별도로 비교할 탐지 기준선 |
| 실제 SEM 결함 탐지와 설명 | 중간에서 높음 | POSTECH과 삼성전자 OASIS(BMVC 2026). 공개 SEM 데이터에 합성 결함과 지시 데이터를 더해 0.5B VLM을 추가 학습 (삼성전자 팹 데이터가 아니다). 실제 이미지의 탐지 F1 18.1에서 75.2. 실제 결함은 116장뿐이고, 탐지만 보면 시각 인코더에 작은 분류기를 붙인 쪽이 VLM의 답보다 높았다 ([10 문서](./10-sem-visual-instruction-tuning.md)) |
| 결함 위치 표시 (bounding box) | 중간 | 리소그래피 결함 Qwen3-VL LoRA(2026년 6월). 단순 패턴에서 2단계 교정으로 mAP@0.5 0.554에서 0.597, pinch AP 0.670에서 0.661. 노광 후 인쇄 배선 기판(PWB) 이미지는 정성 예시 |
| 복합 결함의 연쇄 진단 | 중간 | Nanya와 국립칭화대 SEMICON West 발표(2026년 10월). 7B의 이상 여부, 유형, 위치 동시 정답률 0.7%(제로샷)에서 30.3%(학습 후). 구조화 단계에서 CNN과 답변 조회 기준선이 VLM보다 우세 (발표 초록) |
| 계측값 산출 (CD 등 수치) | 낮음 | Hitachi High-Tech와 Fractilia가 CD-SEM과 전용 계측 소프트웨어 결합을 발표(2026년 12월). NIST는 물리 기반 SEM 계측과 검출 한계 검증 과제를 공개(2026년 9월) |
| 계측 이미지 품질 판정, 측정 실패 원인 분류 | 미검증 | 결함 SEM 판독 결과와 별도 과제. CD-SEM 측정 실패 원인 분류의 공개 VLM 성능은 미확인. 가까운 근거는 전용 모델(SK하이닉스와 POSTECH의 MT-former)과 레시피, 장치 로그로 오류 원인을 추정하는 장비사 특허 쪽에 있다 ([07 문서](./07-usecase-evaluation.md)의 (가)) |
| 장비 매뉴얼, 도면, 표 읽기 | 기성 모델부터 평가 | 문자 인식(OCR), 표 구조 추출, 도면 기호와 연결 관계를 따로 평가. ChipLayoutBench(EMNLP 2026)에서 레이아웃 이미지와 텍스트를 함께 넣어도 텍스트 단독 대비 점수가 내려가는 경우가 있었다 |

핵심 구분: 숫자와 클래스 하나를 내는 일은 전용 모델, 여러 과제를 말로 묶어 설명하는 일은 VLM.

결함의 존재, 유형, 위치, 설명을 각각 채점한다. 원인 후보는 영상에서 읽은 특징과 문헌에서 찾은 근거를 함께 남겨 엔지니어가 검토한다.

SEMICON West 발표의 편향된 평가셋에서는 모든 웨이퍼를 불량으로 표시해도 정확도가 97.3%였다. 정상 오경보와 불량 미검출을 함께 보면 이 기준선의 문제를 확인할 수 있다.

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
| 인터페이스 기반 | 장비 통신 인터페이스나 승인된 API로 상태 조회 및 명령 실행 | 도구 선택과 인자 정확도에 따라 검토 | 조회와 제어 권한에 따라 다름 |
| 화면 기반 (GUI 에이전트) | 장비 소프트웨어 화면에서 값이나 요소 위치를 읽고 조작을 제안 | 기성 OCR과 GUI 모델을 평가한 뒤 결정 | 오인식, 잘못된 입력, 화면 변경 |
| 판단 보조 | 로그, 알람, 이미지를 읽고 조치 후보를 사람에게 제시 | 정형 추출이나 분류 오류가 반복될 때 검토 | 잘못된 후보, 누락된 근거 |

| 공개 사례 | 확인 범위 |
|---|---|
| Qwen-UI-Agent 기술 보고서 (2026년 7월) | 고해상도 UI 요소 찾기(ScreenSpot-Pro)에서 4B 67.8%, 27B 76.6% (확대 없음, 표 8) |
| GUI-Owl-1.5-4B-Instruct 모델 카드 (2026년 2월) | 일반 데스크톱의 작업 완료율은 OSWorld-Verified 48.2%, Windows Agent Arena 29.4% |
| Harness Tax for GUI Agents (2026년 11월) | Qwen3.8-27B 지도 파인튜닝 후 OSWorld 55개 과제, 실행 설정 126개에서 평균 63.19에서 68.30. 95개 설정에서 개선 (표 5와 부록 A.4) |
| Schall, 산업 공정 제어 연구 (2026년 6월) | 인간-기계 인터페이스(HMI) 캡처에서 감시 제어 및 데이터 수집(SCADA) 상태를 추출하는 구성에 Qwen2.5-VL-3B-Instruct 사용. 핵심 정량 실험은 합성 시나리오 5개의 구조화 데이터와 조치 제안 평가 |
| LabOSBench (2026년 6월) | 과학 장비 화면 시뮬레이터 8종(SEM, TEM, FIB 포함)에서 전체 작업 성공률 평균 26.3% ([07 문서](./07-usecase-evaluation.md)의 (다)) |
| OSWorld-Human (2025년 6월) | 사람이 30초 안에 끝낼 작업에 컴퓨터 사용 에이전트가 12분. 지연의 대부분은 요소 위치 찾기가 아니라 계획 호출 ([07 문서](./07-usecase-evaluation.md)의 (다)) |

요소 위치 정확도, 화면 필드 추출 정확도, 작업 전체 완료율은 별도 지표다. 속도도 별도 지표다. 위치를 더 정확히 찾아도 전체 작업 시간이 줄지 않을 수 있다. 공개 자료에서 반도체 장비 화면의 파인튜닝 전후 성능과 실제 제어 성공률은 확인하지 못했다.

| 단계 | 범위 | 장비 영향 |
|---|---|---|
| 1 | 화면 읽기: 캡처에서 상태, 값, 알람을 정형으로 추출 | 없음 |
| 2 | 다음 조작 제안: 사람이 판단해 직접 조작 | 사람의 조작에 따름 |
| 3 | 오프라인 환경(시뮬레이터, 레시피 편집기)에서 자동 조작 | 없음 |
| 4 | 실제 장비에서 사람 승인 후 한 단계씩 실행 | 있음. 승인, 기록, 중단 수단 필수 |

화면 읽기부터 레시피 설정 확인과 값 대조에 적용한다. 조작 제안까지 평가하려면 화면과 정답 값에 더해 현재 상태, 허용된 조작, 제안 보류 조건이 필요하다.

### 업계 동향

| 공개 사례 | 확인 범위 |
|---|---|
| TrendForce (2026년 8월 13일, 2차 보도) | 디일렉을 인용해 SK하이닉스가 청주 후공정 라인에 AI 에이전트를 단계적으로 투입 중이라고 보도. 조선비즈를 인용해 삼성전자가 Claude Code 도입 후 한 달 넘게 걸릴 것으로 예상한 고객 맞춤형 시스템 온 칩(SoC) 검증을 이틀에 마친 사례를 소개 |
| 삼성전자 GTC 발표 (2026년 3월) | 제조실행시스템(MES)과 연계한 팹 디지털 트윈과 생산 시나리오 사전 검증 시연. 장비 GUI 모델 학습 방법과 성능 미공개 |
| Applied Materials AIx 투자자 자료 (2026년 10월) | 장비 센서 데이터 기반 서비스로 양산 결함 분석(Defect Expert System)과 예지 보전 소개. LLM 파인튜닝 여부와 평가값 미공개 |
| ASML과 Mistral AI (2026년 6월 공개) | 광학 근접 보정(OPC) 레시피의 생성형 AI 기능을 고객과 초기 검증. 별도 장비 진단 파일럿에서 오류 로그와 서비스 이력 활용. 모델 학습 방식 미공개 |
| FAB-Bench (2026년 5월) | 반도체 공개 문헌(학회 논문, 특허, SEMI 표준)으로 만든 RAG 평가 문항 200개. 검색 지표와 임베딩, 파인튜닝 모델 비교는 없음 ([09 문서](./09-reader-questions.md)의 질문 6) |
| 아주대 산화물 반도체 공정 레시피 연구 (2026년 8월) | 문헌 RAG와 다중 에이전트로 박막 트랜지스터(TFT) 공정 후보 생성. 학위논문 초록에서 LLM 채점 확인. 파인튜닝 여부와 상세 수치 미확인 |
| IFAC 제조 문서 연구 (2026년) | 스키마 제약 프롬프트와 두 단계 추출로 공정 파라미터, 고장 모드 등의 관계를 구조화. 프롬프트 기반 사례 |
| 물리 구조를 반영한 그래프 신경망(GNN) 기반 FDC (2026년 9월) | 센서 데이터 기반 합격 및 불합격 예측. 최근 20%를 시간순 테스트셋으로 분리. 검색 결과에 노출된 출판사 초록만 확인 |
| When LLMs Sit Above Diagnostic Tools (2026년 10월 개정) | 반도체 장비를 포함한 5개 진단 데이터셋에서 잘못된 외부 진단이 LLM의 원래 정답을 뒤집은 사례 확인. 전문 진단 도구의 단독 성능과 비교할 근거 |

레시피 생성과 센서 기반 고장 탐지 및 분류(FDC)에 LLM을 파인튜닝해 양산 효과를 공개한 사례는 확인하지 못했다.

## How: 개념 검증 설계

### 이미지 VLM

| 항목 | 권장 |
|---|---|
| 모델 | Qwen 계열 VLM 4B에서 8B로 시작. SEM 탐지는 OASIS의 0.5B급 결과도 후보 선정 근거로 활용 |
| 방식 | 저랭크 적응(LoRA)부터 비교. WaferSAGE는 시각과 언어 층에 LoRA(r=16, alpha=16)를 적용. 메모리가 제약이면 양자화 LoRA(QLoRA)를 별도 검증 |
| 데이터 | 유형별 수십에서 수백 장으로 시작. 이미지, 질문, 답(유형, 근거, 위치 설명) 형식 |
| 답 작성 | 기존 분류 라벨 + 엔지니어가 쓴 판정 기준을 teacher 모델(27B)로 문장화, 표본을 사람이 검수 |
| 기준선 | (가) 파인튜닝 전 같은 VLM, (나) 기존 전용 분류 모델 |
| 평가 | 정상 오경보, 불량 미검출, 유형별 재현율, 판정과 위치의 동시 정답률, 설명의 근거 일치율. 학습과 평가의 로트(lot), 제품을 분리하고 반복 학습 간 편차 확인 |
| 통과 기준 | 정상 오경보와 불량 미검출이 사전에 정한 상한 이내이며, 설명의 근거 일치율이 하한 이상. 전용 모델의 같은 평가셋 결과와 비교 |

주의:

- 평가 누출. 같은 웨이퍼, 같은 lot의 이미지가 학습과 평가에 나뉘어 들어가면 점수가 부풀려진다
- 유형 불균형. 드문 결함이 가장 중요한데 데이터가 가장 적다. 유형별 재현율을 따로 본다
- 설명 환각. VLM은 이미지에 없는 특징을 그럴듯하게 쓴다. 설명에 쓸 수 있는 특징 어휘를 제한하고 근거 영역을 같이 내게 한다
- 장비, 조건 변화. 배율, 장비 기종이 바뀌면 성능이 떨어진다. 조건별 평가를 둔다

### 화면 읽기

| 항목 | 권장 |
|---|---|
| 모델 | 기성 OCR과 화면별 필드 추출을 기준선으로 측정한 뒤 GUI 전용 또는 범용 VLM 비교 |
| 데이터 | 화면 캡처와 같은 시점의 기준값(로그, 데이터베이스) 쌍. 시점이 어긋난 샘플은 검수 |
| 평가 | 필드별 정확 일치율, 값과 단위의 동시 일치율, 미판독 및 오인식률. 해상도와 화면 버전별 분리 |
| 범위 | 읽기 전용. 오프라인 조작 평가에서는 모델 버전과 입력 해상도, 화면 이력, 실행 설정을 함께 기록 |

## References

- [WaferSAGE 본문, 표 1, 표 3, 부록 C.1](https://arxiv.org/html/2604.27629v4)
- [리소그래피 결함 검출과 2단계 교정, 표 1](https://arxiv.org/html/2606.08908v1)
- [SEM-CLIP](https://arxiv.org/html/2502.14884)
- [ViT-Tiny 웨이퍼 맵 분류, Scientific Reports 게재본 PDF 표 5](https://www.nature.com/articles/s41598-026-63752-0_reference.pdf#page=2)
- [OASIS, BMVC 2026 논문 표 2와 표 4](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01086.pdf)
- [OASIS, POSTECH 연구 소개](https://cse.postech.ac.kr/csepostech/research/latest-research.do?articleNo=49087&mode=view)
- [복합 결함 연쇄 진단, SEMICON West 2026 발표 초록](https://semiconwest2026.eventscribe.net/fsPopup.asp?PresentationID=1878472&mode=presInfo)
- [Hitachi High-Tech와 Fractilia의 CD-SEM 자동 계측 협력 발표](https://www.hitachi-hightech.com/global/en/news/nr20261203.html)
- [NIST, 물리 기반 SEM 계측 연구](https://www.nist.gov/programs-projects/overlay-metrology-using-physics-and-ai-based-scanning-electron-microscopy)
- [ChipLayoutBench, EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1569/)
- [Qwen-UI-Agent 기술 보고서 표 8](https://arxiv.org/html/2607.28227)
- [GUI-Owl-1.5-4B-Instruct 모델 카드](https://huggingface.co/mPLUG/GUI-Owl-1.5-4B-Instruct)
- [Harness Tax for GUI Agents, 표 5와 부록 A.4](https://arxiv.org/html/2611.36377v1)
- [산업 HMI와 SCADA 상태 추출, Schall 논문 4.3절](https://link.springer.com/article/10.1007/s43684-026-00136-1)
- [TrendForce, SK하이닉스 후공정 AI 에이전트와 삼성전자 SoC 검증 (2차 보도)](https://www.trendforce.com/news/2026/08/13/news-ai-agents-enter-chipmaking-sk-hynix-tests-back-end-deployment-samsung-cuts-soc-verification-to-2-days/)
- [삼성전자, GTC 2026 제조 디지털 트윈 발표](https://semiconductor.samsung.com/news-events/tech-blog/samsung-showcases-agentic-ai-driven-semiconductor-engineering-innovation-at-nvidia-gtc-2026/)
- [Applied Materials, AIx 투자자 자료](https://ir.appliedmaterials.com/static-files/2e2e3831-97bb-439c-a469-14b855b6d4f0#page=64), [발표 일정](https://ir.appliedmaterials.com/events/event-details/investor-breakfast-presentation/)
- [ASML, Mistral AI와의 OPC 레시피 및 장비 진단 사례](https://www.asml.com/en/company/stories/2026/machines-behind-machines)
- [FAB-Bench 공정 문서 RAG 평가](https://arxiv.org/abs/2605.26476)
- [아주대, LLM 에이전트 기반 공정 레시피 생성 석사학위논문 초록](https://dcoll.ajou.ac.kr/dcollection/srch/srchDetail/000000036266?ajax=false&insCode=241038&mode=item&navigationSize=10&pageNum=24&pageSize=10&query=%28+%2A%3A%2A+%29&rows=10&searchTotalCount=0&searthTotalPage=0&sortDir=desc&sortField=id&start=0&treePageNum=1)
- [IFAC 제조 문서 고장 지식 추출](https://skoge.folk.ntnu.no/prost/proceedings/ifac2026_IFACWC26_preprints/files/3882.pdf)
- [반도체 공정 FDC의 그래프 신경망 평가](https://www.sciencedirect.com/science/article/pii/S2772508126000505)
- [전문 진단 도구와 LLM 결합 평가](https://arxiv.org/html/2610.05031v2)

## 관련 문서

- [03. Hugging Face와 논문 공개 사례](./03-public-cases.md)
- [06. 프로젝트 후보와 진행 순서](./06-project-plan.md)
- [목차](./README.md)
