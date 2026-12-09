---
tags: [my-task, arc-tf, executive-summary, auto-recipe-creation]
category_major: "업무 기획·산출물"
category_middle: "ARC TF (Auto Recipe Creation)"
category_minor: "최고 임원 요약"
note_kind: "요약 보고"
classified_on: "2026-11-08"
last_updated: 2026-12-08
status: 초안, 2026-12 최종 승인 보고용
---

# Auto Recipe Creation TF: 한 장 요약

> 2026년 장비군별 ARC 추진에서 얻은 Lesson Learned를 바탕으로 공통 플랫폼을 만들어, 숙련 엔지니어의 레시피 셋업 노하우를 지식 자산으로 남기고 2029년 1차 장비군 의뢰 Recipe의 ARC 적용 비율 90% 이상을 목표로 합니다.

## 2026 ARC 추진 현황

| 장비군 | 추진 현황 |
|---|---|
| CD | **Align Fail 자동 대응 Agent** 개발 진행 (Recipe Tuning 연계), 현재 Offline 테스트 중. 소형 VLM 기반 장비 컨트롤(Computer-use) 기능 구현 |
| Thickness | **MI 장비군 중 자동화 완성도 가장 높음**: 의뢰부터 Recipe 생성까지 ARC Pipeline 진행. DL 기반 Align Fail 대응 Offline 테스트 중 |
| Inspection | **DRB(Design Recipe Builder)** Tuning 방식으로 ARC 진행 중 (NAND Tech 1개 대상). DRB Tuning에 Rule 기반 Computer-use 사용. Recipe Setup AI 활용 DB 구축 완료 (RAG, 마이다스) |

**Lesson Learned**

1. 단일 기술만으로 ARC 구현 어려움 (정밀 좌표 클릭, 셋업 절차, 결과 판단, 화면 조작마다 적합한 기술 상이)
2. Rule 기반 자동화, 컴퓨터 비전(CV), ML/DL과 생성형 AI 모델의 역할 분담(하이브리드 방식)으로 단계별 자동화 연결
3. 엔지니어의 노하우인 Recipe 작업 방식을 지식 자산화 (DB)해야 생성형 AI 모델이 활용 가능

## 핵심 개발 방향

Computer Use 기반 RAG Workflow 순환 플랫폼입니다.

| 단계 | 내용 |
|---|---|
| ① 녹화 추출, 라벨링 | 녹화 DB에서 작업 내용 추출, 현업 엔지니어가 라벨링 |
| ② RAG 저장 | Recipe 셋업 지식 DB에 절차, 노하우, 결정 지점 저장 |
| ③ Workflow 생성, 실행 | RAG로 Workflow 초안 생성, 승인 버전만 Agent가 Computer Use로 실행 |
| ④ 준수 확인, 수정 | Workflow 준수 확인, 틀리면 엔지니어가 개입, 수정. 수정 내용은 ②에 다시 저장해 다음 Workflow에 반영 |

- **공통 플랫폼 팀 역할**: 녹화 내용을 추출해 Workflow로 변환 (지식 자산화), RAG DB 구축, Computer Use 실행 엔진 개발, 최적화 소형 모델 발굴 및 운영
- **현업 엔지니어 역할**: 추출 내용 라벨링, Workflow 검토와 승인, 실행 중 개입과 수정, 실전 사용 후 개발자에게 피드백, 외부에서 Recipe를 편집할 수 있는 도구 제작
- **플랫폼의 역할**: 2027 지식 자산화(작업 녹화, Workflow 구축) → 2028 보조(반복 입력 대행) → 2029 자율(Agent가 셋업 진행)

## TF 구성

기반기술센터 AI/DT TF 담당 아래 ARC TF Champion이 총괄하며, 공통 플랫폼 팀과 R&D DMI 장비군 담당 엔지니어가 협업합니다.

| 구분 | 구성 | 2027 목표 |
|---|---|---|
| 공통 플랫폼 개발 | 3명: 백엔드 2, 프론트엔드 1. 기반기술전략 AX 파트 | 플랫폼 설계, 베타 배포 (6월) |
| R&D DMI 장비군 담당: CD-SEM (1차) | 2명 | 9월: Align Fail 자동 대응 Agent 투입 (R3 CD-SEM 전체, 현 26대) |
| R&D DMI 장비군 담당: Thickness (1차) | 2명 | 9월: Film 10 layer 이하 의뢰건 90% 이상 자동화 |
| R&D DMI 장비군 담당: Inspection (1차) | 2명 | 9월: BF ARC 파이프라인 구축과 Recipe 최적화에 ARC 적용 |
| R&D DMI 장비군 담당: 다른 MI 장비군 (2차) | 장비군마다 2명 | 인터뷰, Workflow 조사 후 7월 본격 참여 |

- 운영: 매주 미팅(개발 노하우 공유, 진행사항 체크), 월간 AI/DT TF장 보고, 분기 부문장 보고

## 개발 로드맵

| 시기 | 주요 내용 | 목표 |
|---|---|---|
| 2027 상반기 | 1차 장비군(CD-SEM, Thickness, Inspection) 평가와 Pilot 운영, 엔지니어 Recipe 작업 녹화 DB 구축 | 플랫폼 베타 배포 (6월) |
| 2027 하반기 | 2차 장비군(다른 MI 장비군) Weekly 미팅 합류, workflow 구현 및 자동화 테스트 | 1차 장비군 목표 달성 (9월), 단위 작업 Agent 수행 성공 비율 ⟨X⟩% |
| 2028 | 보조: 엔지니어 앞에서 반복 입력 대행 | 자동화 비율(Agent 개입 범위) 확대, 엔지니어의 다른 업무 병행 (목표값 2027-07 확정) |
| 2029 | 자율: Agent가 셋업 진행 (특이 사항과 위험 때만 엔지니어 개입) | 1차 장비군 의뢰 Recipe ARC 적용 비율 90% 이상 |

- 확장성: 화면만으로 조작(API 불필요)하고 장비별 코드 없이 장비군을 추가하는 구조로 설계. 2차 장비군 합류 결과(2027-12 확인)로 검증한 뒤 공정 장비, SmartFactory 운영 확장 검토
- 측정: ARC 적용 비율 = ARC 적용 Recipe 수 / 의뢰 Recipe 수 (장비군별 대상 Recipe 기준, 재작업 기준 충족 건만 집계)

## 요청 사항

- **ARC TF 구성(조직도) 승인** (2027-01~12, 1차와 2차 명단 함께 지정)
- 필요 자원: HCP 환경 및 자원, 녹화 스토리지 (2027-01 전)

## 관련 문서

- [TF 구성 기획안](./01-tf-proposal.md)
- [문제 정의](./00-problem-statement.md)
