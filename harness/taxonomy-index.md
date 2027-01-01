---
tags: [index, taxonomy]
document_type: taxonomy_index
category_major: "에이전트 하네스"
category_middle: "주제 안내"
category_minor: "전체 목차"
note_kind: "목차"
classified_on: "2026-10-05"
---

# 에이전트 하네스 — 대·중·소분류 목차

**대분류: 에이전트 하네스**. 아래 중분류·소분류에서 문서를 선택한다. [기존 읽기 순서](./README.md)도 함께 사용할 수 있다.

> [!tip] 분류를 읽는 방법
> 대분류는 넓은 분야, 중분류는 기술·업무 영역, 소분류는 구체적인 학습·작업 주제다.
> 문서 유형은 학습·실습·기록·양식 등 용도를 나타내며 주제와 별도로 구분한다.
> 파일 경로는 유지했다. 분류 속성은 기술 검증일·업무 승인·실행 완료를 뜻하지 않는다.

## 분류 요약

| 중분류 | 소분류 수 | 문서 수 |
|---|---|---|
| [하네스 설계](#%ED%95%98%EB%84%A4%EC%8A%A4%20%EC%84%A4%EA%B3%84) | 8 | 12 |
| [주제 안내](#%EC%A3%BC%EC%A0%9C%20%EC%95%88%EB%82%B4) | 1 | 1 |
| [문서 관리](#%EB%AC%B8%EC%84%9C%20%EA%B4%80%EB%A6%AC) | 1 | 1 |

## 하네스 설계

### 구조·실행 루프

| 문서 | 유형 |
|---|---|
| [01. 하네스 엔지니어링 핵심 개념](./01-core-concept.md) | 학습 |
| [02. 에이전트 루프 (Agent Loop)](./02-agent-loop.md) | 학습 |

### 컨텍스트·도구

| 문서 | 유형 |
|---|---|
| [03. 컨텍스트 엔지니어링 (Context Engineering)](./03-context-engineering.md) | 학습 |
| [04. 도구 설계 (Tool Design)](./04-tool-design.md) | 학습 |

### 검증·안전

| 문서 | 유형 |
|---|---|
| [05. 검증과 평가 (Verification & Evals)](./05-verification-and-evals.md) | 학습 |
| [06. 가드레일과 권한 (Guardrails & Permissions)](./06-guardrails-and-permissions.md) | 학습 |

### 상태·복구

| 문서 | 유형 |
|---|---|
| [07. 상태와 복구 (State & Recovery)](./07-state-and-recovery.md) | 학습 |

### 관측·비용

| 문서 | 유형 |
|---|---|
| [08. 관측과 비용 (Observability & Cost)](./08-observability-and-cost.md) | 학습 |

### 멀티에이전트

| 문서 | 유형 |
|---|---|
| [09. 멀티 에이전트 (Multi-Agent)](./09-multi-agent.md) | 학습 |

### 운영·도입 판단

| 문서 | 유형 |
|---|---|
| [10. 프로덕션 체크리스트](./10-production-checklist.md) | 학습 |
| [11. 최신 동향과 적용 판단 — 2026-09-12 확인](./11-current-trends.md) | 학습 |

### 적용 조건

| 문서 | 유형 |
|---|---|
| [하네스 노트를 현재 환경에 적용하는 방법](./review-notes.md) | 검토 기록 |

## 주제 안내

### 전체 목차

| 문서 | 유형 |
|---|---|
| [Harness Engineering 학습 노트](./README.md) | 목차 |

## 문서 관리

### 정리·검증 기록

| 문서 | 유형 |
|---|---|
| [harness 정리 기록 — 2026-10-04](./organization-log.md) | 관리 기록 |

## Obsidian에서 찾기

일반 문서의 YAML 속성 `category_major`, `category_middle`, `category_minor`, `note_kind`로 분류를 확인한다. 모두 단일 텍스트 값이다. 기존 tags·aliases·작성일·검토 상태는 유지한다.

검색 패널에서 다음처럼 속성을 조합한다. 대·중·소 값은 위 표의 실제 값을 사용한다.

```text
path:"harness/" [category_major:"에이전트 하네스"]
path:"harness/" [note_kind:"학습"]
```

목차·검토·관리 기록은 학습 문서와 유형을 구분했다. 불변 원문과 작업 지침은 속성을 추가하지 않고 이 목차에서 분류한다. 따라서 속성 검색만으로 원본 보존 문서 전체를 찾을 수는 없다.

분류 대상은 기존 Markdown 14개이며, 그중 원본 보존 0개다. 이 목차 자체는 대상 수에 포함하지 않는다.

분류일: 2026-10-05. 링크·문법과 실제 읽기 화면의 확인 범위는 [분류 검증 기록](./classification-review.md)에 남긴다.
