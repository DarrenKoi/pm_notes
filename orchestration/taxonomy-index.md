---
tags: [index, taxonomy]
document_type: taxonomy_index
category_major: "에이전트 오케스트레이션"
category_middle: "주제 안내"
category_minor: "전체 목차"
note_kind: "목차"
classified_on: "2026-10-05"
---

# 에이전트 오케스트레이션 대·중·소분류 목차

**대분류: 에이전트 오케스트레이션**. 아래 중분류·소분류에서 문서를 선택한다. [기존 읽기 순서](./README.md)도 함께 사용할 수 있다.

> [!tip] 분류를 읽는 방법
> 대분류는 넓은 분야, 중분류는 기술·업무 영역, 소분류는 구체적인 학습·작업 주제다.
> 문서 유형은 학습·실습·기록·양식 등 용도를 나타내며 주제와 별도로 구분한다.
> 파일 경로는 유지했다. 분류 속성은 기술 검증일·업무 승인·실행 완료를 뜻하지 않는다.

## 분류 요약

| 중분류 | 소분류 수 | 문서 수 |
|---|---|---|
| [배경 지식](#%EB%B0%B0%EA%B2%BD%20%EC%A7%80%EC%8B%9D) | 1 | 1 |
| [실행 환경](#%EC%8B%A4%ED%96%89%20%ED%99%98%EA%B2%BD) | 3 | 3 |
| [협업 규율](#%ED%98%91%EC%97%85%20%EA%B7%9C%EC%9C%A8) | 2 | 2 |
| [무인 실행](#%EB%AC%B4%EC%9D%B8%20%EC%8B%A4%ED%96%89) | 2 | 2 |
| [주제 안내](#%EC%A3%BC%EC%A0%9C%20%EC%95%88%EB%82%B4) | 1 | 1 |
| [문서 관리](#%EB%AC%B8%EC%84%9C%20%EA%B4%80%EB%A6%AC) | 1 | 1 |

## 배경 지식

### 에이전틱 코딩 흐름

| 문서 | 유형 |
|---|---|
| [에이전틱 코딩(Agentic Coding): 2026년에 정리된 것들](./agentic-coding.md) | 학습 |

## 실행 환경

### 속도 제한

| 문서 | 유형 |
|---|---|
| [속도 제한 아래에서 오케스트레이션하기 (500K TPM · 50 RPM)](./rate-limits.md) | 학습 |

### 사내 PC 세팅

| 문서 | 유형 |
|---|---|
| [사내 PC 세팅 프롬프트](./office-setup.md) | 템플릿 |

### 버전·적용 조건

| 문서 | 유형 |
|---|---|
| [실행 전에 읽는 검토 보충](./review-notes.md) | 검토 기록 |

## 협업 규율

### 저장소 작업 규칙

| 문서 | 유형 |
|---|---|
| [작업 저장소의 AGENTS.md 에 넣을 것](./agents-md.snippet.md) | 템플릿 |

### 결정 위임

| 문서 | 유형 |
|---|---|
| [결정 정책 (사전 승인)](./decisions.example.md) | 템플릿 |

## 무인 실행

### 야간 스케줄러

| 문서 | 유형 |
|---|---|
| [야간 무인 실행 세팅 프롬프트](./night-setup.md) | 템플릿 |
| [herdr 자동화로 매시간 이어서 하기](./herdr_automations/README.md) | 템플릿 |
| [task.md 만들기](./herdr_automations/task-md.md) | 템플릿 |
| [매시간 프롬프트](./herdr_automations/prompt.md) | 템플릿 |
| [자동화 등록과 스킬](./herdr_automations/automations.md) | 템플릿 |
| [시험과 아침 확인](./herdr_automations/test.md) | 템플릿 |
| [작업 스케줄러로 밤새 이어서 하기](./night_run/README.md) | 템플릿 |
| [매시간 절차 (원샷 프롬프트)](./night_run/prompt.md) | 템플릿 |
| [task.md 만들기](./night_run/task-md.md) | 템플릿 |
| [작업 스케줄러 등록](./night_run/register.md) | 템플릿 |
| [시험과 아침 확인](./night_run/test.md) | 템플릿 |

### 원샷 작업

| 문서 | 유형 |
|---|---|
| [퇴근 원샷 프롬프트](./oneshot.md) | 템플릿 |

## 주제 안내

### 전체 목차

| 문서 | 유형 |
|---|---|
| [Pi 오케스트레이션](./README.md) | 목차 |

## 문서 관리

### 정리·검증 기록

| 문서 | 유형 |
|---|---|
| [orchestration 정리 기록](./organization-log.md) | 관리 기록 |

## Obsidian에서 찾기

일반 문서의 YAML 속성 `category_major`, `category_middle`, `category_minor`, `note_kind`로 분류를 확인한다. 모두 단일 텍스트 값이다. 기존 tags·aliases·작성일·검토 상태는 유지한다.

검색 패널에서 다음처럼 속성을 조합한다. 대·중·소 값은 위 표의 실제 값을 사용한다.

```text
path:"orchestration/" [category_major:"에이전트 오케스트레이션"]
path:"orchestration/" [note_kind:"학습"]
```

목차·검토·관리 기록은 학습 문서와 유형을 구분했다. 불변 원문과 작업 지침은 속성을 추가하지 않고 이 목차에서 분류한다. 따라서 속성 검색만으로 원본 보존 문서 전체를 찾을 수는 없다.

분류 대상은 Markdown 10개다(2026-10-05의 8개 + 2026-10-24 추가 2개). 원본 보존 0개다. 이 목차 자체는 대상 수에 포함하지 않는다.

분류일: 2026-10-05. 링크·문법과 실제 읽기 화면의 확인 범위는 [분류 검증 기록](./classification-review.md)에 남긴다.
