---
tags: [system-architecture, system-design, ddia]
level: beginner
last_updated: 2026-12-04
---

# 시스템 디자인 기초 강좌

데이터를 많이 다루는 서비스를 설계할 때 꼭 알아야 하는 기초를 8개 챕터로 정리한 강좌입니다.

## 이 강좌에 대해

- **범위**: Martin Kleppmann의 *Designing Data-Intensive Applications*(DDIA) 1~4장. 시스템 디자인 면접을 준비하며 이 책을 정리한 강의 영상을 출발점으로 삼았고, 영상 설명 중 사실과 다른 부분은 바로잡았습니다
- **대상**: 웹 애플리케이션을 만들어 본 경험은 있지만 DB 내부 구조와 분산 시스템은 처음인 사람
- **목표**: 면접에서 기본 설계도를 그리고, "이게 고장 나면?", "왜 이 DB를 골랐나?" 같은 질문에 근거를 들어 답할 수 있게 되는 것

## 학습 순서

| 장 | 제목 | 핵심 질문 |
|---|---|---|
| 0 | [시스템 디자인이란](./00-overview/README.md) | 시스템 디자인은 결국 무엇을 다루는가 |
| 1 | [신뢰성, 확장성, 유지보수성](./01-reliability-scalability-maintainability/README.md) | 좋은 시스템의 조건은 무엇이고, 시스템은 왜 고장 나는가 |
| 2 | [기본 골격과 확장](./02-basic-architecture-and-scaling/README.md) | 사용자가 늘면 설계도는 어떻게 바뀌는가 |
| 3 | [데이터 모델과 트랜잭션](./03-data-models-and-transactions/README.md) | 관계형과 문서형 중 무엇을 고르고, 동시에 고치면 무엇이 깨지는가 |
| 4 | [저장소 엔진](./04-storage-engines/README.md) | DB는 데이터를 디스크에 어떻게 쓰고 어떻게 빨리 찾는가 |
| 5 | [분석용 저장소와 시계열 DB](./05-analytics-and-time-series/README.md) | 수백만 건을 집계하는 질의는 왜 다른 저장소가 필요한가 |
| 6 | [인코딩과 스키마 진화](./06-encoding-and-evolution/README.md) | 서로 다른 버전과 언어가 데이터를 어떻게 주고받는가 |
| 7 | [복습과 면접 체크리스트](./07-review/README.md) | 배운 것을 면접에서 어떻게 꺼내 쓰는가 |

부록: [용어집](./glossary.md). 용어마다 처음 정의하는 챕터 순서로 정리했습니다.

## 읽는 방법

- 챕터마다 학습 목표, 웹앱 경험에 빗댄 비유, 본문, 흔한 오해, 면접 답변 예시, 확인 질문 순서로 되어 있습니다
- 확인 질문의 정답은 접혀 있습니다. 먼저 스스로 답해 보고 펼쳐 보세요
- 0장부터 순서대로 읽는 것을 권합니다. 뒤 챕터는 앞 챕터의 용어를 따로 설명하지 않고 씁니다

## 휴대폰, 태블릿에서 읽기

강좌 전체(0~7장과 용어집)를 한 페이지로 묶은 읽기용 페이지입니다: [시스템 디자인 기초 강좌 (claude.ai)](https://claude.ai/artifact/UyFiLXrXiq8WmSqaAjt5kr)

## 참고 자료

- Martin Kleppmann, *Designing Data-Intensive Applications*, O'Reilly, 2017 (1~4장)
