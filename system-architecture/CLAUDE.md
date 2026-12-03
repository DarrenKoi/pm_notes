---
tags: [system-architecture, repository-guidance]
last_updated: 2026-12-04
document_type: agent_guidance
---

# 시스템 아키텍처 학습 강좌 - CLAUDE.md

> 이 파일이 `system-architecture/`의 에이전트 지침 원본이고, `AGENTS.md`는 이 파일에 건 심볼릭 링크다.

## 이 폴더

- **목적**: 시스템 디자인 기초 학습 강좌. Martin Kleppmann의 *Designing Data-Intensive Applications*(DDIA) 1~4장 범위를 면접 관점과 함께 정리
- **독자**: 비개발자 출신, 웹 애플리케이션 경력 약 4년. HTTP/REST, 웹앱 구조, SQL 기초는 알고 DB 내부 구조와 분산 시스템은 처음
- **구성**: 챕터마다 하위 폴더 하나와 `README.md` 하나. 강좌 순서는 루트 `README.md`의 링크 순서, 용어의 첫 정의 위치는 `glossary.md`

## 작성 규칙

- **폴더 독립성**: 다른 최상위 폴더를 근거로 쓰거나 링크하지 않는다
- **공개 저장소**: 원본 영상 자막은 `_workspace/`(gitignore)에만 두고 옮겨 적지 않는다. 내용은 다시 써서 설명하고 출처(DDIA, 영상)를 밝힌다
- **언어**: 한국어 기본, 기술 용어는 영어 병기 (예: "정규화(Normalization)"). em dash와 가운데 점을 쓰지 않는다 (나열은 쉼표나 "와/과", 부연은 괄호)
- **frontmatter**: `tags`, `level`, `last_updated`
- **챕터 형식**: 학습 목표, 비유(웹앱 경험), 본문, 흔한 오해, 면접에서 이렇게 말한다, 확인 질문, 다음 챕터 예고
- **그림**: ASCII만 쓴다. `scripts/build_folder_html.py`가 mermaid를 그리지 못한다
- **접는 정답**: `<details><summary>정답 보기</summary>평범한 문장</details>`. 안에 마크다운을 쓰면 HTML에서 서식이 적용되지 않는다
- **용어 경계**: 용어는 `glossary.md`에 적힌 챕터에서 처음 정의한다. 앞 챕터에서 미리 쓰려면 한 줄 설명과 "N장에서 다룸"을 붙인다
- **범위**: DDIA 1~4장. 복제, 파티셔닝, CAP, 합의는 소개 수준에서 멈춘다
- **7장 예외**: 복습 장이라 분량(약 200줄)과 종합 확인 질문 수(10개)가 다른 챕터 형식과 다르다. 앞 챕터를 고치면 7장의 요약 표와 정답도 같이 맞춘다

## 모바일 읽기용 HTML

문서를 새로 쓰거나 크게 고치면 저장소 루트에서 `python scripts/build_folder_html.py system-architecture`로 `reading.html`을 만들고, claude.ai Artifact(비공개)로 게시한다. 링크는 `README.md`의 "휴대폰, 태블릿에서 읽기" 절에 둔다. 빌더는 루트 `README.md`가 링크한 `.md`만 읽으므로, 새 파일은 반드시 루트 README에 링크한다. `reading.html`은 손으로 고치지 않는다.

## 커밋

main에 직접 커밋하고 push한다. 제목은 `docs(system-architecture): 한 일` 형식이다.
