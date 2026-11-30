---
tags: [git, gitlab, education]
level: beginner
last_updated: 2026-11-30
document_type: learning
note_kind: "목차"
---

# Git 사용법 (GitLab 기반)

> 팀원과 Git 활용법을 공유하기 위한 초급, 중급, 고급 발표 자료, 코딩 에이전트에게 Git을 맡길 때의 기준, 팀 규칙.

## 왜 이 폴더가 있는가

- 팀원마다 Git 숙련도가 달라 브랜치, MR, 충돌 처리 방식이 사람마다 다름
- 사내 GitLab(Premium)의 보호 브랜치, 승인 규칙, CI/CD를 팀 단위로 쓰려면 공통 기준 필요
- 코딩 에이전트가 커밋, push, MR을 대신 하는 일이 늘어 무엇을 맡기고 무엇을 사람이 확인할지 기준 필요
- 명령어 목록보다 그림으로 이해하는 편이 빠르므로 발표 자료는 Bento(HTML) deck으로 작성

## 자료

| 순서 | 자료 | 대상 | 내용 |
|---|---|---|---|
| 0 | [팀 규칙](./00-team-rules.md) | 전원 | 브랜치 이름, 커밋 메시지, MR 규칙, 에이전트 사용 |
| 1 | [초급 deck](./01-git-beginner.bento.html) | Git을 처음 쓰는 사람 | 개념, 설치와 설정(SSH, PAT), 매일 쓰는 흐름, .gitignore, 기초 되돌리기, GitLab 화면, VS Code와 GitHub Desktop |
| 2 | [중급 deck](./02-git-intermediate.bento.html) | 혼자 커밋, push가 익숙한 사람 | 브랜치, Merge Request, 충돌 해결, merge와 squash와 rebase, stash와 log, 이슈 연동, revert와 reset, 태그와 릴리스 |
| 3 | [고급 deck](./03-git-advanced.bento.html) | 저장소 담당자, 리뷰어 | interactive rebase, cherry-pick, bisect, reflog, GitLab CI/CD, pre-commit, LFS, 사고 대응, 권한과 보호 브랜치와 승인 규칙 |
| 4 | [에이전트와 Git deck](./04-git-with-agents.bento.html) | 코딩 에이전트에게 Git을 맡기는 사람 | 명령 허용 기준, AGENTS.md Git 규칙, 상황별 프롬프트, commit과 mr skill, 권한과 안전장치, worktree, 복구 |
| - | [명령어 요약](./cheatsheet.md) | 전원 | 세 과정 명령을 한 장에 |
| - | [사내 배포본 수정 안내](./internal-edit-guide.md) | 배포 담당, 사내 LLM | 사내 값 채우는 절차와 위치 |

## 휴대폰, 태블릿에서 공부하기

claude.ai Artifact로 게시한 읽기 전용 페이지입니다 (비공개, 소유자만 열람). deck 화면, 절 목록, 장별 설명(발표자 노트)을 한 페이지에 담았습니다.

- [Git 초급 학습](https://claude.ai/artifact/9XVzsXCXQ9JiKrn53JhpUU)
- [Git 중급 학습](https://claude.ai/artifact/TCG8DY3CazdsJjrnAY8dmA)
- [Git 고급 학습](https://claude.ai/artifact/3a5PuxmVGHhWcoZoCQrhPr)
- [에이전트와 Git](https://claude.ai/artifact/5CzyBcxkVy6Mx1xHxgM8Vb)

deck을 고친 뒤 다시 게시하려면 `python tools/build_study_pages.py`로 `_study/`를 만들고 각 `index.html`을 같은 Artifact 주소에 게시합니다.

## deck 여는 법

- `.bento.html` 파일을 내려받아 Chrome 또는 Edge로 열면 됨. 인터넷 연결 없이 동작
- 오른쪽 아래 **Slideshow** 버튼으로 발표 화면, 방향키로 이동
- 목차 장의 카드를 누르면 해당 절로 이동
- 장마다 발표자 노트(Speaker notes)에 설명 문장이 들어 있음

## 사내 환경

반영한 것 (2026-11-30 확인)

- 사내 GitLab은 19.5.4 EE, Premium (Ultimate 기능 불가), SSH와 PAT 모두 사용 가능
- glab 1.133.0, 일반 사용자 권한 (관리자 API 403)
- CI는 DT팀이 관리하는 사내 공용 Runner 사용
- 사내망은 GitHub public 저장소만 접근 가능 (pre-commit hook 예시는 public)
- glab(GitLab CLI) 설치 가능
- 팀 규칙은 비개발자가 많은 조직이라 널리 쓰이는 관례를 그대로 따름

아직 `⟨확인⟩`으로 남긴 것

- CI 이미지 레지스트리, 사내 보고 절차, GitLab 버전별 메뉴
- VS Code GitLab 확장 설치 허용 여부, 사내 에이전트의 지침 파일과 skill 폴더 위치
- GitLab 메뉴 이름은 최신 버전(19.x) 기준으로 적고 옛 이름을 괄호에 병기. 사내 버전과 다르면 사내 화면 기준으로 읽음

## 사내 배포본

이 저장소는 공개 저장소라 사내 주소와 사내 값을 넣지 않고 `gitlab.example.com`, `⟨확인⟩`으로 적습니다. 팀에 나눠 줄 때는 사내 값을 넣은 `*_사내용.bento.html` 사본을 만듭니다. 절차, 채울 값, 위치는 [사내 배포본 수정 안내](./internal-edit-guide.md)에 있습니다 (사내 LLM이 그대로 따라 할 수 있게 작성).

```bash
cp tools/internal-values.example.json tools/internal-values.json   # 값 채우기
python tools/build_decks.py                                        # *_사내용 사본 생성
python tools/list_checks.py 01-git-beginner_사내용.bento.html       # 남은 자리 확인
```

## deck 고치는 법

장표 내용은 `tools/deck_*.py`에 적혀 있습니다. 고친 뒤 다시 만들고 검사합니다.

```bash
python tools/build_decks.py                                     # 네 deck 다시 생성
python tools/check_deck.py 01-git-beginner.bento.html /tmp/chk    # Bento validate 결과
python tools/check_deck.py 01-git-beginner.bento.html /tmp/chk 5  # 6번째 장 화면 PNG
```

- 색과 배치는 `tools/bento_kit.py` 한 곳에 있음 (흰 바탕, 검정 글자, 진한 파랑 하나)
- Bento 텍스트는 `b, i, u, s, code`만 남기고 글자 색 지정은 지움. 요약문의 핵심 문구는 밑줄로 강조
- deck 파일을 Bento 편집기에서 직접 고치면 다음 빌드 때 덮어써짐. 고칠 내용은 `deck_*.py`에 반영

## 참고 자료

- [Pro Git (한국어)](https://git-scm.com/book/ko/v2)
- [GitLab Docs: Merge requests](https://docs.gitlab.com/user/project/merge_requests/)
- [GitLab Docs: Protected branches](https://docs.gitlab.com/user/project/repository/branches/protected/)
- [GitLab Docs: CI/CD YAML syntax](https://docs.gitlab.com/ci/yaml/)
- [Bento slides](https://bento.page)
