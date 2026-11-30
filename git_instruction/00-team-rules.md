---
tags: [git, gitlab, team-rules]
last_updated: 2026-11-30
note_kind: "팀 규칙 초안"
---

# 팀 Git 규칙

> 브랜치, 커밋, MR을 팀이 같은 방식으로 쓰기 위한 최소 규칙. 비개발자가 많은 조직이므로 널리 쓰이는 관례를 그대로 따름.

## 왜 필요한가

- 사람마다 브랜치 이름과 커밋 메시지가 다르면 이력에서 작업을 찾기 어려움
- master에 직접 push 하면 리뷰 없이 변경이 들어가고, 문제가 생겼을 때 원인 추적이 어려움
- 규칙 대부분은 GitLab 설정(보호 브랜치, Merge checks, 승인 규칙)으로 강제할 수 있음

## 1. 브랜치

- 기본 브랜치 이름은 main, master 혼용. 사내는 주로 master라서 이 문서도 master 기준
- master는 보호 브랜치. 직접 push 금지, MR로만 반영
- 작업 브랜치는 master에서 만들고, merge 후 삭제
- 이름은 `접두어/짧은-설명` (소문자, 하이픈)

| 접두어 | 쓰는 경우 | 예 |
|---|---|---|
| `feature/` | 새 기능, 새 분석 | `feature/sem-image-upload` |
| `fix/` | 버그, 잘못된 값 수정 | `fix/chart-axis-unit` |
| `docs/` | 문서만 변경 | `docs/install-guide` |

이슈 번호는 넣지 않아도 됨. 이슈 화면의 Create branch로 만들면 GitLab이 붙이는 `42-제목` 형식도 허용

## 2. 커밋

- 한 커밋에 한 가지 변경
- 제목은 무엇을 했는지 한 줄, 50자 안쪽, 마침표 없음
- 이유가 필요하면 한 줄 띄우고 본문에 작성
- 관련 이슈는 `#번호`로 언급
- 비밀번호, 토큰, 원본 데이터는 커밋 금지 (`.gitignore`에 등록)
- 제목은 한국어 자유 문장. `feat:`, `fix:` 같은 접두어는 쓰지 않아도 됨

## 3. Merge Request

- 설명에는 무엇을, 왜, 확인 방법 세 가지
- 이슈를 닫는 MR은 설명 끝에 `Closes #번호`
- 작업 중이면 제목 앞 `Draft:`
- 한 MR에 한 가지 목적, 변경 400줄 안쪽 권장
- 리뷰 코멘트는 반영 후 Resolve, 모든 스레드 해결 후 merge
- 승인 인원 1명, 작성자 자기 승인 금지
- merge 방식은 GitLab 기본값 Merge commit, Squash 권장 (MR 하나가 squash 커밋과 merge 커밋으로 남음)

## 4. rebase와 force push

- rebase, `commit --amend`, `rebase -i`는 아직 공유하지 않은 내 브랜치에서만
- 올린 브랜치를 다시 쓸 때는 `git push --force-with-lease` (`--force` 금지)
- master, release 브랜치는 force push 금지 (보호 브랜치 설정)

## 5. GitLab 프로젝트 설정 (저장소 담당자)

고급 deck의 "새 프로젝트 설정 점검표" 장과 같은 내용입니다.

1. README로 초기화, 생성 후 `.gitignore` 커밋
2. 멤버와 역할 (팀원 Developer, 담당자 Maintainer)
3. master 보호, force push 금지 (Settings > Repository > Branch rules)
4. Merge method, Squash 기본값
5. Pipelines must succeed, All threads must be resolved
6. 승인 규칙, `.gitlab/CODEOWNERS`
7. MR 설명 양식 `.gitlab/merge_request_templates/Default.md`
8. 라벨, 이슈 보드

## 6. 코딩 에이전트 사용

자세한 내용은 `04-git-with-agents` deck에 있습니다.

- 에이전트 작업은 항상 작업 브랜치나 worktree에서
- 저장소 맨 위 `AGENTS.md`에 Git 규칙 절을 두고 이 문서와 같은 내용으로 유지
- 명령 세 단계

| 단계 | 명령 |
|---|---|
| 자유 실행 | status, diff, log, show, blame, 새 브랜치, 경로 지정 add, 작업 브랜치 commit, stash |
| 확인 후 실행 | push, pull, merge, 내 브랜치 rebase, amend, `git add .`, MR 생성 |
| 사람만 실행 | `push --force`, `reset --hard`, `clean -fd`, `branch -D`, `filter-repo`, master 직접 push, 설정 변경, `--no-verify` |

- 요청에는 범위(브랜치, 경로, 이슈), 커밋 단위, 멈출 지점("보여 줘", "push는 하지 마")을 함께 적음
- MR은 Draft로 만들고 Ready 전환과 merge는 사람이
- 에이전트용 토큰은 사람 토큰과 분리, 최소 권한, 만료일 지정
- 에이전트 참여 표시: 에이전트가 붙이는 `Co-authored-by` 줄은 지우지 않음. MR 라벨 `agent-assisted`는 선택
