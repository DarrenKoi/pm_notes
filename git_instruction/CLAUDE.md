# CLAUDE.md

> `git_instruction/`은 팀원에게 Git(GitLab 기반) 사용법을 공유하는 자료 폴더입니다. 이 파일이 에이전트 지침 원본이고 `AGENTS.md`는 이 파일에 건 심볼릭 링크입니다.

## 구성

- 발표 자료는 Bento deck 네 개: `01-git-beginner`, `02-git-intermediate`, `03-git-advanced`, `04-git-with-agents` (`.bento.html`)
- deck 내용의 원본은 `tools/deck_*.py`. deck 파일을 직접 고치지 않고 스크립트를 고친 뒤 `python tools/build_decks.py`
- 고친 뒤 `python tools/check_deck.py <deck> <출력폴더>`로 validate 경고 0건 확인, 장 번호를 붙여 PNG로 화면 확인
- 팀 규칙 `00-team-rules.md`, 명령어 요약 `cheatsheet.md`는 deck의 요약 장과 내용을 맞춤

## 작성 규칙

- 문체와 장표 스타일은 `my-task/style-guide.md`와 같은 기준: 목록과 표는 개조식(명사형 종결, 마침표 없음), 서술과 발표자 노트는 ~입니다/~습니다, 질문형 제목 금지, em dash와 가운데 점 금지 (`write_deck`이 검사)
- 색: 흰 바탕, 검정 글자, 진한 파랑(`#0B3C8F`) 하나. 주황은 주의와 `⟨확인⟩`에만
- Bento 텍스트는 `b, i, u, s, code, br`만 남김. 글자 색 지정(`span style`)은 지워지므로 강조는 밑줄과 볼드
- 사내 GitLab은 19.5.4 EE, Premium (승인 규칙, CODEOWNERS, push rules 사용 가능, Secret push protection 등 Ultimate 기능은 불가). SSH와 PAT 모두 사용 가능
- 기본 브랜치는 master로 적음 (main, master 혼용이지만 사내는 주로 master)
- 공개 저장소이므로 사내 주소, 비밀값은 넣지 않음. 주소는 `gitlab.example.com`, 미확정 값은 `⟨확인: 무엇을⟩`
- 사내 값은 `tools/internal-values.json`(gitignore)에만 적고 `python tools/build_decks.py`로 `*_사내용.bento.html`을 만듦. 절차는 `internal-edit-guide.md`
- deck에 `⟨확인⟩` 자리를 새로 넣거나 바꾸면 `python tools/list_checks.py --skeleton`으로 키를 확인해 `tools/internal-values.example.json`과 `internal-edit-guide.md` 표를 같이 고침
- GitLab 메뉴 이름과 위치는 바뀌는 일이 잦으므로 새로 적을 때 공식 문서로 확인
