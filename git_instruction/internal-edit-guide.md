---
tags: [git, gitlab, internal, agent-instructions]
last_updated: 2026-11-30
note_kind: "사내 배포본 수정 안내"
---

# 사내 배포본 수정 안내 (사내 LLM용)

> 공개 저장소의 deck에는 사내 값을 넣지 않고 `gitlab.example.com`과 `⟨확인: ...⟩` 자리로 남겼습니다. 이 문서는 사내 PC의 코딩 에이전트(사내 LLM)가 그 자리를 채운 `*_사내용.bento.html`을 만들 때 따르는 절차입니다.

## 지켜야 할 것

- 사내 값은 `tools/internal-values.json`에만 적음. `tools/deck_*.py`, `README.md` 등 공개 파일에 사내 값을 쓰지 않음
- `internal-values.json`과 `*_사내용.*`는 `.gitignore`로 커밋에서 빠짐. `git add -f`로 강제로 넣지 않음
- 공개 deck(`0N-git-*.bento.html`)은 고치지 않음. 결과물은 `_사내용` 사본뿐
- 모르는 값은 지어내지 않고 빈 값으로 둠 (deck에 `⟨확인⟩`이 그대로 남음)

## 방법 A: 값 파일을 채우고 다시 만들기 (권장)

저장소를 내려받을 수 있을 때 씁니다 (사내망에서 GitHub public 접근 가능).

1. `tools/internal-values.example.json`을 복사해 `tools/internal-values.json`으로 저장
2. 아래 표를 참고해 값을 채움. 키는 바꾸지 않음
3. 다시 만들기: `python tools/build_decks.py` (`_사내용` 사본 4개가 함께 생김)
4. 남은 자리 확인: `python tools/list_checks.py 01-git-beginner_사내용.bento.html` (네 파일 각각). 출력이 비면 다 채워진 것
5. 화면 확인 (선택): `python tools/check_deck.py 01-git-beginner_사내용.bento.html out` 실행 후 경고 0건 확인. Windows에서는 먼저 `set CHROME=C:\Program Files\Google\Chrome\Application\chrome.exe` (Edge는 `msedge.exe` 경로)

값 파일은 다시 빌드해도 그대로 남으므로, deck 내용이 바뀌어도 3번만 다시 하면 됩니다.

## 채울 값

| 키 | 넣을 값 | 쓰이는 곳 |
|---|---|---|
| `gitlab.example.com` | 사내 GitLab 주소 (도메인만, `https://` 없이) | 모든 deck의 저장소 주소, SSH 확인 명령, glab 로그인 |
| `⟨확인: 사내 확장 설치 허용 여부⟩` | VS Code GitLab 확장(GitLab.gitlab-workflow) 설치 가능 여부 한 줄 (예: "사내 설치 가능") | 초급 GUI 도구 비교 장 |
| `⟨확인: 사내 레지스트리⟩` | CI에 쓸 Docker 이미지 위치 한 줄 (예: "사내 레지스트리 python 이미지 사용") | 고급 .gitlab-ci.yml 예시 장 |
| `⟨확인: 사내 보고 절차⟩` | 비밀값 유출 시 보고할 곳 한 줄 (예: "정보보안팀 신고") | 고급 사고 대응 장 |
| `⟨확인: 사내 GitLab 버전⟩` | 사내 GitLab에서 Repository maintenance의 Remove blobs, Redact text를 쓸 수 있는지 한 줄 | 고급 사고 대응 장 |
| `⟨확인: 사내 사용 가능 여부⟩` | Secret push protection 사용 가능 여부 한 줄 (예: "사내 사용 불가, 1, 2겹으로 대응") | 고급 예방 장 |
| `⟨확인: 사내 에이전트별 파일명⟩` | 사내 에이전트가 읽는 지침 파일 이름 (예: "사내 pi는 AGENTS.md") | 에이전트 deck 지침 파일 장 |
| `⟨확인: 에이전트별 skill 폴더⟩` | 사내 에이전트의 skill 폴더 위치 | 에이전트 deck skill 장 |

값은 짧게 씁니다. 상자 크기가 정해져 있어 긴 문장은 넘칩니다 (5번 확인에서 `text-overflow` 경고로 나옴).

## 방법 B: 사본 html만 있을 때

저장소 없이 `_사내용.bento.html` 파일만 있으면 둘 중 하나로 고칩니다.

- **Bento 편집기 (사람이 직접):** 파일을 브라우저로 열고 해당 장의 글자를 눌러 고친 뒤 저장
- **파일 직접 수정 (에이전트):** 파일 안 `<script type="application/bento+json" id="bento-doc">` 블록의 JSON에서 키 문자열(예: `⟨확인: 사내 보고 절차⟩`)을 찾아 값으로 바꿈. 블록 밖의 코드는 건드리지 않음. JSON 문자열 안이므로 큰따옴표는 `\"`, `<`는 `\u003c`로 씀. 고친 뒤 `python tools/list_checks.py 파일`이 오류 없이 돌면 JSON이 깨지지 않은 것

방법 B로 고친 내용은 방법 A로 다시 만들면 덮어써집니다. 계속 관리할 값이면 방법 A의 값 파일에도 적어 둡니다.
