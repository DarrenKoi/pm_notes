# -*- coding: utf-8 -*-
"""4번째 deck: 코딩 에이전트에게 Git을 맡길 때의 규칙, 프롬프트, skill."""
from pathlib import Path

from bento_kit import *

OUT = Path(__file__).resolve().parent.parent / "04-git-with-agents.bento.html"


def build():
    S = []
    S.append(cover("c", "GIT + CODING AGENT", "에이전트와<br>Git 함께 쓰기",
                   "명령은 에이전트가, 확인과 승인은 사람이",
                   "요즘은 코딩 에이전트가 커밋, push, MR까지 대신 하는 경우가 많습니다. 이 자료는 에이전트에게 Git을 맡길 때 무엇을 허용하고 무엇을 사람이 확인할지, 그리고 프롬프트와 skill로 그 규칙을 어떻게 고정하는지 다룹니다. 초급 과정을 들은 뒤 보시면 됩니다."))

    S.append(toc("toc", "구성", [
        ("01", "달라진 점", "에이전트가 명령, 사람은 리뷰", "sec1"),
        ("02", "명령 허용 기준", "자유, 확인 후, 사람만", "sec2"),
        ("03", "지침 파일", "AGENTS.md에 Git 규칙 고정", "sec3"),
        ("04", "프롬프트", "좋은 요청과 상황별 예문", "sec4"),
        ("05", "skill", "커밋, MR 절차를 skill로", "sec5"),
        ("06", "권한과 안전장치", "도구 권한, 보호 브랜치, CI", "sec6"),
        ("07", "병렬 작업과 복구", "worktree, 체크포인트, reflog", "sec7"),
        ("+", "점검표", "팀에 도입할 때 확인할 것", "check"),
    ], "목차입니다. 1, 2절이 원칙이고 3절부터 5절이 그 원칙을 에이전트에게 전달하는 방법, 6, 7절이 사고를 막고 되돌리는 방법입니다."))

    # ---------- 01 ----------
    S.append(section("sec1", "01", "달라진 점", "Git 명령을 치는 사람에서 결과를 확인하는 사람으로",
                     "첫 절은 에이전트가 들어오면서 무엇이 달라졌는지입니다."))

    s = Slide("change", "예전에는 사람이 명령을 직접 쳤기 때문에 무엇을 했는지 알고 있었습니다. 에이전트는 빠르지만 한 번에 많은 파일을 바꾸고 명령을 연달아 실행합니다. 그래서 사람의 역할이 명령 입력에서 범위 지정, diff 확인, 승인으로 옮겨 갑니다.")
    s.page("사람의 역할 변화", "명령 입력에서 " + blue("범위 지정, diff 확인, 승인") + "으로")
    s.card(X0, BODY_Y + 8, 560, 330, "기존: 사람이 직접",
           "- 명령을 하나씩 입력<br>- 바꾼 파일을 사람이 다 알고 있음<br>- 실수 범위가 작음 (한 번에 한 명령)<br>- 커밋 단위를 사람이 판단", 20)
    s.card(X0 + 592, BODY_Y + 8, 560, 330, "에이전트: 대신 실행",
           "- 수십 개 파일 변경과 명령을 연달아 실행<br>- <code>git add .</code> 한 번에 의도하지 않은 파일 포함 가능<br>- 막히면 reset, force push 같은 강한 명령 시도<br>- 커밋 메시지는 그럴듯하지만 범위가 섞이기 쉬움", 20, dark=True)
    s.rect(X0, BODY_Y + 358, W, 150, BLUE_PALE, BLUE, 2, 10)
    s.text(X0 + 28, BODY_Y + 374, W - 56, 120,
           "<b>사람이 계속 쥐는 것</b><br>1. 작업 범위와 브랜치 지정&nbsp;&nbsp;&nbsp;2. 커밋 전 diff 확인&nbsp;&nbsp;&nbsp;3. push, merge 승인&nbsp;&nbsp;&nbsp;4. 되돌리기 어려운 명령의 실행 여부",
           20, lh=1.7)
    S.append(s)

    s = Slide("flow", "권장 흐름입니다. 사람은 처음 요청과 마지막 승인을 맡고, 그 사이 반복 작업은 에이전트가 합니다. 에이전트가 만든 MR도 사람이 만든 MR과 똑같이 CI와 리뷰를 거칩니다.")
    s.page("에이전트와 함께 일하는 흐름", "에이전트 MR도 " + blue("같은 CI, 같은 리뷰 규칙") + " 적용")
    steps = [("사람", "요청", "이슈 번호, 범위,<br>하지 말 것", False), ("에이전트", "브랜치", "feature/... 생성<br>master에서 분기", True),
             ("에이전트", "구현, 커밋", "커밋 계획, staged diff 제시 후 커밋", True), ("사람", "push 승인", "올릴 커밋, MR 대상, 설명 확인", False),
             ("에이전트", "push, Draft MR", "MR 설명 작성<br>CI 규칙대로 실행", True), ("사람", "리뷰, merge", "Ready 전환<br>승인 후 merge", False)]
    cw = 170
    gap = (W - 6 * cw) / 5
    for i, (who, h, b, ag) in enumerate(steps):
        x = X0 + i * (cw + gap)
        s.text(x, 196, cw, 26, who, 16, True, BLUE if ag else INK, align="center", fx={"enter": "fade-up", "order": i})
        s.rect(x, 228, cw, 170, BLUE_PALE if ag else INK, BLUE if ag else "none", 2 if ag else 0, 10, fx={"enter": "fade-up", "order": i})
        s.text(x + 8, 244, cw - 16, 32, h, 19, True, BLUE if ag else WHITE, align="center", fx={"enter": "fade-up", "order": i})
        s.text(x + 8, 292, cw - 16, 90, b, 16, color=SUB if ag else WHITE, align="center", fx={"enter": "fade-up", "order": i})
        if i < 5:
            s.line(x + cw + 4, 313, x + cw + gap - 4, 313, DARK, 2, march=True)
    s.line(X0 + 3 * (cw + gap) + cw / 2, 420, X0 + 2 * (cw + gap) + cw / 2, 420, BLUE, 2, dashed=True)
    s.text(X0 + 2 * (cw + gap), 430, 2 * cw + gap, 30, "고칠 점이 있으면 다시 요청", 16, True, BLUE, align="center")
    s.table(X0, 480, W, 170, [
        ["구분", "맡는 일"],
        ["사람 (검정)", "범위 지정, diff 확인, push와 merge 승인, 되돌리기 어려운 명령 결정"],
        ["에이전트 (파랑)", "브랜치 생성, 구현, 커밋 나누기, 커밋 메시지와 MR 설명 작성, CI 실패 원인 분석"],
    ], [1, 4], 17)
    S.append(s)

    # ---------- 02 ----------
    S.append(section("sec2", "02", "명령 허용 기준", "되돌리기 쉬운 명령은 맡기고, 어려운 명령은 사람이",
                     "두 번째 절은 어떤 명령까지 에이전트에게 맡길지입니다. 기준은 하나입니다. 되돌리기 쉬우면 맡기고, 어려우면 사람이 결정합니다."))

    s = Slide("levels", "명령을 세 단계로 나눕니다. 읽기와 내 브랜치 커밋은 자유롭게, 원격에 영향을 주는 명령은 확인 후에, 이력을 지우거나 덮어쓰는 명령은 사람만 실행합니다. 이 표를 지침 파일과 도구 권한 설정에 그대로 옮깁니다.")
    s.page("명령 세 단계", "기준은 하나: " + blue("되돌리기 쉬운가"))
    cw = (W - 64) // 3
    cols = [("자유 실행", "읽기, 내 브랜치 안의 기록", MIST, INK,
             "<code>git status</code>, <code>git diff</code>, <code>git log</code><br><code>git show</code>, <code>git blame</code><br><code>git switch -c 새브랜치</code><br><code>git add 파일</code> (경로 지정)<br><code>git commit</code> (작업 브랜치)<br><code>git stash list</code>, <code>show</code>"),
            ("확인 후 실행", "원격이나 다른 사람에게 영향", BLUE_PALE, BLUE,
             "<code>git push</code> (작업 브랜치)<br><code>git pull</code>, <code>git merge</code><br><code>git rebase</code> (내 브랜치만)<br><code>git commit --amend</code><br><code>git add .</code> (전체)<br><code>git stash</code> (치우기, 꺼내기)<br>MR 생성, 코멘트"),
            ("사람만 실행", "이력 덮어쓰기, 파일 삭제", INK, WHITE,
             "<code>git push --force</code><br><code>git reset --hard</code><br><code>git clean -fd</code> (새 파일 삭제)<br><code>git branch -D</code><br><code>git filter-repo</code><br>master 직접 push, 설정 변경")]
    for i, (h, sub, bg, col, body) in enumerate(cols):
        x = X0 + i * (cw + 32)
        s.rect(x, BODY_Y + 8, cw, 420, bg, BLUE if i == 1 else ("none" if i == 2 else LINE), 2 if i == 1 else 1, 12,
               fx={"enter": "fade-up", "order": i})
        s.text(x + 20, BODY_Y + 24, cw - 40, 34, h, 24, True, col, fx={"enter": "fade-up", "order": i})
        s.text(x + 20, BODY_Y + 64, cw - 40, 28, sub, 16, color=WHITE if i == 2 else SUB, fx={"enter": "fade-up", "order": i})
        s.text(x + 20, BODY_Y + 110, cw - 40, 300, body, 18, color=WHITE if i == 2 else INK, lh=1.75, fx={"enter": "fade-up", "order": i})
    s.text(X0, BODY_Y + 450, W, 60, "<code>--no-verify</code>로 pre-commit 검사를 건너뛰는 것도 금지. 검사 실패는 원인을 고치게 함", 18, lh=1.45)
    S.append(s)

    # ---------- 03 ----------
    S.append(section("sec3", "03", "지침 파일", "매번 말하지 않도록 저장소에 Git 규칙을 적어 둠",
                     "세 번째 절은 지침 파일입니다. 같은 규칙을 매번 프롬프트로 말하는 대신 저장소에 적어 두면 에이전트가 작업할 때마다 읽습니다."))

    s = Slide("agents-md", "에이전트 대부분은 저장소의 AGENTS.md나 CLAUDE.md 같은 지침 파일을 작업 시작 때 읽습니다. 어느 파일을 읽는지는 도구와 버전마다 다르므로, 공용 원본은 AGENTS.md에 두고 Claude Code용 CLAUDE.md에는 @AGENTS.md 한 줄로 가져오는 방법이 무난합니다. 새 세션에서 규칙이 실제로 읽혔는지 확인합니다. 여기에 Git 규칙 절을 두면 팀원 누가 어떤 에이전트를 쓰든 같은 규칙이 적용됩니다. 짧고 구체적으로 쓸수록 잘 지킵니다.")
    s.page("지침 파일에 Git 절 넣기", "저장소 맨 위 " + blue("AGENTS.md") + ": 어떤 에이전트를 쓰든 같은 규칙")
    s.code(X0, BODY_Y + 8, 680, 500, """## Git 규칙

- master에서 직접 작업하지 않는다.
  작업 전 feature/, fix/, docs/ 브랜치를 만든다.
- 커밋은 한 가지 변경 단위로 작게 나눈다.
- git add . 대신 파일 경로를 지정한다.
  .env, *.key, data/ 는 절대 add 하지 않는다.
- 커밋 메시지: 한국어 한 줄, 무엇을 했는지.
  관련 이슈는 #번호로 적는다.
- push, rebase, amend 전에는 사용자에게 묻는다.
- 금지: push --force, reset --hard, clean -fd,
  branch -D, --no-verify, git config 변경.
- 이미 staged 된 다른 변경이 있으면 커밋하지 말고 보고한다.
- 충돌이 나면 해결하지 말고 충돌 파일과
  양쪽 내용을 보고한 뒤 지시를 기다린다.""", 16, lh=1.42)
    s.card(X0 + 712, BODY_Y + 8, 440, 250, "쓰는 요령",
           "- 금지할 명령은 이름 그대로 나열<br>- \"주의해서\" 대신 \"묻는다\", \"하지 않는다\"<br>- 팀 규칙(00-team-rules.md)과 같은 내용<br>- 길게 쓰면 덜 지킴: Git 절은 15줄 안쪽", 17)
    s.card(X0 + 712, BODY_Y + 278, 440, 230, "파일 이름",
           "- <code>AGENTS.md</code>: Codex 등 여러 에이전트 공용<br>- <code>CLAUDE.md</code>: Claude Code. 한 줄 <code>@AGENTS.md</code>로 가져오기<br>- 읽는 파일은 도구, 버전마다 다름 " + check("사내 에이전트별 파일명"), 17)
    S.append(s)

    # ---------- 04 ----------
    S.append(section("sec4", "04", "프롬프트", "범위, 단위, 멈출 지점을 함께 말하기",
                     "네 번째 절은 프롬프트입니다. 지침 파일이 기본 규칙이라면, 프롬프트는 이번 작업의 범위와 멈출 지점을 정합니다."))

    s = Slide("prompt-good", "좋은 Git 요청에는 세 가지가 들어갑니다. 어느 브랜치에서 무엇을 할지, 커밋을 어떤 단위로 나눌지, 어디서 멈추고 확인받을지입니다. 마지막 것이 빠지면 에이전트가 push까지 한 번에 끝내 버립니다.")
    s.page("좋은 요청의 세 요소", blue("범위, 커밋 단위, 멈출 지점") + "을 함께")
    s.table(X0, BODY_Y + 8, W, 300, [
        ["모호한 요청", "구체적인 요청"],
        ["git 정리해 줘", "feature/login 브랜치의 변경을 기능 단위 커밋 2~3개로 나눠 줘. 커밋 전에 나눈 계획과 파일 목록부터 보여 줘"],
        ["커밋하고 올려 줘", "src/login 아래 변경만 커밋해 줘. push는 하지 말고 git log --oneline 결과를 보여 줘"],
        ["충돌 해결해 줘", "master와 merge 충돌 난 파일 목록과 양쪽 내용을 보여 주고, 어느 쪽을 택할지 이유와 함께 제안만 해 줘"],
    ], [1.2, 4], 17)
    cw = (W - 64) // 3
    for i, (h, b) in enumerate([("범위", "브랜치 이름, 경로, 이슈 번호<br>건드리지 말 파일"),
                                ("커밋 단위", "몇 개로, 무엇 기준으로<br>메시지 규칙"),
                                ("멈출 지점", "\"보여 줘\", \"제안만\"<br>\"push는 하지 마\"")]):
        s.card(X0 + i * (cw + 32), BODY_Y + 328, cw, 180, h, b, 18, dark=(i == 2), fx={"enter": "fade-up", "order": i})
    S.append(s)

    s = Slide("prompt-lib", "상황별로 바로 쓸 수 있는 요청 예문입니다. 팀 위키나 이 파일에 모아 두고 복사해 쓰면 됩니다. 공통점은 실행 전에 보여 달라고 하는 것입니다.")
    s.page("상황별 요청 예문", "공통점: 실행 전에 " + blue("계획이나 결과를 먼저 보여 달라고") + " 요청")
    s.table(X0, BODY_Y + 8, W, 500, [
        ["상황", "요청 예문"],
        ["작업 시작", "git status로 하던 작업이 없는지 확인하고, git fetch 후 origin/master에서 이슈 #42용 fix/login-message 브랜치를 만들어 줘. 하던 작업이 있으면 멈추고 알려 줘"],
        ["커밋 나누기", "지금 변경을 성격별로 묶어 커밋 계획을 표로 보여 줘. 내가 확인하면 그대로 커밋해 줘"],
        ["커밋 메시지", "staged 변경만 보고 팀 규칙에 맞는 커밋 메시지 3개를 제안해 줘. 커밋은 하지 마"],
        ["MR 설명", "fetch 후 origin/master 기준 커밋과 변경(git diff origin/master...HEAD)을 보고 무엇을, 왜, 확인 방법 형식으로 써 줘. 이 MR로 끝나는 이슈만 Closes"],
        ["리뷰 받기 전", "이 브랜치 diff에서 비밀번호, 토큰, 디버그 출력, 큰 파일이 있는지 검사하고 목록만 알려 줘"],
        ["CI 실패", "MR !17 파이프라인 test job 로그를 보고 원인과 고칠 곳을 설명해 줘. 고치기 전에 계획부터"],
        ["실수 복구", "방금 커밋이 사라졌어. git reflog 보여 주고 복구 방법을 제안만 해 줘. 실행은 내가 할게"],
    ], [1.1, 5], 16)
    S.append(s)

    # ---------- 05 ----------
    S.append(section("sec5", "05", "skill", "반복하는 Git 절차를 한 번 적어 두고 불러 쓰기",
                     "다섯 번째 절은 skill입니다. 커밋이나 MR처럼 매번 같은 순서로 하는 일은 skill 파일 하나로 만들어 두면, 짧은 명령 하나로 같은 절차를 따르게 할 수 있습니다."))

    s = Slide("skill-what", "skill은 특정 작업의 절차를 적은 파일입니다. 지침 파일이 항상 읽히는 규칙이라면, skill은 그 작업을 할 때만 불려 오는 절차서입니다. 저장소에 넣어 두면 팀원 모두가 같은 절차를 씁니다.")
    s.page("지침 파일과 skill의 차이", "규칙은 " + blue("지침 파일") + ", 절차는 " + blue("skill"))
    s.table(X0, BODY_Y + 8, W, 260, [
        ["구분", "지침 파일 (AGENTS.md)", "skill (SKILL.md)"],
        ["읽는 때", "작업 시작 때 항상", "그 작업을 할 때만 (이름이나 설명이 맞을 때)"],
        ["담는 것", "금지, 허용 같은 짧은 규칙", "단계별 절차, 확인 항목, 예시"],
        ["예", "force push 금지, 브랜치에서만 작업", "커밋 절차, MR 작성 절차, 릴리스 절차"],
        ["위치 예", "저장소 맨 위", "Claude Code: .claude/skills/commit/SKILL.md (/commit), Codex: .agents/skills/commit/SKILL.md ($commit) " + check("에이전트별 skill 폴더")],
    ], [1, 2.4, 3], 17)
    s.text(X0, BODY_Y + 290, W, 30, "팀에 두면 좋은 Git skill", 21, True)
    cw = (W - 3 * 24) // 4
    for i, (h, b) in enumerate([("commit", "status 확인, 비밀값 검사,<br>커밋 나누기, 메시지 규칙"),
                                ("mr", "push, Draft MR 생성,<br>설명 양식 채우기"),
                                ("sync", "master 최신 반영,<br>충돌 시 보고 후 대기"),
                                ("release", "태그, 릴리스 노트,<br>변경 MR 목록")]):
        s.card(X0 + i * (cw + 24), BODY_Y + 330, cw, 178, h, b, 16, dark=(i == 0), fx={"enter": "fade-up", "order": i})
    S.append(s)

    s = Slide("skill-commit", "commit skill 예시입니다. 맨 위 description은 에이전트가 이 skill을 언제 쓸지 판단하는 문장이라 구체적으로 씁니다. 본문은 순서대로 따라 할 단계와 멈출 지점입니다.")
    s.page("예시: commit skill", "description은 " + blue("언제 쓰는지") + ", 본문은 " + blue("단계와 멈출 지점"))
    s.code(X0, BODY_Y + 8, 720, 500, """---
name: commit
description: 변경 사항을 팀 규칙에 맞게 커밋할 때 사용.
  "커밋해 줘", "commit" 요청에 사용한다.
---

1. git rev-parse --show-toplevel, git branch --show-current,
   git status --short --branch 로 위치와 상태 확인
2. master, detached HEAD, 진행 중인 merge/rebase 면 멈추고 보고
3. git diff --cached 에 이미 staged 된 변경이 있으면 멈추고 보고
4. 비밀값 검사: .env, *.key, 토큰 형태 문자열, 5MB 넘는 파일은
   위치만 보여 주고 멈춘다 (값 원문은 출력하지 않음)
5. 커밋 계획을 표로 보여 준다 (커밋 메시지, 포함 파일)
6. 승인하면 경로를 지정해 add, git diff --cached 확인 후 commit
7. git log --oneline -5 를 보여 주고 끝낸다. push 는 하지 않는다""", 14, lh=1.42)
    for i, (y, h, b) in enumerate([(BODY_Y + 8, "description", "에이전트가 skill을 고르는 기준"),
                                    (BODY_Y + 130, "1~3단계", "위치, 상태가 예상과 다르면 멈춤"),
                                    (BODY_Y + 252, "4~6단계", "검사, 계획, 승인 후 실행"),
                                    (BODY_Y + 374, "7단계", "끝낼 지점을 명시 (push 안 함)")]):
        s.rect(X0 + 752, y, 400, 108, MIST, "none", 0, 8, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 772, y + 14, 360, 30, h, 19, True, BLUE, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 772, y + 52, 360, 50, b, 17, color=SUB, fx={"enter": "fade-up", "order": i})
    S.append(s)

    s = Slide("skill-mr", "mr skill 예시입니다. GitLab CLI인 glab을 쓰면 에이전트가 터미널에서 MR을 만들 수 있습니다. 항상 Draft로 만들게 해서, 사람이 확인한 뒤에 Ready로 바꾸도록 합니다.")
    s.page("예시: mr skill (GitLab CLI)", "MR은 항상 " + blue("Draft로 생성") + ", Ready 전환은 사람이")
    s.code(X0, BODY_Y + 8, 700, 330, """---
name: mr
description: 작업 브랜치를 올리고 GitLab MR을 만들 때 사용.
---

1. 현재 브랜치가 master 이거나 detached 면 멈춘다
2. git fetch 후 origin/master..HEAD 커밋과 변경으로 MR 설명 작성
   ## 무엇을 / ## 왜 / ## 확인 방법 / Closes #번호
3. 올릴 원격, 브랜치, 커밋과 MR 대상, 제목, 설명을 보여 주고 승인 받기
4. git push -u origin <브랜치>
5. glab mr create --draft --target-branch master --title "<제목>" --description "<설명>"
6. MR 주소를 보여 주고 끝낸다""", 14, lh=1.42)
    s.card(X0 + 732, BODY_Y + 8, 420, 330, "glab (GitLab CLI)",
           "- GitLab 공식 명령줄 도구, 사내 PC 설치 가능<br>- 연결: <code>glab auth login --hostname gitlab.example.com</code> (OAuth 또는 PAT: api, write_repository)<br>- 확인: <code>glab auth status</code><br>- 5번 명령은 한 줄로 (PowerShell은 \\ 줄 이음 불가)", 16)
    s.rect(X0, BODY_Y + 358, W, 150, INK, r=10)
    s.text(X0 + 28, BODY_Y + 374, W - 56, 120,
           "glab을 못 쓰면: push 후 출력되는 MR 생성 주소와 MR 설명 문안만 받고, 화면에서 직접 생성<br>"
           "에이전트용 토큰은 따로 발급하고 권한과 만료일을 최소로 (사람이 발급한 PAT는 그 사람 권한 그대로)", 19, color=WHITE, lh=1.7)
    S.append(s)

    # ---------- 06 ----------
    S.append(section("sec6", "06", "권한과 안전장치", "프롬프트는 부탁, 권한 설정과 서버 설정은 강제",
                     "여섯 번째 절은 안전장치입니다. 지침과 프롬프트는 에이전트가 어길 수 있습니다. 반드시 지켜야 하는 것은 도구 권한과 GitLab 설정으로 막습니다."))

    s = Slide("guard", "안전장치를 세 겹으로 둡니다. 에이전트 도구의 권한 설정으로 위험 명령을 막고, 내 PC의 pre-commit으로 비밀값을 막고, 마지막으로 GitLab의 보호 브랜치와 CI가 master를 지킵니다. 에이전트가 규칙을 어겨도 마지막 겹에서 걸립니다.")
    s.page("세 겹 안전장치", "에이전트가 규칙을 어겨도 " + blue("GitLab 보호 브랜치") + "에서 최종 차단")
    s.text(X0, BODY_Y + 8, 620, 26, "예: Claude Code .claude/settings.json (deny > ask > allow 순서)", 15, True, SUB)
    s.code(X0, BODY_Y + 38, 620, 306, """{
  "permissions": {
    "allow": ["Bash(git status:*)", "Bash(git diff:*)",
              "Bash(git log:*)", "Bash(git show:*)"],
    "ask":   ["Bash(git add:*)", "Bash(git commit:*)",
              "Bash(git push:*)", "Bash(git rebase:*)"],
    "deny":  ["Bash(git push --force:*)", "Bash(git push -f:*)",
              "Bash(git reset --hard:*)", "Bash(git clean:*)",
              "Bash(git commit --no-verify:*)"]
  }
}""", 15, lh=1.42)
    s.text(X0, BODY_Y + 350, 620, 44, "도구마다 형식이 다름. Bash 규칙은 PowerShell 도구 호출에는 적용 안 됨", 15, color=SUB)
    layers = [("1. 에이전트 권한", "allow, ask, deny 목록", MIST, INK),
              ("2. pre-commit (PC)", "비밀키, 큰 파일 검사<br>--no-verify 금지", BLUE_PALE, INK),
              ("3. GitLab (서버)", "master 보호, force push 금지<br>CI 성공, 승인 필수", INK, WHITE)]
    for i, (h, b, bg, col) in enumerate(layers):
        y = BODY_Y + 8 + i * 130
        s.rect(X0 + 652, y, 500, 114, bg, LINE if i < 2 else "none", 1, 10, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 672, y + 14, 460, 30, h, 20, True, col, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 672, y + 50, 460, 56, b, 16, color=WHITE if i == 2 else SUB, fx={"enter": "fade-up", "order": i})
    s.card(X0, BODY_Y + 396, 620, 112, "에이전트용 토큰",
           "사람 토큰과 분리, 프로젝트 단위, 만료일 지정, 필요한 권한만", 17)
    S.append(s)

    s = Slide("trace", "에이전트가 쓴 커밋인지 기록을 남겨 두면 나중에 문제를 추적하기 쉽습니다. 많은 에이전트가 커밋 끝에 Co-authored-by 줄을 붙입니다. 팀에서 표시할지 정해 지침 파일에 적습니다.")
    s.page("에이전트 작업 표시", "커밋과 MR에 " + blue("에이전트 참여 여부") + "를 남겨 추적")
    s.code(X0, BODY_Y + 8, 620, 220, """로그인 실패 시 오류 문구 표시

비밀번호 오류와 계정 잠금을 구분해 안내함.

Refs #42

Co-authored-by: Coding Agent <agent@example.com>""", 17)
    s.table(X0 + 652, BODY_Y + 8, 500, 220, [
        ["표시 위치", "방법"],
        ["커밋", "Co-authored-by 줄 (trailer)"],
        ["MR", "라벨 예: agent-assisted"],
        ["작성자", "author는 사람. push, 승인 기록은 GitLab 활동에서 확인"],
    ], [1, 2], 17)
    s.card(X0, BODY_Y + 250, W, 258, "이렇게 하는 이유",
           "- 에이전트가 쓴 코드도 책임자는 커밋한 사람: 작성자 이름은 사람으로 유지<br>"
           "- 문제가 생겼을 때 에이전트 작업 비율, 리뷰 강도를 돌아볼 근거<br>"
           "- 라벨로 에이전트 참여 MR만 모아 리뷰 시간, 되돌림 횟수 비교 가능<br>"
           "- 팀 기준: 에이전트가 붙이는 Co-authored-by 줄은 유지, MR 라벨은 선택", 18)
    S.append(s)

    # ---------- 07 ----------
    S.append(section("sec7", "07", "병렬 작업과 복구", "에이전트 여러 개를 동시에, 그리고 망쳤을 때",
                     "마지막 절은 에이전트를 여러 개 동시에 돌리는 방법과, 에이전트가 이력을 망쳤을 때 되돌리는 방법입니다."))

    s = Slide("worktree", "에이전트 두 개가 같은 폴더에서 일하면 서로의 변경을 덮어씁니다. 작업 폴더와 스테이징은 폴더마다 따로지만 브랜치 목록과 stash, 설정은 공유합니다. 새 브랜치는 시작점(origin/master)을 꼭 적습니다. git worktree는 저장소 하나에서 브랜치마다 작업 폴더를 따로 만들어 줍니다. 에이전트마다 폴더를 하나씩 주면 서로 부딪치지 않습니다.")
    s.page("worktree: 에이전트마다 작업 폴더 따로", "저장소 하나, " + blue("브랜치별 폴더 여러 개"))
    s.rect(X0 + 380, BODY_Y + 8, 390, 90, INK, r=10)
    s.text(X0 + 380, BODY_Y + 8, 390, 90, "report/.git (저장소 하나)", 20, True, WHITE, align="center", valign="middle", font=MONO)
    for i, (folder, br, who) in enumerate([("report/", "master", "사람"), ("report-login/", "feature/login", "에이전트 A"),
                                           ("report-chart/", "fix/chart-axis", "에이전트 B")]):
        x = X0 + i * 392
        s.line(X0 + 575, BODY_Y + 100, x + 180, BODY_Y + 160, DARK, 2)
        s.rect(x, BODY_Y + 164, 368, 130, BLUE_PALE if i else MIST, BLUE if i else LINE, 2 if i else 1, 10, fx={"enter": "fade-up", "order": i})
        s.text(x + 16, BODY_Y + 178, 336, 30, folder, 19, True, font=MONO, fx={"enter": "fade-up", "order": i})
        s.text(x + 16, BODY_Y + 214, 336, 28, "브랜치: " + br, 16, color=SUB, fx={"enter": "fade-up", "order": i})
        s.text(x + 16, BODY_Y + 248, 336, 30, who, 18, True, BLUE if i else INK, fx={"enter": "fade-up", "order": i})
    s.code(X0, BODY_Y + 318, W, 190, """git fetch origin
git worktree add --no-track -b feature/login ../report-login origin/master   # 새 브랜치
git worktree add ../report-chart fix/chart-axis     # 기존 브랜치 (한 브랜치는 한 폴더에만)
git worktree list
git worktree remove ../report-login                 # 정리 전 미커밋 변경 확인""", 15)
    S.append(s)

    s = Slide("recover", "에이전트가 커밋을 섞어 놓거나 reset으로 날렸을 때의 대응입니다. 작은 커밋을 자주 남겨 두면 되돌릴 지점이 많아집니다. 내 PC에서 커밋했던 내용은 보관 기간 안이면 reflog로 찾을 수 있습니다. 복구 명령은 사람이 직접 실행합니다.")
    s.page("에이전트가 망쳤을 때", "작은 커밋이 " + blue("되돌릴 지점") + ", 복구 명령은 사람이 실행")
    s.table(X0, BODY_Y + 8, W, 330, [
        ["상황", "대응"],
        ["작업 브랜치가 엉망", "<code>git status</code>로 남은 변경 확인, 지금 상태는 <code>git branch rescue</code>로 보존, 작업 전 커밋에서 <code>git switch -c retry 해시</code>"],
        ["커밋이 사라짐 (reset)", "<code>git reflog</code>로 해시 확인, <code>git branch rescue 해시</code>"],
        ["master에 잘못 merge 됨", "MR 화면 Revert > Start a new merge request. CLI는 되돌리기 브랜치에서 <code>git revert</code> (merge 커밋이면 -m 부모 순서 확인)"],
        ["원격 브랜치를 force push로 덮어씀", "다른 사람 PC나 reflog에 남은 해시로 복구, 보호 브랜치 설정 점검"],
        ["비밀값을 push 함", "고급 과정 사고 대응 순서 (먼저 비밀값 교체)"],
    ], [1.6, 4], 16)
    s.card(X0, BODY_Y + 358, W, 150, "예방 습관",
           "- 큰 작업을 맡기기 전 지금 상태를 커밋해 두기 (체크포인트)<br>"
           "- 에이전트 작업은 항상 새 브랜치나 worktree에서&nbsp;&nbsp;&nbsp;- 세션이 끝나면 <code>git log --oneline master..HEAD</code>로 결과 확인", 17)
    S.append(s)

    # ---------- 점검표 ----------
    s = Slide("check", "팀에 에이전트 Git 사용을 도입할 때 확인할 점검표입니다. 위에서부터 차례로 갖추면 됩니다.")
    s.page("도입 점검표", "규칙을 " + blue("적고, 설정으로 강제하고, 기록") + "하는 순서")
    s.table(X0, BODY_Y + 8, W, 500, [
        ["순서", "할 일", "참고"],
        ["1", "GitLab master 보호, force push 금지, CI 성공과 승인 필수", "고급 8절"],
        ["2", "AGENTS.md에 Git 규칙 절 추가 (15줄 안쪽)", "3절"],
        ["3", "에이전트 도구 권한: 자유, 확인, 금지 목록 설정", "2절, 6절"],
        ["4", "pre-commit으로 비밀키, 큰 파일 검사", "고급 5절"],
        ["5", "commit, mr skill을 저장소에 추가", "5절"],
        ["6", "상황별 요청 예문을 팀에 공유", "4절"],
        ["7", "에이전트 전용 토큰 발급 (최소 권한, 만료일)", "6절"],
        ["8", "에이전트 참여 표시 방식 합의 (trailer, 라벨)", "6절"],
        ["9", "실습: staged 변경을 남긴 채 commit skill이 멈추는지, master 직접 push가 막히는지 확인", "5, 6절"],
    ], [0.6, 4.6, 1.2], 16)
    S.append(s)

    write_deck(OUT, "에이전트와 Git 함께 쓰기", "Git과 코딩 에이전트", S)


if __name__ == "__main__":
    build()
