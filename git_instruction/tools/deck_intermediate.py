# -*- coding: utf-8 -*-
"""중급 deck: 팀과 협업하기 (브랜치, Merge Request, 충돌, 이력 정리)."""
from pathlib import Path

from bento_kit import *

OUT = Path(__file__).resolve().parent.parent / "02-git-intermediate.bento.html"


def node(s, x, y, kind="old", id=None, d=36, label=None, fx=None):
    """커밋 점. kind: old(흰 바탕), master(검정), feat(파랑), ghost(회색 점선)."""
    fill, stroke, sw = {"old": (WHITE, INK, 3), "master": (INK, "none", 0), "feat": (BLUE, "none", 0),
                        "ghost": (WHITE, GRAY, 2), "new": (WHITE, BLUE, 3)}[kind]
    s.dot(x, y, d, fill, stroke, sw, id=id, fx=fx)
    if label:
        s.text(x - 70, y + d / 2 + 4, 140, 26, label, 15, color=SUB, font=MONO, align="center",
               id=(id + "-l") if id else None, fx=fx)


def edge(s, a, b, color=DARK, id=None, d=36, dashed=False):
    """a에서 b로 잇는 선 (점 가장자리에서 끊음)."""
    import math as _m
    (x1, y1), (x2, y2) = a, b
    L = _m.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    r = d / 2 + 2
    s.line(x1 + ux * r, y1 + uy * r, x2 - ux * r, y2 - uy * r, color, 3, False, dashed=dashed, id=id)


def tag(s, x, y, text, dark=True, id=None, w=None):
    w = w or max(70, int(len(text) * 11 + 24))
    s.rect(x - w / 2, y, w, 32, INK if dark else BLUE, r=6, id=id)
    s.text(x - w / 2, y, w, 32, text, 15, True, WHITE, align="center", valign="middle", font=MONO,
           id=(id + "-t") if id else None)


def branch_slide(sid, step, notes):
    """브랜치 만들기부터 merge까지 같은 그래프가 변하는 다섯 장 (morph)."""
    t = {
        0: ("브랜치: 커밋을 가리키는 이름표", "브랜치는 복사본이 아니라 " + blue("커밋 하나를 가리키는 이름표")),
        1: ("브랜치 만들기", "새 브랜치는 " + blue("지금 커밋") + "에 이름표 하나를 더 붙이는 일"),
        2: ("브랜치에서 커밋", "feature 브랜치에 쌓은 커밋은 " + blue("master에 영향 없음")),
        3: ("그 사이 master도 진행", "팀원의 작업이 합쳐지며 " + blue("master도 앞으로 이동")),
        4: ("merge: 두 갈래 합치기", "merge 커밋 하나로 " + blue("두 이력을 합침")),
    }[step]
    s = Slide(sid, notes, "none" if step == 0 else "morph")
    s.page(*t)
    MY, FY = 430, 270
    m = [(150, MY), (290, MY), (430, MY)]
    for i, p in enumerate(m):
        if i:
            edge(s, m[i - 1], p, id=f"e-m{i}")
        node(s, *p, "old", id=f"m{i}", label=["a1b2", "b2c3", "c3d4"][i])
    head_x = 430
    if step >= 2:
        f = [(570, FY), (710, FY)]
        edge(s, m[2], f[0], BLUE, id="e-f0")
        edge(s, f[0], f[1], BLUE, id="e-f1")
        node(s, *f[0], "feat", id="f0", label="f1a2")
        node(s, *f[1], "feat", id="f1", label="f2b3")
    if step >= 3:
        edge(s, m[2], (710, MY), id="e-m3")
        node(s, 710, MY, "master", id="m3", label="d4e5")
    if step >= 4:
        edge(s, (710, MY), (870, MY), id="e-m4")
        edge(s, (710, FY), (870, MY), BLUE, id="e-mg")
        node(s, 870, MY, "master", id="m4", d=44, label="merge")
    main_x = {0: 430, 1: 430, 2: 430, 3: 710, 4: 870}[step]
    tag(s, main_x, MY + 62, "master", id="tag-master")
    if step >= 1:
        fx_ = 430 if step == 1 else 710
        tag(s, fx_, FY - 78 if step >= 2 else MY - 110, "feature/login", False, id="tag-feat", w=170)
    head_on_feat = step in (1, 2, 3)
    hx = (430 if step == 1 else 710) if head_on_feat else main_x
    hy = (MY - 152 if step == 1 else FY - 120) if head_on_feat else MY + 100
    s.rect(hx - 40, hy, 80, 30, WHITE, INK, 2, 6, id="head")
    s.text(hx - 40, hy, 80, 30, "HEAD", 14, True, align="center", valign="middle", font=MONO, id="head-t")
    side = {
        0: ("이름표 두 종류", "<b>master</b>: 팀의 기준 브랜치<br><b>HEAD</b>: 내가 지금 작업 중인 위치<br><br>새 커밋을 하면 HEAD가 가리키는 브랜치 이름표가 앞으로 이동"),
        1: ("명령", "<code>git switch -c feature/login</code><br><br>-c: 만들고 바로 이동<br>HEAD가 새 브랜치로 옮겨감<br>파일은 아무것도 바뀌지 않음"),
        2: ("명령", "<code>git add 파일</code><br><code>git diff --staged</code><br><code>git commit -m \"...\"</code><br><br>feature/login 이름표만 앞으로<br>master는 c3d4에 그대로"),
        3: ("상황", "팀원 MR이 master에 merge 됨<br><br>내 브랜치와 master가 갈라짐<br>GitLab 최신은 <code>git fetch origin</code> 후 <code>origin/master</code>으로 확인 (내 PC의 master는 그대로)"),
        4: ("명령 (보통은 MR 버튼)", "<code>git switch master</code><br><code>git merge feature/login</code><br><br>두 갈래 모두 전진했으면 merge 커밋 생성<br>한쪽만 전진했으면 이름표만 이동 (fast-forward)"),
    }[step]
    s.card(940, BODY_Y + 40, 276, 400, side[0], side[1], 17, id="side", head_size=18)
    s.text(X0, 620, 860, 40, "흰 점: 기존 커밋&nbsp;&nbsp;&nbsp;파랑: feature 브랜치 커밋&nbsp;&nbsp;&nbsp;검정: master에 새로 생긴 커밋", 16, color=SUB, id="legend")
    return s


def build():
    S = []
    S.append(cover("c", "GIT 중급  |  GitLab 기반", "Git 중급<br>팀과 함께 쓰기",
                   "브랜치, Merge Request, 충돌 해결, 이력 다루기",
                   "Git 중급 과정입니다. 초급에서 혼자 커밋하고 push 하는 법을 익혔다면, 이번에는 여러 사람이 같은 저장소에서 서로 방해하지 않고 일하는 방법을 다룹니다."))

    S.append(toc("toc", "중급 과정 구성", [
        ("01", "브랜치", "이름표 개념, 만들기, merge, 팀 전략", "sec1"),
        ("02", "Merge Request", "올리기, 작성, 리뷰, 승인", "sec2"),
        ("03", "충돌 해결", "원인, 표시 읽기, 해결 순서", "sec3"),
        ("04", "merge, squash, rebase", "합치는 세 방식과 팀 기준", "sec4"),
        ("05", "이력 살펴보기", "stash, log, diff, blame", "sec5"),
        ("06", "이슈 연동", "Closes #번호, 라벨, 보드", "sec6"),
        ("07", "되돌리기 심화", "revert와 reset", "sec7"),
        ("08", "태그와 릴리스", "버전 표시와 배포 기록", "sec8"),
    ], "중급 목차입니다. 1절부터 3절이 협업의 기본이고, 4절부터는 필요할 때 찾아보는 내용입니다."))

    # ---------- 01 브랜치 ----------
    S.append(section("sec1", "01", "브랜치", "master를 건드리지 않고 각자 작업하는 방법",
                     "첫 절은 브랜치입니다. 그래프 하나가 단계마다 어떻게 바뀌는지 따라가 보겠습니다."))
    S.append(branch_slide("br0", 0, "브랜치는 커밋을 가리키는 이름표일 뿐입니다. 복사본을 만드는 것이 아니라서 만들고 지우는 비용이 거의 없습니다. HEAD는 지금 내가 있는 위치입니다. 기본 브랜치 이름은 main과 master가 섞여 쓰이는데, 사내에서는 주로 master를 쓰므로 이 자료도 master로 적습니다."))
    S.append(branch_slide("br1", 1, "git switch -c로 브랜치를 만들면 지금 커밋에 이름표가 하나 더 붙고 HEAD가 그쪽으로 옮겨갑니다. 파일은 바뀌지 않습니다."))
    S.append(branch_slide("br2", 2, "이제 커밋하면 feature 이름표만 앞으로 갑니다. master는 그대로라서 내 작업이 팀의 기준을 건드리지 않습니다."))
    S.append(branch_slide("br3", 3, "그 사이 팀원 작업이 master에 합쳐지면 master도 앞으로 갑니다. 이렇게 이력이 두 갈래로 갈라집니다."))
    S.append(branch_slide("br4", 4, "두 갈래가 모두 앞으로 갔으면 merge는 둘을 합치는 커밋을 하나 만듭니다. master가 그대로였다면 커밋 없이 이름표만 앞으로 옮깁니다(fast-forward). 실무에서는 직접 merge 하지 않고 GitLab Merge Request의 Merge 버튼으로 합칩니다."))

    s = Slide("br-cmd", "브랜치 관련 명령입니다. 예전 자료에는 checkout이 많이 나오는데, 지금은 역할이 나뉜 switch와 restore를 권합니다.")
    s.page("브랜치 명령", "옛 명령 checkout 대신 " + blue("switch") + " 사용 (Git 2.23 이상)")
    s.table(X0, BODY_Y + 8, W, 440, [
        ["하고 싶은 일", "명령", "예전 방식"],
        ["브랜치 목록 (원격 포함)", "<code>git branch -a</code>", "-"],
        ["새 브랜치 만들고 이동", "<code>git switch -c feature/login</code>", "git checkout -b feature/login"],
        ["다른 브랜치로 이동", "<code>git switch master</code>", "git checkout master"],
        ["GitLab에 브랜치 올리기 (처음)", "<code>git push -u origin feature/login</code>", "-"],
        ["master 최신 내용을 내 브랜치에 반영", "<code>git fetch origin</code><br><code>git merge origin/master</code>", "-"],
        ["다 쓴 브랜치 삭제 (로컬)", "<code>git branch -d feature/login</code>", "-"],
        ["지워진 원격 브랜치의 로컬 기록 정리", "<code>git fetch --prune</code>", "-"],
    ], [2.6, 3.4, 2.6], 18)
    s.text(X0, 612, W, 40, "이동 전 저장 안 한 변경이 있으면 switch가 거부될 수 있음: 커밋하거나 stash (5절)", 18, color=SUB)
    S.append(s)

    s = Slide("br-rule", "팀 브랜치 규칙 초안입니다. master는 보호해서 아무도 직접 push 하지 못하게 하고, 모든 변경은 작업 브랜치와 MR을 거칩니다. 브랜치 이름 접두어는 팀에서 확정합니다.")
    s.page("팀 브랜치 전략", "master는 " + blue("보호 브랜치") + ", 모든 변경은 작업 브랜치와 MR을 거쳐 반영")
    s.rect(X0, 220, W, 8, INK, r=4)
    s.text(X0, 184, 300, 30, "master (보호, 직접 push 금지)", 18, True)
    for i, (x, name) in enumerate([(160, "feature/login"), (520, "fix/chart-axis"), (860, "docs/readme")]):
        s.line(x, 232, x + 40, 330, BLUE, 2, False)
        s.rect(x + 20, 330, 220, 44, BLUE_PALE, BLUE, 2, 8, fx={"enter": "fade-up", "order": i})
        s.text(x + 20, 330, 220, 44, name, 17, True, BLUE, align="center", valign="middle", font=MONO, fx={"enter": "fade-up", "order": i})
        s.line(x + 240, 352, x + 300, 236, DARK, 2, dashed=True)
        s.text(x + 250, 270, 80, 26, "MR", 15, True, DARK, font=MONO, fx={"enter": "fade-up", "order": i})
    s.table(X0, 410, W, 230, [
        ["접두어", "쓰는 경우", "예"],
        ["feature/", "새 기능, 새 분석", "feature/sem-image-upload"],
        ["fix/", "버그, 잘못된 값 수정", "fix/chart-axis-unit"],
        ["docs/", "문서만 변경", "docs/install-guide"],
    ], [1.2, 2.4, 3], 18)
    s.text(X0, 650, W, 30, "널리 쓰이는 관례를 그대로 따름. 상세는 00-team-rules.md", 16, color=SUB)
    S.append(s)

    # ---------- 02 MR ----------
    S.append(section("sec2", "02", "Merge Request", "리뷰를 거쳐 master에 합치는 GitLab의 절차",
                     "두 번째 절은 Merge Request, 줄여서 MR입니다. GitHub의 Pull Request와 같은 개념입니다."))

    s = Slide("mr-flow", "MR의 전체 흐름입니다. 브랜치를 push 하고, MR을 만들고, 리뷰를 받아 고치고, 승인 후 merge 합니다. 수정은 같은 브랜치에 push 하면 MR에 자동으로 붙습니다.")
    s.page("MR 전체 흐름", "리뷰 반영은 " + blue("같은 브랜치에 push") + "하면 MR에 자동 반영")
    steps = [("브랜치 push", "git push -u origin<br>feature/login"), ("MR 생성", "제목, 설명,<br>리뷰어 지정"),
             ("리뷰", "줄 단위 코멘트,<br>수정 제안"), ("수정 push", "같은 브랜치에<br>commit, push"),
             ("승인", "Approve<br>(규칙에 따라 N명)"), ("Merge", "master 반영,<br>소스 브랜치 삭제(옵션)")]
    cw = 170
    gap = (W - 6 * cw) / 5
    for i, (h, b) in enumerate(steps):
        x = X0 + i * (cw + gap)
        dark = i == 5
        s.rect(x, 210, cw, 170, INK if dark else MIST, "none" if dark else LINE, 1, 10, fx={"enter": "fade-up", "order": i})
        s.text(x + 10, 226, cw - 20, 32, h, 20, True, WHITE if dark else INK, align="center", fx={"enter": "fade-up", "order": i})
        s.text(x + 10, 270, cw - 20, 90, b, 16, color=WHITE if dark else SUB, align="center", lh=1.45, fx={"enter": "fade-up", "order": i})
        if i < 5:
            s.line(x + cw + 4, 295, x + cw + gap - 4, 295, BLUE, 2, march=True)
    s.line(X0 + 3 * (cw + gap) + cw / 2, 400, X0 + 2 * (cw + gap) + cw / 2, 400, BLUE, 2, dashed=True)
    s.text(X0 + 2 * (cw + gap), 410, cw * 2 + gap, 30, "리뷰와 수정은 여러 번 반복", 16, True, BLUE, align="center")
    s.code(X0, 470, W, 180, """$ git push -u origin feature/login
...
remote: To create a merge request for feature/login, visit:
remote:   https://gitlab.example.com/team/report/-/merge_requests/new?merge_request[source_branch]=feature/login""", 16)
    S.append(s)

    s = Slide("mr-write", "좋은 MR은 리뷰어가 맥락 없이도 이해할 수 있습니다. 무엇을, 왜, 어떻게 확인했는지 세 가지를 적고, 아직 작업 중이면 Draft로 열어 둡니다. MR은 작을수록 리뷰가 빠릅니다.")
    s.page("MR 작성법", "설명에는 " + blue("무엇을, 왜, 확인 방법") + " 세 가지")
    s.code(X0, BODY_Y + 8, 560, 500, """제목: 로그인 실패 시 오류 문구 표시

## 무엇을
- 비밀번호 오류 시 안내 문구 표시
- 5회 실패 시 잠금 안내

## 왜
- 실패 원인을 몰라 문의 증가 (#42)

## 확인 방법
- 잘못된 비밀번호로 로그인 시도
- 화면 캡처 첨부

Closes #42""", 17, lh=1.45)
    s.table(X0 + 592, BODY_Y + 8, 560, 330, [
        ["항목", "기준"],
        ["크기", "한 MR에 한 가지 목적, 변경 400줄 안쪽 권장"],
        ["Draft", "작업 중이면 제목 앞 Draft: (merge 차단)"],
        ["Assignee", "MR 작성자 본인"],
        ["Reviewer", "리뷰할 사람 지정 (알림 발송)"],
        ["Closes #42", "merge 되면 이슈 42 자동 종료"],
    ], [1, 2.6], 17)
    s.card(X0 + 592, BODY_Y + 356, 560, 152, "명령으로 바로 MR 만들기",
           "한 줄 명령 (처음 올리는 브랜치)<br><code>git push -u -o merge_request.create -o merge_request.target=master origin feature/login</code>", 16)
    S.append(s)

    s = Slide("mr-review", "리뷰어는 Changes 탭에서 줄마다 코멘트를 남깁니다. 고칠 코드를 직접 제안하면 작성자가 버튼 하나로 반영할 수 있습니다. 모든 스레드가 해결되고 승인되면 merge 합니다.")
    s.page("리뷰하는 법", "코멘트보다 " + blue("수정 제안(suggestion)") + "이 반영이 빠름")
    s.rect(X0, BODY_Y + 8, 620, 500, MIST, LINE, 1, 8)
    s.text(X0 + 20, BODY_Y + 20, 580, 28, "Changes 탭 (화면 예시)", 16, True, SUB)
    for i, (ln, code, kind) in enumerate([("12", "def login(user, pw):", " "), ("13", "    if not check(user, pw):", " "),
                                          ("14", "        return None", "-"), ("14", "        raise LoginError(\"비밀번호 오류\")", "+")]):
        y = BODY_Y + 60 + i * 34
        if kind != " ":
            s.rect(X0 + 16, y, 588, 32, "#FBE3E6" if kind == "-" else "#E3F4E8", "none", 0, 2)
        s.text(X0 + 24, y + 2, 576, 30, f"{ln} {kind} {_e(code)}", 16, font=MONO)
    s.rect(X0 + 40, BODY_Y + 210, 560, 280, WHITE, BLUE, 2, 8)
    s.text(X0 + 60, BODY_Y + 222, 520, 30, "리뷰어 코멘트", 16, True, BLUE)
    s.text(X0 + 60, BODY_Y + 254, 520, 50, "오류 문구는 상수로 빼면 어떨까요?", 18)
    s.code(X0 + 60, BODY_Y + 300, 520, 120, """```suggestion
        raise LoginError(MSG_BAD_PASSWORD)
```""", 15)
    s.rect(X0 + 60, BODY_Y + 436, 180, 38, BLUE, r=6)
    s.text(X0 + 60, BODY_Y + 436, 180, 38, "Apply suggestion", 15, True, WHITE, align="center", valign="middle")
    s.table(X0 + 652, BODY_Y + 8, 500, 500, [
        ["기능", "쓰는 법"],
        ["줄 코멘트", "줄 번호 옆 말풍선 클릭"],
        ["여러 줄 선택", "줄 번호를 끌어서 범위 지정"],
        ["수정 제안", "코멘트 창의 Insert suggestion 버튼"],
        ["스레드 해결", "반영 후 Resolve thread"],
        ["승인", "MR 위젯의 Approve 버튼"],
        ["리뷰 묶어 보내기", "Start a review, Add to review 후 오른쪽 위 Your review에서 제출"],
    ], [1.2, 2], 17)
    S.append(s)

    s = Slide("mr-blocked", "승인을 받았는데도 Merge 버튼이 눌리지 않을 때가 있습니다. MR 화면 아래 merge 위젯에 이유가 적혀 있으니 위에서부터 차례로 확인합니다.")
    s.page("Merge 버튼이 안 눌릴 때", "MR 화면 " + blue("merge 위젯의 안내 문구") + "부터 확인")
    s.table(X0, BODY_Y + 8, W, 420, [
        ["확인 순서", "원인", "해결"],
        ["1. Draft", "제목 앞 Draft: 상태", "Mark as ready"],
        ["2. 충돌", "master와 같은 곳을 고침", "충돌 해결 후 push (3절)"],
        ["3. 파이프라인", "실패, 실행 중, 또는 필요한 파이프라인이 없음", "실패한 job 로그 확인 후 수정 push"],
        ["4. 스레드", "해결 안 된 리뷰 코멘트", "반영 후 Resolve thread"],
        ["5. 승인", "필요 승인 수 부족", "리뷰어에게 요청"],
        ["6. 권한", "보호 브랜치 merge 권한 없음", "Maintainer에게 merge 요청"],
    ], [1.3, 2.6, 2.6], 17)
    s.text(X0, BODY_Y + 448, W, 60, "웹에서 Apply suggestion으로 고쳤다면 소스 브랜치가 앞으로 감: 내 PC에서는 <code>git pull</code> 후 작업", 18, lh=1.45)
    S.append(s)

    # ---------- 03 충돌 ----------
    S.append(section("sec3", "03", "충돌 해결", "같은 줄을 두 사람이 고쳤을 때",
                     "세 번째 절은 충돌입니다. 충돌은 사고가 아니라 Git이 어느 쪽을 택할지 사람에게 묻는 것입니다."))

    s = Slide("cf-why", "같은 파일이라도 떨어진 다른 줄을 고치면 보통 Git이 알아서 합칩니다. 같은 줄을 서로 다르게 고친 경우가 대표적인 충돌이고, 바로 붙은 줄이나 한쪽은 수정하고 다른 쪽은 지운 경우도 충돌합니다. 이때 Git은 멈추고 사람이 고르기를 기다립니다.")
    s.page("충돌이 생기는 경우", "Git이 자동으로 합칠 수 없을 때. 대표는 " + blue("같은 줄을 서로 다르게 수정"))
    s.code(X0 + 396, BODY_Y + 8, 360, 130, """# 원래 (master)
TIMEOUT = 30""", 20)
    s.line(X0 + 470, BODY_Y + 140, X0 + 200, BODY_Y + 210, DARK, 2)
    s.line(X0 + 680, BODY_Y + 140, X0 + 950, BODY_Y + 210, DARK, 2)
    s.code(X0, BODY_Y + 216, 520, 130, """# 팀원 (master에 먼저 merge)
TIMEOUT = 60""", 20)
    s.code(X0 + 632, BODY_Y + 216, 520, 130, """# 나 (feature/login)
TIMEOUT = 10""", 20)
    s.line(X0 + 260, BODY_Y + 350, X0 + 520, BODY_Y + 410, ORANGE, 3)
    s.line(X0 + 892, BODY_Y + 350, X0 + 632, BODY_Y + 410, ORANGE, 3)
    s.rect(X0 + 376, BODY_Y + 412, 400, 70, WHITE, ORANGE, 3, 10)
    s.text(X0 + 376, BODY_Y + 412, 400, 70, "CONFLICT: 어느 쪽?", 24, True, align="center", valign="middle")
    s.text(X0, BODY_Y + 420, 360, 100, "떨어진 다른 줄: 보통 자동으로 합쳐짐<br>붙어 있는 줄, 수정과 삭제, 바이너리 파일: 충돌 가능", 16, color=SUB)
    S.append(s)

    s = Slide("cf-mark", "이 그림은 feature/login 브랜치에서 git merge origin/master 를 실행한 장면입니다. 위쪽이 지금 내 브랜치, 아래쪽이 합치려는 쪽입니다. rebase 중에는 위아래 의미가 반대이니 주의합니다. 표시 세 줄을 지우고 남길 내용만 남긴 뒤 add, commit 하면 해결입니다.")
    s.page("충돌 표시 읽기", "표시 세 줄(" + blue("&lt;&lt;&lt;&lt;&lt;&lt;&lt;, =======, &gt;&gt;&gt;&gt;&gt;&gt;&gt;") + ")을 지우고 남길 내용만 남김")
    s.code(X0, BODY_Y + 8, 640, 300, """API_URL = "https://api.example.com"
<<<<<<< HEAD
TIMEOUT = 10
=======
TIMEOUT = 60
>>>>>>> master
RETRY = 3""", 20, lh=1.6)
    for i, (y, h, b) in enumerate([(BODY_Y + 46, "HEAD: 지금 내 브랜치", "내가 고친 내용"),
                                    (BODY_Y + 110, "=======: 구분선", "위와 아래를 나누는 선"),
                                    (BODY_Y + 174, "master: 합치려는 쪽", "팀원이 고친 내용")]):
        s.line(X0 + 400, y + 22, X0 + 680, y + 22, BLUE, 2, False)
        s.rect(X0 + 684, y - 4, 468, 56, MIST, "none", 0, 8)
        s.text(X0 + 700, y, 440, 26, h, 18, True)
        s.text(X0 + 700, y + 26, 440, 24, b, 15, color=SUB)
    s.text(X0, BODY_Y + 330, 300, 30, "해결 후 파일", 20, True)
    s.code(X0, BODY_Y + 366, 640, 140, """API_URL = "https://api.example.com"
TIMEOUT = 60      # 팀원과 협의해 60으로
RETRY = 3""", 19)
    s.code(X0 + 684, BODY_Y + 366, 468, 140, """git add config.py
git merge --continue   # 또는 git commit
# 그만두기: git merge --abort
# rebase 중이면 git rebase --continue""", 17)
    S.append(s)

    s = Slide("cf-tool", "VS Code는 충돌 부분 위에 버튼을 띄워 줍니다. 어느 쪽을 남길지 누르면 표시가 자동으로 지워집니다. 단순한 충돌은 GitLab MR 화면의 Resolve conflicts 버튼으로도 해결할 수 있습니다.")
    s.page("도구로 충돌 해결", "VS Code 버튼 또는 GitLab " + blue("Resolve conflicts"))
    s.rect(X0, BODY_Y + 8, 620, 300, MIST, LINE, 1, 8)
    s.text(X0 + 20, BODY_Y + 20, 580, 26, "VS Code 편집 화면", 16, True, SUB)
    s.text(X0 + 20, BODY_Y + 56, 580, 26, "Accept Current | Accept Incoming | Accept Both | Compare", 14, color=BLUE)
    s.rect(X0 + 20, BODY_Y + 86, 580, 64, "#E3F4E8", "none", 0, 2)
    s.text(X0 + 30, BODY_Y + 90, 560, 60, "&lt;&lt;&lt;&lt;&lt;&lt;&lt; HEAD (Current Change)<br>TIMEOUT = 10", 16, font=MONO, lh=1.5)
    s.rect(X0 + 20, BODY_Y + 152, 580, 64, BLUE_PALE, "none", 0, 2)
    s.text(X0 + 30, BODY_Y + 156, 560, 60, "TIMEOUT = 60<br>&gt;&gt;&gt;&gt;&gt;&gt;&gt; master (Incoming Change)", 16, font=MONO, lh=1.5)
    s.text(X0 + 20, BODY_Y + 236, 580, 60, "복잡한 충돌: 오른쪽 아래 Resolve in Merge Editor로 3단 비교 화면", 16, color=SUB)
    s.table(X0 + 652, BODY_Y + 8, 500, 300, [
        ["버튼", "결과"],
        ["Accept Current", "내 쪽(HEAD) 남김"],
        ["Accept Incoming", "합치려는 쪽 남김"],
        ["Accept Both", "둘 다 남김 (직접 정리)"],
        ["Compare", "좌우 비교 화면"],
    ], [1.2, 1.6], 17)
    s.card(X0, BODY_Y + 326, W, 190, "충돌 줄이는 습관",
           "- 작업 시작 전과 MR 올리기 전에 master 최신 내용을 내 브랜치에 반영 (<code>git fetch</code>, <code>git merge origin/master</code>)<br>"
           "- MR을 작게, 오래 열어 두지 않기 (브랜치 수명 며칠 이내), 같은 파일을 크게 고칠 때는 미리 공유<br>"
           "- 웹에서 Resolve conflicts, Apply suggestion을 썼으면 내 PC 브랜치는 <code>git pull</code>로 갱신 후 작업", 17)
    S.append(s)

    s = Slide("cf-lab", "둘씩 짝을 지어 충돌을 직접 만들어 보는 실습입니다. 같은 시작점에서 같은 줄을 서로 다르게 고치고, 한 사람의 MR을 먼저 merge 한 뒤 다른 사람이 해결합니다.")
    s.page("충돌 실습 순서", "같은 시작점, 같은 줄, " + blue("먼저 merge 할 사람") + "을 정하고 시작")
    steps = [("A, B", "같은 master에서 각자 브랜치<br>같은 줄을 다른 값으로"), ("A", "MR 올리고<br>먼저 merge"),
             ("B", "<code>git fetch</code><br><code>git merge origin/master</code><br>충돌 발생"), ("B", "<code>git status</code><br>표시 정리, 테스트"),
             ("B", "<code>git add</code><br><code>git merge --continue</code><br>push, MR merge")]
    cw = (W - 4 * 24) // 5
    for i, (who, b) in enumerate(steps):
        x = X0 + i * (cw + 24)
        s.card(x, BODY_Y + 8, cw, 250, f"{i + 1}. {who}", b, 16, dark=(i == 2), fx={"enter": "fade-up", "order": i})
        if i < 4:
            s.line(x + cw + 2, BODY_Y + 130, x + cw + 22, BODY_Y + 130, BLUE, 2)
    s.card(X0, BODY_Y + 282, W, 226, "막히면",
           "- 진행 중인 merge 취소: <code>git merge --abort</code> (merge 시작 전 상태로)<br>"
           "- 어떤 파일이 충돌인지: <code>git status</code>의 both modified<br>"
           "- 해결 뒤 확인: <code>git diff --staged</code>로 최종 내용, 표시(&lt;&lt;&lt;&lt;&lt;&lt;&lt;)가 남지 않았는지", 18)
    S.append(s)

    # ---------- 04 merge squash rebase ----------
    S.append(section("sec4", "04", "merge, squash, rebase", "같은 결과, 다른 이력 모양",
                     "네 번째 절은 브랜치를 합치는 세 방식입니다. 코드 결과는 같고 이력의 모양만 다릅니다."))

    s = Slide("mg-3", "같은 feature 브랜치를 세 방식으로 합친 결과입니다. merge는 갈래가 그대로 남고, squash는 커밋 하나로 압축되고, rebase는 일렬로 다시 붙습니다. GitLab에서는 프로젝트 설정의 Merge method와 Squash 옵션으로 정합니다.")
    s.page("합치는 세 방식", "보통 코드 결과는 같고 " + blue("이력 모양") + "이 다름")
    cw = (W - 64) // 3
    for c, (name, desc) in enumerate([("merge commit", "갈래와 커밋이 모두 남음<br>누가 언제 합쳤는지 명확"),
                                       ("squash", "브랜치 커밋을 하나로 압축<br>master 이력이 깔끔"),
                                       ("fast-forward (rebase 후)", "브랜치 커밋을 master 끝에 다시 붙임<br>일직선, 해시가 바뀜")]):
        x0 = X0 + c * (cw + 32)
        s.rect(x0, BODY_Y + 8, cw, 320, MIST, LINE, 1, 10)
        s.text(x0 + 16, BODY_Y + 20, cw - 32, 30, name, 21, True, align="center")
        y = BODY_Y + 220
        if c == 0:
            pts = [(x0 + 40, y), (x0 + 110, y), (x0 + 300, y)]
            fs = [(x0 + 170, y - 90), (x0 + 240, y - 90)]
            edge(s, pts[0], pts[1], d=26); edge(s, pts[1], pts[2], d=26)
            edge(s, pts[1], fs[0], BLUE, d=26); edge(s, fs[0], fs[1], BLUE, d=26); edge(s, fs[1], pts[2], BLUE, d=26)
            for p in pts[:2]:
                node(s, *p, "old", d=26)
            node(s, *pts[2], "master", d=30)
            for p in fs:
                node(s, *p, "feat", d=26)
        elif c == 1:
            pts = [(x0 + 40, y), (x0 + 120, y), (x0 + 220, y)]
            edge(s, pts[0], pts[1], d=26); edge(s, pts[1], pts[2], d=26)
            node(s, *pts[0], "old", d=26); node(s, *pts[1], "old", d=26); node(s, *pts[2], "feat", d=30)
            s.text(x0 + 150, y - 70, 160, 30, "f1+f2 → 1개", 15, True, BLUE, align="center")
            s.line(x0 + 225, y - 40, x0 + 222, y - 22, BLUE, 2)
        else:
            pts = [(x0 + 40, y), (x0 + 110, y), (x0 + 180, y), (x0 + 250, y)]
            for i in range(3):
                edge(s, pts[i], pts[i + 1], d=26)
            node(s, *pts[0], "old", d=26); node(s, *pts[1], "old", d=26)
            node(s, *pts[2], "new", d=26); node(s, *pts[3], "new", d=26)
            s.text(x0 + 130, y - 70, 180, 30, "f1', f2' (새 해시)", 15, True, BLUE, align="center")
        s.text(x0 + 16, BODY_Y + 260, cw - 32, 60, desc, 16, color=SUB, align="center", lh=1.4)
    s.table(X0, BODY_Y + 344, W, 164, [
        ["GitLab 설정", "Settings > Merge requests: Merge method (Merge commit, semi-linear, Fast-forward)와 Squash 옵션은 따로 설정"],
        ["팀 기준", "GitLab 기본값 Merge commit + Squash 권장: MR 하나가 squash 커밋 1개와 merge 커밋으로 남음"],
    ], [1, 3.2], 17, bold_first=True)
    S.append(s)

    s = Slide("rebase-rule", "rebase는 커밋을 새로 만들어 해시가 바뀝니다. 그래서 다른 사람이 이미 받아 간 브랜치를 rebase 하면 그 사람의 이력과 어긋납니다. 혼자 쓰는 내 브랜치에서만 씁니다.")
    s.page("rebase 사용 규칙", blue("내 브랜치에서만") + ", 이미 공유한 브랜치에는 금지")
    s.card(X0, BODY_Y + 8, 560, 250, "괜찮은 경우",
           "- 아직 아무도 받지 않은 내 작업 브랜치<br>- MR 올리기 전에 master 최신 위로 옮기기<br>&nbsp;&nbsp;<code>git rebase master</code><br>- pull 할 때 불필요한 merge 커밋 피하기<br>&nbsp;&nbsp;<code>git pull --rebase</code>", 19)
    s.card(X0 + 592, BODY_Y + 8, 560, 250, "금지",
           "- master 같은 공유 브랜치<br>- 다른 사람이 함께 커밋하는 브랜치<br>- 이미 리뷰 중인 MR 브랜치 (팀 합의 시 예외)", 19, dark=True)
    s.code(X0, BODY_Y + 280, W, 228, """git switch feature/login
git fetch origin
git rebase origin/master        # 충돌 나면 해결 후 git add, git rebase --continue
                              # 그만두려면 git rebase --abort
git push -u origin feature/login   # 아직 안 올린 브랜치면 일반 push
# 이미 올린 브랜치를 rebase 했다면: git push --force-with-lease (--force 대신)""", 17)
    S.append(s)

    # ---------- 05 이력 살펴보기 ----------
    S.append(section("sec5", "05", "이력 살펴보기", "stash, log, diff, blame",
                     "다섯 번째 절은 이력을 살펴보는 도구입니다. 하던 작업을 잠시 치워 두는 stash도 함께 봅니다."))

    s = Slide("stash", "작업하던 중에 급한 수정 요청이 오면, 커밋하기 애매한 변경을 stash로 잠시 치워 둡니다. 다른 브랜치에서 일을 마치고 돌아와 pop 하면 그대로 돌아옵니다.")
    s.page("stash: 하던 작업 잠시 치우기", "커밋하기 애매한 변경을 " + blue("서랍에 넣어 두고") + " 다른 브랜치로 이동")
    steps = [("1", "작업 중", "feature/login 에서<br>파일 수정 중"), ("2", "stash", "<code>git stash push -u -m \"로그인 작업중\"</code>"),
             ("3", "급한 수정", "<code>git switch -c fix/urgent origin/master</code><br>수정, 커밋, push, MR"), ("4", "복귀", "<code>git switch feature/login</code><br><code>git stash pop</code>")]
    cw = (W - 3 * 40) // 4
    for i, (n, h, b) in enumerate(steps):
        x = X0 + i * (cw + 40)
        s.card(x, BODY_Y + 8, cw, 240, f"{n}. {h}", b, 17, dark=(i == 1), fx={"enter": "fade-up", "order": i})
        if i < 3:
            s.line(x + cw + 4, BODY_Y + 128, x + cw + 36, BODY_Y + 128, BLUE, 2, march=True)
    s.table(X0, BODY_Y + 272, W, 236, [
        ["명령", "뜻"],
        ["<code>git stash push -u -m \"메모\"</code>", "변경 치우기 (-u: 새 파일 포함, 기본은 새 파일 제외)"],
        ["<code>git stash list</code>", "치워 둔 목록 (stash@{0}이 가장 최근)"],
        ["<code>git stash pop</code>", "가장 최근 것을 꺼내고 목록에서 삭제 (충돌 나면 목록에 남음)"],
        ["<code>git stash apply 'stash@{1}'</code>", "특정 항목을 꺼내되 목록에는 남김 (PowerShell은 따옴표 필요)"],
    ], [1.6, 2.4], 17, bold_first=False)
    S.append(s)

    s = Slide("history", "이력을 보는 네 가지 명령입니다. log는 커밋 목록, diff는 차이, show는 커밋 하나의 내용, blame은 줄마다 누가 마지막으로 고쳤는지 보여 줍니다. GitLab 화면에도 같은 기능이 있습니다.")
    s.page("log, diff, show, blame", "명령과 " + blue("GitLab 화면") + " 모두에서 같은 정보 확인 가능")
    s.code(X0, BODY_Y + 8, 560, 300, """$ git log --oneline --graph -6
*   9f8e7d6 Merge branch 'feature/login'
|\\
| * f2b3c4d 로그인 실패 문구 추가
| * f1a2b3c 로그인 화면 추가
* | d4e5f6a 차트 축 단위 수정
|/
* c3d4e5f 3장 매출 표 갱신""", 16, lh=1.45)
    s.table(X0 + 592, BODY_Y + 8, 560, 500, [
        ["명령", "보여 주는 것", "GitLab"],
        ["<code>git log --oneline --graph</code>", "커밋 목록과 갈래", "Code > Repository graph"],
        ["<code>git diff</code>", "add 전 변경", "-"],
        ["<code>git diff --staged</code>", "add 한 변경", "-"],
        ["<code>git diff origin/master...feature/login</code>", "브랜치가 바꾼 내용 (MR 기준)", "Code > Compare revisions"],
        ["<code>git show f2b3c4d</code>", "커밋 하나의 내용", "Code > Commits > 커밋"],
        ["<code>git blame -L 10,20 app.py</code>", "줄별 마지막 수정자", "파일 화면 > Blame"],
        ["<code>git log -p -- app.py</code>", "파일 하나의 변경 이력", "파일 화면 > History"],
    ], [2.2, 1.6, 1.8], 15, bold_first=False)
    s.card(X0, BODY_Y + 328, 560, 180, "자주 쓰는 log 옵션",
           "<code>--author=\"홍길동\"</code> 작성자<br><code>--since=\"2 weeks ago\"</code> 기간<br><code>--grep=\"로그인\"</code> 메시지 검색", 17)
    S.append(s)

    # ---------- 06 이슈 ----------
    S.append(section("sec6", "06", "이슈 연동", "할 일, 커밋, MR을 하나로 잇기",
                     "여섯 번째 절은 이슈입니다. 이슈 번호를 커밋과 MR에 적으면 GitLab이 서로를 연결해 줍니다."))

    s = Slide("issue", "이슈에서 시작해 MR로 끝나는 흐름입니다. MR 설명에 Closes와 이슈 번호를 적으면 master에 merge 될 때 이슈가 자동으로 닫힙니다. 번호만 적으면 연결만 되고 닫히지는 않습니다.")
    s.page("이슈에서 MR까지", "MR 설명의 " + blue("Closes #42") + ": 기본 브랜치에 merge 되면 이슈 자동 종료")
    items = [("이슈 #42", "로그인 실패 원인 안내 필요<br>라벨: bug, 담당: 홍길동", MIST),
             ("MR !17", "설명에 Closes #42<br>커밋 메시지에 #42 언급", BLUE_PALE),
             ("merge", "master 반영", MIST),
             ("이슈 #42 Closed", "자동 종료, MR 링크 기록", INK)]
    cw = (W - 3 * 48) // 4
    for i, (h, b, bg) in enumerate(items):
        x = X0 + i * (cw + 48)
        dark = bg == INK
        s.rect(x, 200, cw, 150, bg, "none" if dark else LINE, 1, 10, fx={"enter": "fade-up", "order": i})
        s.text(x + 14, 214, cw - 28, 30, h, 21, True, WHITE if dark else INK, align="center", fx={"enter": "fade-up", "order": i})
        s.text(x + 14, 256, cw - 28, 80, b, 16, color=WHITE if dark else SUB, align="center", fx={"enter": "fade-up", "order": i})
        if i < 3:
            s.line(x + cw + 4, 275, x + cw + 44, 275, BLUE, 2, march=True)
    s.table(X0, 376, W, 276, [
        ["표기", "뜻", "예"],
        ["<code>#42</code>", "이슈 42 연결 (닫지 않음)", "커밋 메시지: 오류 문구 정리 #42"],
        ["<code>Closes #42</code>, <code>Fixes #42</code>", "기본 브랜치에 merge 되면 이슈 종료", "MR 설명 끝에 한 줄"],
        ["<code>!17</code>", "MR 17 연결", "이슈 코멘트: !17 에서 처리 중"],
        ["<code>@아이디</code>", "사람 호출 (알림)", "@gildong 확인 부탁"],
        ["라벨, 마일스톤", "분류와 기한 묶음", "bug, 12월 배포"],
    ], [1.6, 2.2, 2.4], 17, bold_first=False)
    S.append(s)

    s = Slide("board", "Plan 메뉴의 Issue boards는 라벨을 기준으로 이슈를 칸반으로 보여 줍니다. 카드를 옆 칸으로 끌면 라벨이 바뀝니다. 팀 회의 때 이 화면을 함께 보면 진행 상황 공유가 쉽습니다.")
    s.page("Issue board로 진행 관리", "라벨 칸으로 끌면 라벨 변경, " + blue("Closed로 끌면 이슈 종료"))
    cols = [("Open", ["#51 SEM 이미지 업로드", "#53 권한 오류 문구"]), ("To Do", ["#48 차트 축 단위"]),
            ("Doing", ["#42 로그인 실패 안내"]), ("Closed", ["#40 설치 문서", "#39 표 서식"])]
    cw = (W - 3 * 24) // 4
    for i, (h, cards) in enumerate(cols):
        x = X0 + i * (cw + 24)
        s.rect(x, BODY_Y + 8, cw, 420, MIST, LINE, 1, 10)
        s.text(x + 16, BODY_Y + 20, cw - 32, 30, h, 20, True, BLUE if h == "Doing" else INK)
        for j, c in enumerate(cards):
            s.rect(x + 14, BODY_Y + 64 + j * 96, cw - 28, 80, WHITE, BLUE if h == "Doing" else LINE, 2 if h == "Doing" else 1, 8)
            s.text(x + 28, BODY_Y + 76 + j * 96, cw - 56, 60, c, 17)
    s.line(X0 + 2 * (cw + 24) - 120, BODY_Y + 330, X0 + 2 * (cw + 24) + 60, BODY_Y + 330, BLUE, 2, march=True)
    s.text(X0 + 2 * (cw + 24) - 220, BODY_Y + 344, 360, 26, "끌어서 이동 = 라벨 변경", 16, True, BLUE, align="center")
    s.text(X0, BODY_Y + 448, W, 60, "Plan > Issue boards. To Do, Doing은 라벨 칸, Open과 Closed는 상태 칸 (Closed로 옮기면 실제로 닫힘). 그룹 보드는 여러 프로젝트 이슈를 한 화면에", 18, lh=1.45)
    S.append(s)

    # ---------- 07 되돌리기 ----------
    S.append(section("sec7", "07", "되돌리기 심화", "revert와 reset의 차이",
                     "일곱 번째 절은 되돌리기 심화입니다. 이미 push 한 커밋을 되돌릴 때 무엇을 써야 하는지가 핵심입니다."))

    s = Slide("rv-rs", "reset은 브랜치 이름표를 과거로 옮겨서 뒤의 커밋을 이력에서 없앱니다. revert는 문제 커밋을 반대로 적용하는 새 커밋을 하나 더 만듭니다. 이미 공유한 이력에는 revert만 씁니다.")
    s.page("revert와 reset", "push 한 커밋은 " + blue("revert") + " (이력에 기록), push 전 커밋만 reset")
    for c, (name, sub) in enumerate([("reset: 이름표를 과거로", "C 이후 이력이 사라진 것처럼 보임"),
                                      ("revert: 되돌리는 커밋 추가", "이력은 그대로, 취소 기록이 남음")]):
        x0 = X0 + c * (W // 2 + 16)
        cw = W // 2 - 16
        s.rect(x0, BODY_Y + 8, cw, 320, MIST, LINE, 1, 10)
        s.text(x0 + 20, BODY_Y + 20, cw - 40, 30, name, 22, True, BLUE if c else INK)
        s.text(x0 + 20, BODY_Y + 54, cw - 40, 26, sub, 16, color=SUB)
        y = BODY_Y + 190
        xs = [x0 + 60 + i * 110 for i in range(5 if c else 4)]
        for i in range(len(xs) - 1):
            edge(s, (xs[i], y), (xs[i + 1], y), GRAY if (c == 0 and i >= 2) else DARK, d=34, dashed=(c == 0 and i >= 2))
        for i, x in enumerate(xs):
            kind = "ghost" if (c == 0 and i == 3) else ("feat" if (c == 1 and i == 4) else "old")
            node(s, x, y, kind, d=34, label=["A", "B", "C", "D", "D⁻¹"][i])
        tag(s, xs[2] if c == 0 else xs[4], y - 80, "master", w=80)
        if c == 0:
            s.text(xs[3] - 60, y + 50, 120, 26, "D 사라짐", 15, True, ORANGE, align="center")
        else:
            s.text(xs[4] - 80, y + 50, 160, 26, "D를 취소한 커밋", 15, True, BLUE, align="center")
    s.table(X0, BODY_Y + 344, W, 164, [
        ["구분", "reset", "revert"],
        ["명령", "<code>git reset --mixed HEAD~1</code>", "<code>git revert d4e5f6a</code>"],
        ["쓰는 때", "push 전, 내 PC에서만 정리", "이미 push 한 커밋 (보호된 master이면 되돌리기 브랜치에서 실행 후 MR)"],
    ], [1, 3, 3], 17)
    S.append(s)

    s = Slide("reset-mode", "reset에는 세 가지 강도가 있습니다. soft와 mixed는 파일 내용은 그대로 두고 커밋만 취소합니다. hard는 파일 변경까지 지워서 복구가 어렵습니다. 기본값은 mixed입니다.")
    s.page("reset의 세 강도", blue("--hard는 파일 변경까지 삭제") + ": 실행 전 git status 확인")
    s.table(X0, BODY_Y + 8, W, 300, [
        ["옵션", "커밋", "스테이징", "작업 폴더 파일", "쓰는 때"],
        ["<code>--soft</code>", "취소", "유지", "유지", "커밋 몇 개를 하나로 다시 묶고 싶을 때"],
        ["<code>--mixed</code> (기본)", "취소", "취소", "유지", "커밋도 add도 다시 하고 싶을 때"],
        ["<code>--hard</code>", "취소", "취소", "<b>대상 커밋 내용으로 덮어씀</b>", "변경을 완전히 버릴 때 (주의)"],
    ], [1.4, 0.8, 1, 1.4, 3.2], 18)
    s.rect(X0, BODY_Y + 330, W, 178, INK, r=10)
    s.text(X0 + 28, BODY_Y + 346, W - 56, 150,
           "실수로 reset --hard 했다면: 커밋했던 내용은 <code>git reflog</code>로 되살릴 수 있음 (고급 과정)<br>"
           "커밋하지 않은 변경은 복구 보장 안 됨<br>"
           "MR merge 되돌리기: MR 화면 Revert > Start a new merge request (보호된 master는 MR로)", 19, color=WHITE, lh=1.7)
    S.append(s)

    # ---------- 08 태그와 릴리스 ----------
    S.append(section("sec8", "08", "태그와 릴리스", "어느 커밋이 몇 번째 배포인지 표시",
                     "마지막 절은 태그와 릴리스입니다. 배포한 시점의 커밋에 이름을 붙여 두면 나중에 그 버전을 바로 찾을 수 있습니다."))

    s = Slide("tag", "태그는 움직이지 않는 이름표입니다. 브랜치 이름표는 커밋할 때마다 앞으로 가지만 태그는 처음 붙인 커밋에 머뭅니다. 기술적으로 옮길 수는 있지만 배포 태그는 옮기지 않는 것이 규칙입니다. 태그로 과거 버전을 보면 detached HEAD 상태가 되므로, 보기만 하고 git switch - 로 돌아옵니다. 버전 번호는 주, 부, 수 세 자리로 매깁니다.")
    s.page("태그: 고정된 이름표", "브랜치는 앞으로 이동, " + blue("태그는 그 커밋에 고정"))
    xs = [140, 290, 440, 590, 740, 890]
    for i in range(5):
        edge(s, (xs[i], 300), (xs[i + 1], 300))
    for i, x in enumerate(xs):
        node(s, x, 300, "master" if i == 5 else "old")
    for x, t in [(290, "v1.0.0"), (740, "v1.1.0")]:
        s.rect(x - 50, 216, 100, 34, BLUE, r=6)
        s.text(x - 50, 216, 100, 34, t, 16, True, WHITE, align="center", valign="middle", font=MONO)
        s.line(x, 252, x, 278, BLUE, 2)
    tag(s, 890, 340, "master", w=80)
    s.text(960, 280, 240, 60, "master는 계속 앞으로<br>태그는 제자리", 16, color=SUB)
    s.table(X0, 420, 560, 220, [
        ["자리", "올리는 경우", "예"],
        ["주 (MAJOR)", "이전과 호환 안 되는 변경", "1.4.2 → 2.0.0"],
        ["부 (MINOR)", "호환되는 기능 추가", "1.4.2 → 1.5.0"],
        ["수 (PATCH)", "호환되는 버그 수정", "1.4.2 → 1.4.3"],
    ], [1.2, 2, 1.4], 16)
    s.code(X0 + 592, 420, 560, 220, """git tag -a v1.1.0 배포커밋해시 -m "12월 배포"
git push origin v1.1.0
git tag                       # 목록
git switch --detach v1.0.0    # 그 버전 보기
git switch -                  # 원래 브랜치로
# detached 상태 커밋은 브랜치에 안 이어짐
# 고칠 거면 git switch -c fix/v1.0.0 v1.0.0""", 15)
    S.append(s)

    s = Slide("release", "GitLab 릴리스는 태그에 설명과 첨부 파일을 붙인 배포 기록입니다. 무엇이 바뀌었는지 사용자에게 알리는 문서 역할을 합니다. Deploy 메뉴의 Releases에서 만듭니다. 릴리스는 게시 기록이고, 실제 서버 배포 성공 여부는 Operate 메뉴의 Environments에서 확인합니다.")
    s.page("GitLab 릴리스", "Deploy > Releases: 태그 + " + blue("변경 내역 + 첨부") + "로 배포 기록")
    s.rect(X0, BODY_Y + 8, 620, 500, MIST, LINE, 1, 10)
    s.text(X0 + 24, BODY_Y + 24, 572, 36, "v1.1.0  12월 배포", 24, True)
    s.text(X0 + 24, BODY_Y + 66, 572, 26, "Tag v1.1.0  |  2026-12-15", 15, color=SUB, font=MONO)
    s.text(X0 + 24, BODY_Y + 110, 572, 260, "<b>새 기능</b><br>- SEM 이미지 업로드 (!21)<br>- 로그인 실패 안내 (!17)<br><br><b>수정</b><br>- 차트 축 단위 오류 (!19)", 18, lh=1.55)
    s.rect(X0 + 24, BODY_Y + 400, 572, 80, WHITE, LINE, 1, 8)
    s.text(X0 + 40, BODY_Y + 400, 540, 80, "Assets: 설치 파일, 사용 설명서 링크", 17, valign="middle")
    s.card(X0 + 652, BODY_Y + 8, 500, 280, "만드는 순서",
           "1. Deploy > Releases > New release<br>2. 기존 태그 선택 또는 새 태그 생성<br>3. 제목, 변경 내역 (MR 번호 !번호)<br>4. 첨부 링크 추가 후 Create release", 18)
    s.card(X0 + 652, BODY_Y + 308, 500, 200, "팀 운영 제안",
           "- 배포할 때마다 릴리스 작성<br>- 변경 내역은 MR 제목을 그대로 사용<br>- 새 기능, 수정 두 묶음으로 작성", 18)
    S.append(s)

    # ---------- 요약 ----------
    s = Slide("cheat", "중급 명령 요약입니다. cheatsheet.md에 같은 내용이 있습니다.")
    s.page("중급 명령어 요약", "브랜치, MR, 충돌, 되돌리기의 " + blue("자주 쓰는 명령"))
    s.table(X0, BODY_Y + 8, W, 500, [
        ["하고 싶은 일", "명령", "하고 싶은 일", "명령"],
        ["브랜치 만들고 이동", "<code>git switch -c 이름</code>", "하던 작업 치우기", "<code>git stash push -u</code>"],
        ["브랜치 이동", "<code>git switch 이름</code>", "치운 작업 꺼내기", "<code>git stash pop</code>"],
        ["브랜치 처음 올리기", "<code>git push -u origin 이름</code>", "이력 그래프", "<code>git log --oneline --graph</code>"],
        ["master 내용 반영", "<code>git fetch</code>, <code>git merge origin/master</code>", "줄별 작성자", "<code>git blame 파일</code>"],
        ["내 브랜치 정리", "<code>git rebase origin/master</code>", "push 한 커밋 취소", "<code>git revert 해시</code>"],
        ["충돌 해결 후", "<code>git add 파일</code>, <code>git commit</code>", "push 전 커밋 취소", "<code>git reset HEAD~1</code>"],
        ["브랜치 삭제", "<code>git branch -d 이름</code>", "태그 붙이고 올리기", "<code>git tag -a v1.0.0</code>, <code>git push origin v1.0.0</code>"],
    ], [1.4, 2.2, 1.4, 2.6], 16)
    S.append(s)

    s = Slide("next", "중급은 여기까지입니다. 고급 과정은 이력을 정리하고 복구하는 도구와 GitLab CI/CD, 저장소 관리 설정을 다룹니다.")
    s.page("다음 단계: 고급 과정", "이력 정리와 복구, " + blue("자동화와 저장소 관리"))
    cw = (W - 64) // 3
    for i, (h, b) in enumerate([("이력 정리, 복구", "interactive rebase, cherry-pick,<br>bisect, reflog"),
                                ("자동화", "GitLab CI/CD 파이프라인,<br>pre-commit hook"),
                                ("저장소 관리", "LFS, 사고 대응,<br>권한과 보호 브랜치, 승인 규칙")]):
        s.card(X0 + i * (cw + 32), 230, cw, 240, h, b, 20, dark=(i == 1))
    s.text(X0, 520, W, 60, "실습 과제: 둘씩 짝지어 같은 줄을 고친 MR 두 개를 만들고 충돌 해결까지 진행", 22, True, align="center")
    S.append(s)

    write_deck(OUT, "Git 중급: 팀과 함께 쓰기", "Git 중급", S)


def _e(t):
    import html as h
    return h.escape(t, quote=False).replace(" ", "&nbsp;")


if __name__ == "__main__":
    build()
