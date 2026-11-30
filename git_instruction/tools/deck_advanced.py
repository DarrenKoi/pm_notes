# -*- coding: utf-8 -*-
"""고급 deck: 이력 정리와 복구, 자동화, 저장소 관리."""
from pathlib import Path

from bento_kit import *
from deck_intermediate import node, edge, tag

OUT = Path(__file__).resolve().parent.parent / "03-git-advanced.bento.html"


def chip_row(s, chips, y, morph_prefix):
    """커밋 칩 한 줄. chips: [(id, 메시지, kind)] kind: keep, drop, fix, new."""
    cw, gap = 200, 22
    total = len(chips) * cw + (len(chips) - 1) * gap
    x = X0 + (W - total) / 2
    for i, (cid, msg, kind) in enumerate(chips):
        fill, stroke, col = {"keep": (WHITE, INK, INK), "drop": (MIST, GRAY, SUB),
                             "fix": (MIST, ORANGE, INK), "new": (BLUE_PALE, BLUE, BLUE)}[kind]
        s.rect(x, y, cw, 84, fill, stroke, 2, 10, id=f"{morph_prefix}{cid}")
        s.text(x + 10, y, cw - 20, 84, msg, 18, True, col, align="center", valign="middle",
               id=f"{morph_prefix}{cid}-t", lh=1.3)
        if i:
            s.line(x - gap + 2, y + 42, x - 2, y + 42, DARK, 2, id=f"{morph_prefix}{cid}-a")
        x += cw + gap


def bisect_slide(sid, step, notes):
    titles = {0: ("bisect: 문제를 만든 커밋 찾기", "좋음과 나쁨 사이를 " + blue("반씩 잘라") + " 찾음"),
              1: ("bisect 1회차", "가운데 커밋 검사: 나쁨이면 " + blue("왼쪽 절반") + "에 원인"),
              2: ("bisect 2회차", "다시 가운데 검사: 좋음이면 " + blue("오른쪽 절반") + "에 원인"),
              3: ("bisect 결과", "16개 커밋을 " + blue("4번 검사") + "로 특정")}
    s = Slide(sid, notes, "none" if step == 0 else "morph")
    s.page(*titles[step])
    n, cw, gap = 16, 56, 12
    x0 = X0 + (W - (n * cw + (n - 1) * gap)) / 2
    lo, hi = {0: (0, 15), 1: (0, 7), 2: (4, 7), 3: (5, 5)}[step]
    tested = {0: {}, 1: {7: "bad"}, 2: {7: "bad", 3: "good"}, 3: {7: "bad", 3: "good", 5: "bad", 4: "good"}}[step]
    for i in range(n):
        x = x0 + i * (cw + gap)
        state = "good" if i == 0 else "bad" if i == 15 else tested.get(i)
        inside = lo <= i <= hi
        if state == "good":
            fill, stroke, col = BLUE, "none", WHITE
        elif state == "bad":
            fill, stroke, col = INK, "none", WHITE
        elif inside:
            fill, stroke, col = WHITE, INK, INK
        else:
            fill, stroke, col = MIST, "none", GRAY
        if step == 3 and i == 5:
            fill, stroke, col = INK, ORANGE, WHITE
        s.rect(x, 250, cw, 72, fill, stroke, 4 if (step == 3 and i == 5) else 2, 8, id=f"bs{i}")
        s.text(x, 250, cw, 72, str(i + 1), 18, True, col, align="center", valign="middle", id=f"bs{i}-t")
    s.text(x0 - 10, 336, 180, 26, "1: 좋음 (v1.2.0)", 15, True, BLUE, id="bs-good")
    s.text(x0 + 15 * (cw + gap) - 110, 336, 180, 26, "16: 나쁨 (지금)", 15, True, align="right", id="bs-bad")
    if step:
        pick = {1: 7, 2: 3, 3: 5}[step]
        px = x0 + pick * (cw + gap) + cw / 2
        s.line(px, 214, px, 246, ORANGE, 3, id="bs-arrow")
        s.text(px - 90, 180, 180, 30, "결과: 6번" if step == 3 else "검사", 17, True, align="center", id="bs-pick")
    code = {0: "git bisect start            # 작업 폴더를 깨끗이 한 뒤\ngit bisect bad              # 지금(16)은 문제 있음\ngit bisect good v1.2.0      # 이 버전(1)은 정상\n# 검사 중에는 detached HEAD: 여기서 커밋하지 않음",
            1: "# Git이 8번 커밋을 꺼내 줌 → 테스트\ngit bisect bad              # 8번도 문제 있음 → 원인은 2~8 사이",
            2: "# Git이 4번 커밋을 꺼내 줌 → 테스트\ngit bisect good             # 4번은 정상 → 원인은 5~8 사이",
            3: "# 6번 bad, 5번 good 표시 후\n6a7b8c9... is the first bad commit   (실제는 전체 해시)\ngit bisect reset            # 원래 브랜치로 복귀"}[step]
    s.code(X0, 400, 740, 180, code, 18, id="bs-code")
    s.card(X0 + 772, 400, 380, 240, "자동으로 돌리기",
           "검사 스크립트가 있으면<br><code>git bisect run 검사스크립트</code><br>종료 코드 0: 좋음, 125: 건너뜀, 그 밖의 1~127: 나쁨<br>검사할 수 없는 커밋은 <code>git bisect skip</code>", 17, id="bs-card")
    s.text(X0, 600, 740, 40, "파랑: 좋음&nbsp;&nbsp;&nbsp;검정: 나쁨&nbsp;&nbsp;&nbsp;흰색: 아직 후보&nbsp;&nbsp;&nbsp;회색: 후보에서 제외", 16, color=SUB, id="bs-legend")
    return s


def build():
    S = []
    S.append(cover("c", "GIT 고급  |  GitLab 기반", "Git 고급<br>이력 관리와 자동화",
                   "이력 정리, 복구, CI/CD, 사고 대응, 저장소 관리",
                   "Git 고급 과정입니다. 이력을 다시 쓰고 되살리는 도구, 그리고 GitLab의 자동화와 저장소 관리 설정을 다룹니다. 저장소 관리 담당자나 리뷰어 역할을 맡을 분이 대상입니다."))

    S.append(toc("toc", "고급 과정 구성", [
        ("01", "interactive rebase", "커밋 합치기, 메시지 고치기, 순서 바꾸기", "sec1"),
        ("02", "cherry-pick, bisect", "커밋 골라 옮기기, 원인 커밋 찾기", "sec2"),
        ("03", "reflog", "날린 커밋 되살리기", "sec3"),
        ("04", "GitLab CI/CD", ".gitlab-ci.yml, Runner, 파이프라인", "sec4"),
        ("05", "pre-commit hook", "커밋 전 자동 검사", "sec5"),
        ("06", "대용량 파일", "Git LFS와 저장소 크기 관리", "sec6"),
        ("07", "사고 대응", "비밀번호를 커밋했을 때", "sec7"),
        ("08", "저장소 관리", "권한, 보호 브랜치, 승인 규칙", "sec8"),
    ], "고급 목차입니다. 1절부터 3절은 개인 도구, 4절부터 8절은 팀 저장소 운영입니다."))

    # ---------- 01 interactive rebase ----------
    S.append(section("sec1", "01", "interactive rebase", "MR 올리기 전에 커밋을 읽기 좋게 정리",
                     "첫 절은 interactive rebase입니다. 작업 중에 생긴 wip, 오타 수정 같은 커밋을 MR 올리기 전에 정리하는 도구입니다."))

    s = Slide("ri0", "작업하다 보면 이런 커밋이 쌓입니다. 리뷰어에게는 의미 있는 단위 두 개만 보이는 편이 읽기 쉽습니다. 다음 장에서 이 다섯 개를 두 개로 정리합니다.")
    s.page("정리 전: 작업 중 커밋", "리뷰어가 읽기 어려운 " + blue("wip, 오타, fix") + " 커밋이 섞임")
    chip_row(s, [("a", "로그인 화면<br>추가", "keep"), ("b", "wip", "fix"), ("c", "오타 수정", "fix"),
                 ("d", "로그인 검증<br>추가", "keep"), ("e", "fix", "fix")], 240, "ri-")
    s.code(X0, 380, W, 260, """$ git log --oneline master..HEAD
e5e5e5e fix
d4d4d4d 로그인 검증 추가
c3c3c3c 오타 수정
b2b2b2b wip
a1a1a1a 로그인 화면 추가""", 18, id="ri-code")
    S.append(s)

    s = Slide("ri1", "git rebase -i 를 실행하면 편집기에 할 일 목록이 열립니다. 위가 오래된 커밋입니다. 각 줄 앞 단어를 바꾸고 저장하면 그대로 실행됩니다. fixup은 바로 위 커밋에 합치고 메시지는 버립니다.")
    s.page("할 일 목록 고치기", "각 줄 앞 " + blue("명령어만 바꾸고 저장") + " (위가 오래된 커밋)", )
    s.transition = "morph"
    chip_row(s, [("a", "로그인 화면<br>추가", "keep"), ("b", "wip", "fix"), ("c", "오타 수정", "fix"),
                 ("d", "로그인 검증<br>추가", "keep"), ("e", "fix", "fix")], 160, "ri-")
    s.code(X0, 272, 600, 300, """$ git branch backup-before-rebase   # 원본 보존
$ git fetch origin && git rebase -i origin/master

pick   a1a1a1a 로그인 화면 추가
fixup  b2b2b2b wip
fixup  c3c3c3c 오타 수정
pick   d4d4d4d 로그인 검증 추가
fixup  e5e5e5e fix""", 18, id="ri-code")
    s.table(X0 + 632, 272, 520, 368, [
        ["명령", "뜻"],
        ["pick", "변경, 메시지 유지 (기반이 바뀌면 새 해시)"],
        ["reword", "메시지만 고침"],
        ["squash", "위 커밋에 합치고 메시지도 합침"],
        ["fixup", "위 커밋에 합치고 메시지는 버림"],
        ["drop", "커밋 삭제"],
        ["줄 순서 변경", "커밋 순서 변경"],
    ], [1, 2.4], 17)
    S.append(s)

    s = Slide("ri2", "저장하고 닫으면 다섯 커밋이 두 개로 정리됩니다. 해시는 모두 새로 바뀝니다. 이미 GitLab에 올린 브랜치라면 force-with-lease로 다시 올려야 합니다.")
    s.page("정리 후: 의미 단위 두 커밋", "해시가 바뀌므로 올린 브랜치는 " + blue("--force-with-lease") + "로 push")
    s.transition = "morph"
    chip_row(s, [("a", "로그인 화면<br>추가", "new"), ("d", "로그인 검증<br>추가", "new")], 240, "ri-")
    s.code(X0, 380, 600, 150, """$ git log --oneline master..HEAD
f7f7f7f 로그인 검증 추가
f6f6f6f 로그인 화면 추가""", 18, id="ri-code")
    s.card(X0 + 632, 380, 520, 260, "주의",
           "- 공유 브랜치(master 등)에는 사용 금지<br>- 충돌: 해결 후 <code>git add</code>, <code>git rebase --continue</code><br>- 그만두기: <code>git rebase --abort</code><br>- 이미 올린 브랜치면 원격에 남의 커밋이 없는지 확인 후 <code>git push --force-with-lease</code>", 17, dark=True)
    s.code(X0, 550, 600, 90, """# 미리 표시해 두면 자동 정리
git commit --fixup a1a1a1a
git rebase -i --autosquash master""", 15, lh=1.35)
    S.append(s)

    # ---------- 02 cherry-pick bisect ----------
    S.append(section("sec2", "02", "cherry-pick, bisect", "필요한 커밋만 옮기기, 문제 커밋 찾기",
                     "두 번째 절은 cherry-pick과 bisect입니다. 둘 다 자주 쓰지는 않지만 필요할 때 시간을 크게 줄여 줍니다."))

    s = Slide("cp", "cherry-pick은 다른 브랜치의 커밋 하나를 복사해 지금 브랜치에 붙입니다. 배포 브랜치에 긴급 수정 하나만 옮길 때 씁니다. release 브랜치도 보호되어 있으면 작업 브랜치에서 cherry-pick 한 뒤 MR로 반영합니다. 옮길 커밋이 앞선 다른 변경에 기대고 있으면 충돌하거나 동작하지 않을 수 있으니 테스트합니다. 복사본이라 해시가 다르고, -x 옵션을 주면 원본 해시를 메시지에 남깁니다.")
    s.page("cherry-pick: 커밋 하나만 옮기기", "브랜치 전체가 아닌 " + blue("커밋 하나를 복사") + " (새 해시)")
    MY, RY = 260, 440
    xs = [180, 330, 480, 630, 780]
    for i in range(4):
        edge(s, (xs[i], MY), (xs[i + 1], MY))
    for i, x in enumerate(xs):
        node(s, x, MY, "feat" if i == 3 else "old", label=["", "", "", "fix9", ""][i] or None)
    tag(s, 780, MY - 80, "master", w=80)
    s.text(840, MY - 14, 300, 30, "fix9: 긴급 버그 수정", 17, True, BLUE)
    rx = [180, 330, 480]
    for i in range(2):
        edge(s, (rx[i], RY), (rx[i + 1], RY))
    node(s, 180, RY, "old"); node(s, 330, RY, "old"); node(s, 480, RY, "new", label="fix9'")
    tag(s, 480, RY + 50, "release/1.1", False, w=150)
    s.line(640, MY + 50, 500, RY - 26, BLUE, 2, march=True)
    s.text(600, 330, 200, 30, "cherry-pick", 17, True, BLUE, font=MONO)
    s.code(X0 + 700, 380, 452, 150, """git fetch origin
git switch -c backport/fix9 origin/release/1.1
git cherry-pick -x fix9해시
git push -u origin backport/fix9
# release/1.1 대상으로 MR""", 15)
    s.text(X0 + 700, 546, 452, 90, "충돌 시: 해결 후 <code>git add</code>, <code>git cherry-pick --continue</code><br>중단: <code>git cherry-pick --abort</code>", 16, lh=1.5)
    S.append(s)

    S.append(bisect_slide("bs0", 0, "어제까지 되던 기능이 오늘 안 될 때, 그 사이 커밋이 수십 개라면 하나씩 보기 어렵습니다. bisect는 정상인 시점과 문제 있는 시점을 알려 주면 가운데를 계속 잘라 원인 커밋을 찾습니다."))
    S.append(bisect_slide("bs1", 1, "Git이 가운데 커밋을 꺼내 줍니다. 테스트해 보고 문제가 있으면 bad라고 알려 줍니다. 그러면 오른쪽 절반은 후보에서 빠집니다."))
    S.append(bisect_slide("bs2", 2, "다시 가운데를 검사합니다. 정상이면 good이라고 알려 주고, 이번에는 왼쪽 절반이 빠집니다."))
    S.append(bisect_slide("bs3", 3, "몇 번만 반복하면 처음 문제가 생긴 커밋이 나옵니다. 16개면 네 번, 1000개여도 열 번이면 됩니다. 끝나면 bisect reset으로 원래 자리로 돌아옵니다."))

    # ---------- 03 reflog ----------
    S.append(section("sec3", "03", "reflog", "reset --hard로 날린 커밋도 되살리기",
                     "세 번째 절은 reflog입니다. Git은 HEAD가 움직인 기록을 따로 남겨 두기 때문에, 커밋했던 내용은 대부분 되살릴 수 있습니다."))

    s = Slide("reflog", "reset --hard로 커밋을 날렸어도 그 커밋은 바로 지워지지 않습니다. reflog에 HEAD가 지나간 자리가 모두 남아 있어서, 그 해시로 브랜치를 만들면 복구됩니다. reflog는 내 PC에만 있는 기록이고, 기본 보관 기간은 90일, 어느 브랜치에서도 닿지 않는 기록은 30일입니다.")
    s.page("reflog: HEAD가 지나간 기록", "커밋했던 내용은 " + blue("reflog의 해시") + "로 되살림 (보관 기본 30~90일)")
    xs = [180, 330, 480, 630]
    for i in range(3):
        edge(s, (xs[i], 260), (xs[i + 1], 260), GRAY if i == 2 else DARK, dashed=(i == 2))
    for i, x in enumerate(xs):
        node(s, x, 260, "ghost" if i == 3 else "old", label=["a1b2", "b2c3", "c3d4", "d4e5"][i])
    tag(s, 480, 180, "master", w=80)
    s.text(560, 320, 200, 50, "reset --hard 로<br>사라진 것처럼 보임", 15, True, ORANGE, align="center")
    s.code(X0 + 740, BODY_Y + 8, 412, 230, """$ git reflog
c3d4 HEAD@{0}: reset: moving to HEAD~1
d4e5 HEAD@{1}: commit: 결과 표 추가
c3d4 HEAD@{2}: commit: 그래프 수정
b2c3 HEAD@{3}: checkout: moving ...""", 14, lh=1.55)
    s.line(X0 + 740 + 200, BODY_Y + 92, X0 + 740 + 230, BODY_Y + 92, ORANGE, 2, False)
    s.table(X0, 410, W, 230, [
        ["복구 방법", "명령", "결과"],
        ["새 브랜치로 살리기 (안전)", "<code>git branch rescue d4e5</code>", "rescue 브랜치가 d4e5를 가리킴, 지금 브랜치는 그대로"],
        ["지금 브랜치를 되돌리기", "<code>git reset --hard HEAD@{1}</code> (PowerShell은 'HEAD@{1}')", "master가 다시 d4e5를 가리킴. 작업 중 변경은 덮어씀"],
        ["지운 브랜치 살리기", "HEAD reflog에서 그 브랜치에 있던 커밋 해시 확인 후 <code>git branch 이름 해시</code>", "브랜치 복원 (브랜치 자체의 reflog는 함께 지워짐)"],
    ], [2, 3, 3.4], 16)
    S.append(s)

    # ---------- 04 CI/CD ----------
    S.append(section("sec4", "04", "GitLab CI/CD", "push 할 때마다 검사를 자동으로",
                     "네 번째 절은 GitLab CI/CD입니다. 저장소에 .gitlab-ci.yml 파일 하나를 두면 push 할 때마다 테스트 같은 작업이 자동으로 돕니다."))

    s = Slide("ci-flow", "push 하면 GitLab이 .gitlab-ci.yml을 읽어 파이프라인을 만들고, Runner라는 실행 서버가 작업을 돌립니다. 결과는 MR 화면에 표시되고, 실패하면 merge를 막도록 설정할 수 있습니다.")
    s.page("파이프라인 동작", "push 하면 " + blue("Runner") + "가 .gitlab-ci.yml의 작업을 실행, 결과는 MR에 표시")
    boxes = [("push", "개발자 PC", MIST), ("GitLab", ".gitlab-ci.yml 읽고<br>파이프라인 생성", BLUE_PALE), ("Runner", "작업 실행 서버<br>(사내 서버)", MIST)]
    for i, (h, b, bg) in enumerate(boxes):
        x = X0 + i * 300
        s.rect(x, 200, 240, 130, bg, BLUE if i == 1 else LINE, 2 if i == 1 else 1, 10)
        s.text(x + 10, 214, 220, 32, h, 22, True, BLUE if i == 1 else INK, align="center")
        s.text(x + 10, 256, 220, 60, b, 16, color=SUB, align="center")
        if i < 2:
            s.line(x + 244, 265, x + 296, 265, BLUE, 2, march=True)
    stages = [("build", "✓"), ("test", "✓"), ("deploy", "▶")]
    s.text(X0 + 900, 184, 252, 26, "파이프라인 (stage 순서대로)", 15, True, SUB)
    for i, (st, mk) in enumerate(stages):
        y = 216 + i * 46
        s.rect(X0 + 900, y, 252, 38, INK if i < 2 else WHITE, INK, 2, 8, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 912, y, 228, 38, f"{mk}  {st}", 17, True, WHITE if i < 2 else INK, valign="middle", font=MONO, fx={"enter": "fade-up", "order": i})
    s.line(X0 + 844, 265, X0 + 896, 265, BLUE, 2, march=True)
    s.table(X0, 380, W, 260, [
        ["용어", "뜻"],
        ["pipeline", "push, MR, 태그 같은 이벤트와 rules에 따라 만들어지는 job 묶음 (Build > Pipelines)"],
        ["stage", "작업 단계. 기본은 앞 단계가 성공해야 다음 단계 실행 (needs로 바꿀 수 있음)"],
        ["job", "실제 실행되는 작업 하나 (명령어 목록)"],
        ["Runner", "job을 실행하는 서버. 사내는 DT팀 관리 공용 Runner. job이 pending에서 멈추면 Runner 태그, untagged 허용 여부 확인"],
    ], [1, 4], 17)
    S.append(s)

    s = Slide("ci-yml", "가장 단순한 .gitlab-ci.yml 예입니다. stages로 순서를 정하고, 각 job에 실행할 명령과 실행 조건을 적습니다. rules는 언제 이 job을 돌릴지 정합니다. 이 예에서 MR을 열기 전 일반 브랜치 push에는 job이 없습니다. 태그 파이프라인에서도 test가 먼저 돌도록 test에 태그 조건을 넣었습니다. image는 최상위 대신 default 아래에 둡니다. 공용 Runner가 Docker 이미지를 쓰는 방식인지는 DT팀 안내로 확인합니다.")
    s.page(".gitlab-ci.yml 예시", "저장소 맨 위에 두면 " + blue("다음 push부터 자동 실행"))
    s.code(X0, BODY_Y + 8, 620, 500, """stages:
  - test
  - deploy
default:
  image: python:3.11      # 사내 레지스트리 이미지로 교체

test:
  stage: test
  script:
    - pip install -r requirements.txt
    - pytest -q
  rules:
    - if: $CI_PIPELINE_SOURCE == "merge_request_event"
    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH
    - if: $CI_COMMIT_TAG

deploy:
  stage: deploy
  script:
    - ./deploy.sh
  rules:
    - if: $CI_PIPELINE_SOURCE == "push" && $CI_COMMIT_TAG""", 15, lh=1.38)
    notes = [(BODY_Y + 16, "stages", "실행 순서"), (BODY_Y + 88, "default: image", "job이 돌 Docker 이미지 " + check("사내 레지스트리")),
             (BODY_Y + 196, "script", "실행할 명령 (실패하면 job 실패)"), (BODY_Y + 274, "rules", "MR, 기본 브랜치, 태그에서 실행"),
             (BODY_Y + 410, "deploy rules", "태그 push 때 test 다음에 배포")]
    for y, h, b in notes:
        s.rect(X0 + 652, y, 500, 66, MIST, "none", 0, 8)
        s.text(X0 + 670, y + 6, 470, 28, h, 18, True, font=MONO)
        s.text(X0 + 670, y + 34, 470, 26, b, 15, color=SUB)
    S.append(s)

    s = Slide("ci-mr", "파이프라인 결과는 MR 화면에 표시됩니다. 프로젝트 설정에서 파이프라인이 성공해야만 merge 할 수 있게 막으면, 테스트가 깨진 코드가 master에 들어가지 않습니다. 비밀번호 같은 값은 CI 변수에 넣습니다.")
    s.page("MR과 연결해 쓰기", "파이프라인 " + blue("성공해야 merge") + " 설정으로 master 보호")
    s.rect(X0, BODY_Y + 8, 560, 250, MIST, LINE, 1, 10)
    s.text(X0 + 20, BODY_Y + 22, 520, 30, "MR !17 로그인 실패 안내", 20, True)
    s.rect(X0 + 20, BODY_Y + 70, 520, 50, WHITE, ORANGE, 2, 8)
    s.text(X0 + 36, BODY_Y + 70, 500, 50, "✕  Pipeline #812 failed (test)", 17, True, valign="middle", font=MONO)
    s.rect(X0 + 20, BODY_Y + 136, 520, 50, WHITE, LINE, 1, 8)
    s.text(X0 + 36, BODY_Y + 136, 500, 50, "Merge 버튼 비활성: 파이프라인 실패", 17, color=SUB, valign="middle")
    s.text(X0 + 20, BODY_Y + 200, 520, 40, "실패한 job을 누르면 실행 로그 확인", 16, color=SUB)
    s.table(X0 + 592, BODY_Y + 8, 560, 250, [
        ["설정", "위치"],
        ["Pipelines must succeed", "Settings > Merge requests > Merge checks (파이프라인이 없어도 막힐 수 있음)"],
        ["비밀 값 (토큰 등)", "Settings > CI/CD > Variables (Masked, Protected)"],
        ["실행 이력", "Build > Pipelines, Build > Jobs"],
    ], [1.4, 2.2], 16)
    s.card(X0, BODY_Y + 280, W, 228, "운영 팁",
           "- 처음에는 test job 하나로 시작 (문법 검사, 단위 테스트)<br>- 비밀번호, 토큰은 yml에 쓰지 않고 CI 변수로. Masked는 로그 노출만 줄임, 보호 브랜치 전용이면 Protected<br>"
           "- 오래 걸리는 설치는 cache로 재사용, 결과 파일은 artifacts로 보관<br>- yml 문법 확인: Build > Pipeline editor 의 Validate", 18)
    S.append(s)

    # ---------- 05 pre-commit ----------
    S.append(section("sec5", "05", "pre-commit hook", "커밋하기 전에 내 PC에서 먼저 검사",
                     "다섯 번째 절은 pre-commit hook입니다. CI가 서버에서 검사한다면, hook은 커밋하는 순간 내 PC에서 먼저 막습니다."))

    s = Slide("hook", "hook은 커밋 같은 동작 직전에 자동으로 실행되는 스크립트입니다. 검사에 실패하면 커밋이 만들어지지 않습니다. pre-commit 도구를 쓰면 설정 파일 하나로 팀 전체가 같은 검사를 씁니다.")
    s.page("pre-commit: 커밋 전 관문", "검사 실패 시 " + blue("커밋 자체가 만들어지지 않음"))
    s.rect(X0, 220, 200, 90, MIST, LINE, 1, 10)
    s.text(X0, 220, 200, 90, "git commit", 20, True, align="center", valign="middle", font=MONO)
    s.line(X0 + 204, 265, X0 + 300, 265, BLUE, 2, march=True)
    s.rect(X0 + 304, 190, 280, 150, BLUE_PALE, BLUE, 2, 10)
    s.text(X0 + 314, 204, 260, 30, "pre-commit 검사", 20, True, BLUE, align="center")
    s.text(X0 + 314, 244, 260, 90, "개인키 포함 여부<br>대용량 파일<br>(코드 형식 검사 추가 가능)", 16, color=SUB, align="center")
    s.line(X0 + 588, 230, X0 + 700, 200, DARK, 2)
    s.line(X0 + 588, 300, X0 + 700, 330, ORANGE, 2)
    s.rect(X0 + 704, 170, 260, 60, INK, r=10)
    s.text(X0 + 704, 170, 260, 60, "통과: 커밋 생성", 18, True, WHITE, align="center", valign="middle")
    s.rect(X0 + 704, 300, 260, 60, WHITE, ORANGE, 2, 10)
    s.text(X0 + 704, 300, 260, 60, "실패: 커밋 중단, 고친 뒤 다시", 17, True, align="center", valign="middle")
    s.code(X0, 400, 620, 240, """# .pre-commit-config.yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.6.0
    hooks:
      - id: detect-private-key
      - id: check-added-large-files
        args: ["--maxkb=5000"]""", 15, lh=1.42)
    s.card(X0 + 652, 400, 500, 240, "설치와 주의",
           "<code>pip install pre-commit</code><br><code>pre-commit install</code> (저장소마다 1회)<br>"
           "- 첫 실행 때 hook 저장소를 GitHub에서 받음 (사내망은 public 저장소만 접근, 위 예시는 public)"
           + "<br>- <code>--no-verify</code>로 건너뛸 수 있어 CI에서 <code>pre-commit run --all-files</code>로 다시 검사", 16)
    S.append(s)

    # ---------- 06 LFS ----------
    S.append(section("sec6", "06", "대용량 파일", "Git에 넣을 것과 넣지 않을 것",
                     "여섯 번째 절은 대용량 파일입니다. Git은 모든 버전을 영원히 보관하기 때문에 큰 파일 하나가 저장소 전체를 무겁게 만듭니다."))

    s = Slide("lfs", "Git은 커밋한 파일의 과거 버전을 이력에 계속 보관합니다. 100MB 모델 파일을 열 번 고치면 원본 합으로 1GB이고, 압축이 되더라도 clone 하는 사람 모두가 무거운 이력을 받습니다. LFS 파일 대신 짧은 포인터 파일만 보이면 git lfs pull 로 받습니다. 큰 파일은 LFS로 따로 보관하거나 저장소 밖에 둡니다.")
    s.page("큰 파일이 문제인 이유", "과거 버전도 이력에 남아 " + blue("새 clone이 무거워짐"))
    vals = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    s.add({"id": "lfs-chart", "type": "chart", "x": X0, "y": BODY_Y + 8, "w": 560, "h": 300, "rotation": 0, "opacity": 1,
           "preset": "bar", "option": {"xAxis": {"type": "category", "data": [f"{i}회" for i in range(1, 11)],
                                                 "axisLabel": {"fontSize": 12, "color": SUB}},
                                       "yAxis": {"type": "value", "axisLabel": {"formatter": "{value}MB", "fontSize": 12, "color": SUB}},
                                       "grid": {"left": 70, "right": 16, "top": 20, "bottom": 36},
                                       "series": [{"type": "bar", "data": vals, "itemStyle": {"color": BLUE, "borderRadius": 3}}],
                                       "tooltip": {"trigger": "item", "formatter": "{b}: {c}MB"}},
           "fx": {"enter": "fade-up"}})
    s.text(X0, BODY_Y + 316, 560, 30, "100MB 파일 10개 버전의 원본 합 (압축 때문에 실제 크기는 다름)", 15, color=SUB, align="center")
    s.table(X0 + 592, BODY_Y + 8, 560, 340, [
        ["파일", "보관 방법"],
        ["코드, 설정, 문서", "Git"],
        ["작은 샘플 데이터 (수 MB)", "Git (테스트용)"],
        ["모델 가중치, 대용량 이미지", "Git LFS"],
        ["원본 데이터, 결과물", "저장소 밖 (공유 스토리지 등)"],
        ["설치 파일, 압축 파일", "GitLab 릴리스 첨부 또는 패키지 저장소"],
    ], [1.8, 2], 16)
    s.code(X0, BODY_Y + 370, W, 138, """git lfs install                     # PC마다 1회 (git lfs version 으로 설치 확인)
git lfs track "*.pt" "*.onnx"       # .gitattributes 에 기록됨
git add .gitattributes model.pt && git commit -m "모델 LFS 관리"
git lfs migrate info --include-ref=refs/heads/master   # 이미 커밋한 큰 파일 확인
# 공유한 이력 전환은 git lfs migrate import (이력 재작성, 팀 합의 필요)""", 14, lh=1.4)
    S.append(s)

    # ---------- 07 사고 대응 ----------
    S.append(section("sec7", "07", "사고 대응", "비밀번호, 토큰을 커밋했을 때",
                     "일곱 번째 절은 사고 대응입니다. 비밀번호나 토큰을 커밋했을 때 순서를 지키는 것이 중요합니다. 가장 먼저 할 일은 이력 삭제가 아니라 비밀 값 교체입니다."))

    s = Slide("leak", "비밀 값이 GitLab에 올라갔다면 누군가 이미 받아 갔다고 가정해야 합니다. 그래서 첫 단계는 그 값을 무효로 만드는 것입니다. 교체는 앞으로의 사용을 막을 뿐이라, 이미 쓰였는지는 보안 담당이 로그로 확인합니다. GitLab 서버 쪽 정리는 Owner가 Repository maintenance의 Remove blobs, Redact text로 하고, 팀원은 안 올린 작업을 보존한 뒤 다시 clone 합니다.")
    s.page("비밀 값 커밋 시 대응 순서", "1순위는 이력 삭제가 아니라 " + blue("비밀 값 즉시 교체"))
    steps = [("1", "즉시 교체", "토큰 Revoke, 비밀번호 변경<br>앞으로의 사용 차단", True),
             ("2", "보고", "보안 담당에 위치, 해시 공유 (값 원문 제외) " + check("사내 보고 절차"), False),
             ("3", "GitLab 정리", "Owner가 Repository maintenance의 Remove blobs, Redact text", False),
             ("4", "로컬 이력 정리", "필요 시 filter-repo 후 강제 push (보호 설정 일시 조정)", False),
             ("5", "재clone", "안 올린 작업 보존 후 새로 clone", False)]
    cw = (W - 4 * 24) // 5
    for i, (n, h, b, dark) in enumerate(steps):
        x = X0 + i * (cw + 24)
        s.card(x, BODY_Y + 8, cw, 230, f"{n}. {h}", b, 16, dark=dark, fx={"enter": "fade-up", "order": i}, head_size=18)
        if i < 4:
            s.line(x + cw + 2, BODY_Y + 120, x + cw + 22, BODY_Y + 120, BLUE, 2)
    s.code(X0, BODY_Y + 262, 700, 246, """# 4단계가 필요할 때만 (GitLab 정리 기능을 못 쓰는 경우 등)
pip install git-filter-repo
git clone git@gitlab.example.com:team/report.git fresh
cd fresh
git filter-repo --invert-paths --path config/secret.env
#   또는 문자열만: git filter-repo --replace-text replace.txt
git remote add origin git@gitlab.example.com:team/report.git
git push --force --all && git push --force --tags""", 15, lh=1.5)
    s.card(X0 + 732, BODY_Y + 262, 420, 246, "남는 흔적",
           "- MR diff, 댓글, CI 로그, artifact, 포크에 남을 수 있어 따로 확인<br>- Settings > Repository > Repository maintenance 의 Remove blobs, Redact text " + check("사내 GitLab 버전")
           + "<br>- filter-repo 후 origin 설정이 지워지므로 다시 추가", 15)
    S.append(s)

    s = Slide("prevent", "사고는 막는 편이 훨씬 쌉니다. 세 겹으로 막습니다. .gitignore로 파일 자체를 빼고, pre-commit으로 커밋 순간 검사하고, GitLab 서버에서 push를 막습니다.")
    s.page("예방: 세 겹 방어", "PC에서 두 번, " + blue("서버에서 한 번") + " 걸러냄")
    layers = [("1. .gitignore", ".env, *.key, secret 설정 파일을 처음부터 제외", "초급 4절"),
              ("2. pre-commit", "detect-private-key(개인키), gitleaks(토큰 패턴) 등으로 커밋 순간 검사", "고급 5절"),
              ("3. GitLab 서버", "Secret push protection: 지원 패턴의 비밀 값이 든 push 거부 (Ultimate, 프로젝트별 활성화) " + check("사내 사용 가능 여부"), "관리자 설정")]
    for i, (h, b, ref) in enumerate(layers):
        y = BODY_Y + 20 + i * 140
        w = W - i * 120
        x = X0 + i * 60
        s.rect(x, y, w, 120, INK if i == 2 else (BLUE_PALE if i == 1 else MIST), "none" if i == 2 else LINE, 1, 12,
               fx={"enter": "fade-up", "order": i})
        s.text(x + 24, y + 16, 300, 34, h, 22, True, WHITE if i == 2 else INK, fx={"enter": "fade-up", "order": i})
        s.text(x + 24, y + 58, w - 220, 50, b, 17, color=WHITE if i == 2 else SUB, fx={"enter": "fade-up", "order": i})
        s.text(x + w - 180, y + 16, 160, 30, ref, 15, True, WHITE if i == 2 else BLUE, align="right", fx={"enter": "fade-up", "order": i})
    S.append(s)

    # ---------- 08 저장소 관리 ----------
    S.append(section("sec8", "08", "저장소 관리", "권한, 보호 브랜치, 승인 규칙",
                     "마지막 절은 저장소 관리입니다. 사내 GitLab은 유료 에디션이라 승인 규칙과 CODEOWNERS를 쓸 수 있습니다. 저장소 Maintainer가 한 번 설정해 두면 팀 규칙이 자동으로 지켜집니다."))

    s = Slide("roles", "GitLab은 그룹 아래에 프로젝트를 두고, 그룹에 준 권한은 하위 프로젝트에 그대로 내려갑니다. 팀원 대부분은 Developer, 저장소 설정을 맡는 사람만 Maintainer로 둡니다.")
    s.page("그룹 구조와 역할", "그룹 권한은 " + blue("하위 프로젝트에 상속") + ", 팀원 기본은 Developer")
    s.rect(X0 + 140, BODY_Y + 16, 260, 56, INK, r=10)
    s.text(X0 + 140, BODY_Y + 16, 260, 56, "그룹: itc-aix", 19, True, WHITE, align="center", valign="middle", font=MONO)
    for i, name in enumerate(["하위 그룹: vision", "프로젝트: report"]):
        x = X0 + i * 300
        s.line(X0 + 270, BODY_Y + 76, x + 130, BODY_Y + 130, DARK, 2)
        s.rect(x, BODY_Y + 134, 260, 52, MIST, LINE, 1, 10)
        s.text(x, BODY_Y + 134, 260, 52, name, 17, True, align="center", valign="middle")
    s.line(X0 + 130, BODY_Y + 190, X0 + 130, BODY_Y + 236, DARK, 2)
    s.rect(X0, BODY_Y + 240, 260, 52, MIST, LINE, 1, 10)
    s.text(X0, BODY_Y + 240, 260, 52, "프로젝트: sem-align", 17, True, align="center", valign="middle")
    s.text(X0, BODY_Y + 320, 560, 80, "Manage > Members 에서 사람 또는 그룹 단위로 초대<br>만료일을 지정하면 외부 협력사 권한 관리가 쉬움<br>권한 회수 때는 프로젝트와 상위 그룹 모두 확인", 16, color=SUB, lh=1.5)
    s.table(X0 + 592, BODY_Y + 8, 560, 500, [
        ["역할", "할 수 있는 일", "대상"],
        ["Guest", "이슈 보기, 작성", "-"],
        ["Reporter", "코드 읽기, clone", "열람만 필요한 사람"],
        ["Developer", "보호되지 않은 브랜치 push, MR 생성", "팀원 기본"],
        ["Maintainer", "프로젝트 설정, 보호 브랜치 규칙 관리", "저장소 담당자"],
        ["Owner", "그룹 삭제, 결제, 전체 권한", "그룹 관리자"],
    ], [1.2, 2.2, 1.6], 16)
    S.append(s)

    s = Slide("protect", "보호 브랜치 설정입니다. master에는 아무도 직접 push 하지 못하게 하고, merge는 Maintainer 이상만, force push는 끕니다. 이 설정이 있어야 모든 변경이 MR을 거칩니다.")
    s.page("보호 브랜치 설정", "master는 " + blue("직접 push 금지, MR로만 반영"))
    s.text(X0, BODY_Y + 8, W, 30, "Settings > Repository > Branch rules (옛 버전: Protected branches)", 18, True, font=MONO)
    s.table(X0, BODY_Y + 50, W, 260, [
        ["항목", "권장 값", "이유"],
        ["Branch", "master (필요하면 release/*)", "배포 기준 브랜치"],
        ["Allowed to merge", "Maintainers", "merge 책임자 한정"],
        ["Allowed to push and merge", "No one", "모든 변경이 MR을 거치게"],
        ["Allowed to force push", "끔", "이력 덮어쓰기 방지"],
        ["Code owner approval", "켬", "CODEOWNERS 지정 파일은 담당자 승인 필수"],
    ], [2, 2.2, 3], 17)
    s.card(X0, BODY_Y + 330, W, 178, "같이 켜 둘 Merge checks (Settings > Merge requests)",
           "- Pipelines must succeed: CI 실패 시 merge 불가<br>- All threads must be resolved: 리뷰 코멘트가 모두 해결돼야 merge<br>"
           "- Merge method와 Squash 기본값: 중급 4절 팀 기준 반영", 18)
    S.append(s)

    s = Slide("approve", "사내 GitLab은 유료 에디션이라 승인 규칙을 쓸 수 있습니다. 승인 인원을 정하고, CODEOWNERS 파일로 경로별 담당자를 지정합니다. 담당자 승인이 강제되려면 CODEOWNERS가 보호된 대상 브랜치에 있고, 그 브랜치 규칙에서 Code owner approval이 켜져 있어야 합니다. 같은 섹션 안에서는 마지막으로 맞는 줄만 적용되므로, 두 그룹 승인이 모두 필요하면 섹션을 나눕니다.")
    s.page("승인 규칙과 CODEOWNERS", "경로별 담당자를 지정해 " + blue("해당 파일 변경은 담당자 승인 필수"))
    s.code(X0, BODY_Y + 8, 580, 330, """# .gitlab/CODEOWNERS
# 같은 섹션 안에서는 마지막으로 맞는 줄 적용
*                      @team-lead
/.gitlab-ci.yml        @infra-owner

[Vision]
/src/vision/           @gildong @younghee

[Docs]
*.md                   @doc-owner""", 16, lh=1.45)
    s.table(X0 + 612, BODY_Y + 8, 540, 330, [
        ["설정", "위치, 값"],
        ["승인 규칙", "Settings > Merge requests > Merge request approvals"],
        ["필요 승인 수", "규칙마다 지정 (예: 1명)"],
        ["작성자 자기 승인", "금지 (Prevent approval by merge request creator)"],
        ["새 변경 시 다시 승인", "켬 (Remove all approvals when commits are added to the source branch)"],
        ["MR에서 규칙 수정", "금지 (Prevent editing approval rules in merge requests)"],
    ], [1.4, 2.4], 15)
    s.card(X0, BODY_Y + 358, W, 150, "도입 순서 제안",
           "1. 보호 브랜치와 Merge checks 먼저 적용&nbsp;&nbsp;&nbsp;2. 승인 1명 규칙&nbsp;&nbsp;&nbsp;3. 핵심 경로만 CODEOWNERS 지정<br>"
           "처음부터 규칙을 많이 걸면 MR이 막혀 우회하게 됨. 승인 인원은 1명으로 시작", 18)
    S.append(s)

    s = Slide("checklist", "새 프로젝트를 만들 때 확인할 설정 목록입니다. 저장소 담당자가 이 표를 보고 한 번에 설정하면 됩니다.")
    s.page("새 프로젝트 설정 점검표", "저장소 담당자가 " + blue("프로젝트 생성 직후") + " 한 번에 설정")
    s.table(X0, BODY_Y + 8, W, 500, [
        ["순서", "설정", "위치"],
        ["1", "README로 초기화, 생성 후 .gitignore 커밋", "프로젝트 생성 화면, 첫 커밋"],
        ["2", "멤버와 역할 (팀원 Developer)", "Manage > Members"],
        ["3", "master 보호, force push 금지", "Settings > Repository > Branch rules"],
        ["4", "Merge method, Squash 기본값", "Settings > Merge requests"],
        ["5", "Pipelines must succeed, 스레드 해결 필수", "Settings > Merge requests > Merge checks"],
        ["6", "승인 규칙, CODEOWNERS", "Settings > Merge requests, .gitlab/CODEOWNERS"],
        ["7", "MR 설명 양식", ".gitlab/merge_request_templates/Default.md"],
        ["8", "라벨, 이슈 보드", "Manage > Labels, Plan > Issue boards"],
    ], [0.6, 3, 3.4], 16)
    S.append(s)

    # ---------- 요약 ----------
    s = Slide("cheat", "고급 명령 요약입니다. cheatsheet.md에 같은 내용이 있습니다.")
    s.page("고급 명령어 요약", "이력을 " + blue("다시 쓰는 명령") + "은 내 브랜치에서만")
    s.table(X0, BODY_Y + 8, W, 500, [
        ["하고 싶은 일", "명령"],
        ["커밋 정리 (합치기, 메시지 수정)", "<code>git rebase -i master</code>"],
        ["정리용 커밋 미리 표시", "<code>git commit --fixup 해시</code>, <code>git rebase -i --autosquash master</code>"],
        ["정리 후 올리기", "<code>git push --force-with-lease</code>"],
        ["커밋 하나 옮기기", "<code>git cherry-pick -x 해시</code>"],
        ["원인 커밋 찾기", "<code>git bisect start</code>, <code>bad</code>, <code>good 태그</code>, <code>reset</code>"],
        ["HEAD 이동 기록", "<code>git reflog</code>"],
        ["날린 커밋 살리기", "<code>git branch rescue 해시</code>"],
        ["큰 파일 LFS 관리", "<code>git lfs track \"*.pt\"</code>"],
        ["이력에서 파일 제거", "<code>git filter-repo --invert-paths --path 파일</code>"],
    ], [2, 4], 16)
    S.append(s)

    s = Slide("end", "고급 과정까지 마쳤습니다. 저장소 설정은 팀 규칙 문서와 함께 정리하고, 처음 도입하는 팀원에게는 초급 과정부터 안내해 주세요.")
    s.page("정리", "개인 도구는 " + blue("내 브랜치에서만") + ", 팀 규칙은 " + blue("GitLab 설정으로 강제"))
    cw = (W - 64) // 3
    for i, (h, b) in enumerate([("이력 다루기", "이력 재작성(rebase -i)은 내 브랜치에서만<br>복구 reflog, 원인 찾기 bisect"),
                                ("자동 검사", "pre-commit (PC)<br>CI 파이프라인 (서버)"),
                                ("저장소 운영", "보호 브랜치, Merge checks,<br>승인 규칙, CODEOWNERS")]):
        s.card(X0 + i * (cw + 32), 230, cw, 240, h, b, 19, dark=(i == 2))
    s.text(X0, 520, W, 60, "실습: 작성자, 리뷰어 두 명이 연습 저장소에서 CI 실패로 merge 막힘 → 수정 후 통과 → CODEOWNERS 승인 → merge", 21, True, align="center")
    S.append(s)

    write_deck(OUT, "Git 고급: 이력 관리와 자동화", "Git 고급", S)


if __name__ == "__main__":
    build()
