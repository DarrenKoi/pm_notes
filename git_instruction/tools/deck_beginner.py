# -*- coding: utf-8 -*-
"""초급 deck: 혼자서 버전 관리하기."""
from pathlib import Path

from bento_kit import *

OUT = Path(__file__).resolve().parent.parent / "01-git-beginner.bento.html"


def flow_slide(sid, step, notes):
    """작업 폴더 > 스테이징 > 로컬 저장소 > GitLab. step 에 따라 강조와 파일 위치가 바뀐다 (morph)."""
    titles = {
        0: ("Git의 네 공간", "파일은 " + blue("작업 폴더, 스테이징, 로컬 저장소, GitLab") + " 순서로 이동"),
        1: ("1단계 git add: 커밋할 파일 고르기", blue("스테이징") + "은 이번 커밋에 넣을 파일을 담는 장바구니"),
        2: ("2단계 git commit: 내 PC에 기록", blue("커밋") + "은 내 PC 저장소에 남기는 스냅샷 한 장"),
        3: ("3단계 git push: GitLab에 올리기", blue("push") + " 후에야 팀원이 내 변경을 볼 수 있음"),
        4: ("반대 방향 git pull: 팀원 변경 받기", "작업 시작 전 " + blue("pull") + "로 최신 상태부터 맞춤"),
    }
    s = Slide(sid, notes, "none" if step == 0 else "morph")
    s.page(*titles[step])
    bw, gap, by, bh = 220, 90, 200, 250
    xs = [X0 + 6 + i * (bw + gap) for i in range(4)]
    names = ["작업 폴더", "스테이징 영역", "로컬 저장소", "원격 저장소"]
    eng = ["Working Directory", "Staging Area", "Local Repository", "GitLab"]
    desc = ["내가 파일을 고치는 곳", "다음 커밋에 넣을 변경", "커밋 이력 (.git 폴더)", "팀이 함께 보는 저장소"]
    active = {0: None, 1: 1, 2: 2, 3: 3, 4: 0}[step]
    for i, x in enumerate(xs):
        on = active == i
        s.rect(x, by, bw, bh, BLUE_PALE if on else MIST, BLUE if on else LINE, 3 if on else 1, 10,
               id=f"area{i}")
        s.text(x + 18, by + 12, bw - 36, 36, names[i], 23, True, BLUE if on else INK, id=f"area{i}-n")
        s.text(x + 18, by + 46, bw - 36, 24, eng[i], 16, color=SUB, font=MONO, id=f"area{i}-e")
        s.text(x + 18, by + 74, bw - 36, 56, desc[i], 18, color=SUB, id=f"area{i}-d", lh=1.35)
    # 내 PC 묶음 표시
    s.rect(xs[0], 462, xs[2] + bw - xs[0], 4, GRAY, r=2, id="pc-bar")
    s.text(xs[0], 470, xs[2] + bw - xs[0], 28, "내 PC", 18, True, SUB, align="center", id="pc-label")
    s.rect(xs[3], 462, bw, 4, GRAY, r=2, id="srv-bar")
    s.text(xs[3], 470, bw, 28, "사내 GitLab 서버", 18, True, SUB, align="center", id="srv-label")
    # 명령 화살표
    cmds = ["git add", "git commit", "git push"]
    for i in range(3):
        x1, x2 = xs[i] + bw + 2, xs[i + 1] - 2
        on = step == i + 1
        s.line(x1 + 4, 345, x2 - 4, 345, BLUE if on else DARK, 3 if on else 2, id=f"arr{i}",
               march=on)
        s.text(x1, 286, x2 - x1, 52, cmds[i].replace(" ", "<br>"), 16, True, BLUE if on else DARK,
               align="center", font=MONO, id=f"arr{i}-t", lh=1.3)
    on = step == 4
    s.line(xs[3] + bw / 2, 520, xs[0] + bw / 2, 520, BLUE if on else DARK, 3 if on else 2,
           id="arr-pull", march=on)
    s.text(400, 524, 480, 26, "git pull (GitLab의 최신 변경을 작업 폴더로)", 16, True,
           BLUE if on else DARK, align="center", id="arr-pull-t")
    # 파일 칩
    chip = {0: (0, "report.md 수정함"), 1: (1, "report.md 담음"), 2: (2, "커밋 a1b2c3d"),
            3: (3, "커밋 a1b2c3d"), 4: (0, "팀원 커밋 받음")}[step]
    cx = xs[chip[0]] + 22
    s.rect(cx, by + 150, bw - 44, 64, WHITE, INK, 2, 8, id="chip")
    s.text(cx + 8, by + 150, bw - 60, 64, chip[1], 18, True, valign="middle", id="chip-t",
           align="center")
    cmd = {0: "# 매일 쓰는 흐름\ngit add report.md     # 1. 고르기\ngit commit -m \"보고서 표 추가\"   # 2. 기록\ngit push              # 3. 올리기",
           1: "git add report.md      # 파일 하나\ngit add .              # 현재 폴더 아래 변경 전부 (삭제 포함)\ngit diff --staged      # 담긴 변경 확인",
           2: "git commit -m \"보고서 표 추가\"\n# 메시지는 무엇을 했는지 한 줄로",
           3: "git push\n# 처음 올리는 브랜치: git push -u origin 브랜치이름\n# 지금 브랜치 이름: git branch --show-current",
           4: "git pull\n# 받아오기(fetch) 후 지금 브랜치에 합치기\n# 갈라졌다(divergent)는 오류가 나면 중급 과정의 합치기 절차"}[step]
    s.code(X0, 546, W, 130, cmd, 17, id="flow-code")
    return s


def build():
    S = []
    S.append(cover("c", "GIT 초급  |  GitLab 기반", "Git 초급<br>혼자서 버전 관리하기",
                   "저장, 기록, 되돌리기와 GitLab 첫 연결까지",
                   "Git 초급 과정입니다. 오늘 목표는 내 PC에서 파일 변경을 기록하고 사내 GitLab에 올리는 것까지 혼자 할 수 있게 되는 것입니다."))

    S.append(toc("toc", "초급 과정 구성", [
        ("01", "Git의 개념", "저장소, 커밋, 로컬과 원격", "sec1"),
        ("02", "설치와 설정", "Git 설치, SSH와 PAT, clone", "sec2"),
        ("03", "매일 쓰는 흐름", "status, add, commit, push, pull", "sec3"),
        ("04", ".gitignore", "올리지 않을 파일 지정", "sec4"),
        ("05", "기초 되돌리기", "restore, commit --amend", "sec5"),
        ("06", "GitLab 화면", "프로젝트, 커밋 이력, 이슈 위치", "sec6"),
        ("07", "GUI 도구", "VS Code, GitHub Desktop", "sec7"),
        ("+", "명령어 요약", "한 장으로 보는 초급 명령", "cheat"),
    ], "목차입니다. 카드를 누르면 해당 절로 바로 이동합니다. 처음 듣는 분은 순서대로 보시면 됩니다."))

    # ---------- 01 개념 ----------
    S.append(section("sec1", "01", "Git의 개념", "파일 이름 대신 이력으로 버전을 관리하는 방식",
                     "첫 절은 Git이 무엇인지입니다. 명령어보다 먼저 그림 하나를 머리에 넣는 것이 목표입니다."))

    s = Slide("why", "Git 없이 일하면 파일 이름에 버전을 적게 됩니다. 어느 것이 최신인지, 누가 무엇을 바꿨는지 알기 어렵습니다. Git은 파일은 하나로 두고 변경 이력을 따로 쌓습니다.")
    s.page("Git이 필요한 이유", "파일 이름으로 하던 버전 관리를 " + blue("커밋 이력") + "으로 대체")
    cw = 560
    s.card(X0, BODY_Y + 8, cw, 500, "기존: 파일 이름으로 버전 관리",
           "<code>보고서_v1.pptx<br>보고서_v2_수정.pptx<br>보고서_최종.pptx<br>보고서_최종_진짜.pptx<br>보고서_최종_0315_김.pptx</code><br><br>"
           "- 어느 파일이 최신인지 불명확<br>- 무엇이 바뀌었는지 직접 비교<br>- 두 사람이 고친 내용 수작업 병합<br>- 지운 내용 복구 불가", 20)
    s.card(X0 + cw + 32, BODY_Y + 8, cw, 500, "Git: 파일은 하나, 이력은 커밋으로",
           "", 20, dark=True)
    hx = X0 + cw + 32 + 40
    for i, (h, m, who) in enumerate([("e4f5a6b", "결론 장표 추가", "김 매니저"), ("c3d4e5f", "3장 수치 수정", "이 매니저"),
                                     ("b2c3d4e", "표 서식 정리", "김 매니저"), ("a1b2c3d", "초안 작성", "박 매니저")]):
        y = BODY_Y + 90 + i * 92
        if i < 3:
            s.line(hx + 12, y + 14, hx + 12, y + 92 + 2, GRAY, 3, False)
        s.dot(hx + 12, y + 12, 24, BLUE if i == 0 else WHITE, "none" if i == 0 else INK, 0 if i == 0 else 3)
        s.text(hx + 44, y - 4, 440, 30, f"<b>{m}</b>", 20)
        s.text(hx + 44, y + 26, 440, 26, f"{h}  {who}", 16, color=SUB, font=MONO)
    s.text(X0 + cw + 32 + 24, BODY_Y + 424, cw - 48, 80, "- 누가, 언제, 무엇을 바꿨는지 커밋마다 기록<br>- 커밋한 시점으로 되돌리기 가능<br>- pptx, xlsx는 버전 보관만 (내용 비교, 병합은 텍스트 파일)", 17, lh=1.45)
    S.append(s)

    s = Slide("commit", "커밋은 스테이징에 담긴 그 시점 저장소 전체의 스냅샷입니다. 이 예의 각 커밋은 바로 앞 커밋을 가리키고, 고유 번호인 해시를 가집니다. HEAD는 보통 지금 작업 중인 브랜치를 가리키고, 새 커밋을 하면 브랜치와 함께 앞으로 갑니다.")
    s.page("커밋: 이력의 한 단위", "커밋 하나 = " + blue("스테이징에 담긴 그 시점 저장소의 스냅샷") + " + 누가, 언제, 왜")
    xs = [180, 440, 700, 960]
    labels = [("a1b2c3d", "초안 작성"), ("b2c3d4e", "표 서식 정리"), ("c3d4e5f", "3장 수치 수정"), ("e4f5a6b", "결론 장표 추가")]
    for i, x in enumerate(xs):
        if i:
            s.line(xs[i - 1] + 26, 300, x - 26, 300, DARK, 2, False, start="arrow")
        s.dot(x, 300, 48, BLUE if i == 3 else WHITE, "none" if i == 3 else INK, 0 if i == 3 else 3,
              fx={"enter": "fade-up", "order": i})
        s.text(x - 110, 336, 220, 26, labels[i][0], 17, color=SUB, font=MONO, align="center",
               fx={"enter": "fade-up", "order": i})
        s.text(x - 110, 362, 220, 30, labels[i][1], 20, True, align="center",
               fx={"enter": "fade-up", "order": i})
    s.rect(910, 196, 100, 40, INK, r=6)
    s.text(910, 196, 100, 40, "HEAD", 18, True, WHITE, align="center", valign="middle", font=MONO)
    s.line(960, 238, 960, 272, INK, 2)
    s.text(X0, 222, 400, 30, "← 화살표는 바로 앞 커밋을 가리킴", 17, color=SUB)
    cw = (W - 64) // 3
    for i, (h, b) in enumerate([("해시 (hash)", "커밋마다 붙는 고유 번호<br>보통 앞 7자리 정도로 표시"),
                                ("메시지", "무엇을 했는지 한 줄 설명<br>나중에 이력을 찾는 기준"),
                                ("HEAD", "보통 현재 브랜치를 가리킴<br>새 커밋을 하면 함께 이동")]):
        s.card(X0 + i * (cw + 32), 440, cw, 200, h, b, 19)
    S.append(s)

    s = Slide("remote", "Git은 내 PC에 저장소 전체를 복사해 둡니다. 그래서 인터넷이 끊겨도 커밋할 수 있습니다. 팀원과 공유하려면 GitLab에 push 해야 하고, 팀원의 변경은 pull로 받습니다.")
    s.page("로컬과 원격", "커밋은 " + blue("내 PC") + "에, 공유는 " + blue("GitLab") + "에서")
    s.rect(440, 200, 400, 170, BLUE_PALE, BLUE, 2, 12)
    s.text(460, 220, 360, 40, "사내 GitLab (원격 저장소, origin)", 22, True, BLUE, align="center")
    s.text(460, 270, 360, 80, "팀 전체가 보는 기준 저장소<br>Merge Request, 이슈, CI도 여기서", 19, align="center", color=SUB)
    for i, (x, who) in enumerate([(X0 + 20, "내 PC"), (500, "팀원 A PC"), (900, "팀원 B PC")]):
        s.rect(x, 480, 300, 150, MIST, LINE, 1, 10)
        s.text(x + 16, 496, 268, 32, who, 21, True, align="center")
        s.text(x + 16, 536, 268, 80, "저장소 전체 복사본<br>(로컬 저장소)", 18, color=SUB, align="center")
    s.line(200, 476, 486, 374, BLUE, 2, march=True)
    s.line(540, 376, 254, 478, DARK, 2)
    s.text(150, 392, 160, 26, "push", 18, True, BLUE, font=MONO, align="right")
    s.text(420, 436, 160, 26, "pull", 18, True, DARK, font=MONO)
    s.line(650, 374, 650, 476, DARK, 2, arrow=True, start="arrow")
    s.line(760, 374, 1040, 476, DARK, 2, arrow=True, start="arrow")
    S.append(s)

    # ---------- 02 설치와 설정 ----------
    S.append(section("sec2", "02", "설치와 설정", "Git 설치, 사용자 정보, GitLab 인증, clone",
                     "두 번째 절은 처음 한 번만 하는 준비입니다. 설치, 이름 등록, GitLab 인증, 저장소 받기 순서입니다."))

    s = Slide("install", "Git 공식 사이트에서 설치 파일을 받아 설치합니다. 설치 화면의 선택지는 모두 기본값 그대로 Next를 누르면 됩니다. 설치가 끝나면 명령 프롬프트를 열고 git --version을 입력해 버전 번호가 나오는지 확인합니다.")
    s.page("Git 설치", "공식 사이트에서 받아 " + blue("기본값으로 설치") + ", CMD에서 확인")
    steps = [("1", "내려받기", "<b>git-scm.com</b> 접속<br>Downloads > Windows<br>설치 파일(.exe) 받기"),
             ("2", "설치", "설치 파일 실행<br>모든 화면 기본값 그대로<br>Next > Install > Finish"),
             ("3", "설치 확인", "명령 프롬프트(CMD) 열기<br>(시작 > cmd 입력 > Enter)<br>아래 명령 입력")]
    cw = (W - 2 * 32) // 3
    for i, (n, h, b) in enumerate(steps):
        x = X0 + i * (cw + 32)
        s.card(x, BODY_Y + 8, cw, 250, f"{n}. {h}", b, 20, dark=(i == 2), fx={"enter": "fade-up", "order": i})
        if i < 2:
            s.line(x + cw + 4, BODY_Y + 133, x + cw + 28, BODY_Y + 133, DARK, 2)
    s.code(X0, 430, 640, 150, """C:\\Users\\gildong> git --version
git version 2.xx.x.windows.x""", 20)
    s.card(X0 + 672, 430, 480, 150, "확인 결과",
           "- 버전 번호가 나오면 설치 완료<br>- 'git'은(는) 내부 또는 외부 명령... 이 나오면 CMD를 닫고 새로 열어 다시 입력", 18)
    S.append(s)

    s = Slide("config", "명령 프롬프트를 열고 따옴표 안에 본인 이름과 회사 메일 주소를 넣어 입력합니다. 이름은 보통 메일 주소의 @ 앞 아이디를 씁니다. 커밋에는 이 이름과 이메일이 기록됩니다. GitLab 계정 이메일과 같게 넣어야 GitLab 화면에서 내 커밋으로 연결됩니다. --global은 이 PC의 모든 저장소에 적용한다는 뜻입니다. 나머지 설정은 바꾸지 않고 기본값으로 둡니다. 기본 브랜치 이름은 저장소마다 main 또는 master를 쓰는데, 사내에서는 주로 master를 씁니다. 이 자료도 master 기준입니다.")
    s.page("최초 설정: 사용자 정보", "커밋에 남는 이름과 이메일은 " + blue("GitLab 계정과 동일") + "하게")
    s.code(X0, BODY_Y + 8, 680, 300, """# 명령 프롬프트(CMD)에서 입력
git config --global user.name "gildong.hong"
git config --global user.email "gildong.hong@company.com"

# 확인
git config --global --list""", 20)
    s.card(X0 + 712, BODY_Y + 8, 440, 300, "내 값으로 바꿀 부분",
           "<b>user.name</b>: 메일 주소의 @ 앞 아이디<br><b>user.email</b>: 본인 회사 메일 주소<br>따옴표 안만 내 값으로 바꿔 입력<br><b>--global</b>: 이 PC의 모든 저장소에 적용<br><br>그 외 설정은 기본값 그대로 사용<br>기본 브랜치 이름은 main, master 혼용, <b>사내는 주로 master</b>", 19)
    s.rect(X0, 480, W, 150, MIST, "none", 0, 8)
    s.text(X0 + 24, 494, W - 48, 130, "<b>주의</b><br>- user.email은 GitLab 계정에 등록, 확인된 이메일 사용 (다르면 GitLab 화면에서 작성자 연결 안 됨)<br>- 이름, 이메일은 커밋에 남는 표시일 뿐, 서버 접속 인증은 다음 장의 SSH 또는 PAT", 20, lh=1.5)
    S.append(s)

    s = Slide("auth", "GitLab에 접속하는 방법은 SSH 키와 PAT 두 가지이고 사내에서 둘 다 됩니다. 처음에는 하나만 정해서 쓰면 됩니다. CLI 위주면 SSH, GitHub Desktop을 쓰면 PAT를 권합니다.")
    s.page("GitLab 인증: SSH와 PAT", "둘 다 사내에서 사용 가능, " + blue("하나만 골라") + " 설정")
    s.table(X0, BODY_Y + 8, W, 420, [
        ["구분", "SSH 키", "PAT (Personal Access Token)"],
        ["원리", "내 PC의 키 쌍으로 본인 확인", "GitLab에서 발급한 토큰을 비밀번호처럼 사용"],
        ["저장소 주소", "git@gitlab.example.com:그룹/프로젝트.git", "https://gitlab.example.com/그룹/프로젝트.git"],
        ["최초 설정", "키 생성 후 GitLab에 공개키 등록", "GitLab에서 토큰 발급, 첫 push 때 입력"],
        ["만료", "만료일 지정 가능 (등록 화면이 기본값 제안)", "만료일 필수, 만료 후 재발급"],
        ["추천 상황", "명령어(CLI), VS Code 위주", "GitHub Desktop, 키 설정이 어려운 PC"],
    ], [1.6, 4, 4], 18)
    s.text(X0, 600, W, 50, "이 자료의 저장소 주소는 모두 사내 GitLab <code>gitlab.example.com</code> 기준", 19)
    S.append(s)

    s = Slide("ssh", "SSH 키는 PC마다 한 번 만듭니다. ssh-keygen을 실행하면 저장 위치와 암호를 묻는데, 특별한 이유가 없으면 Enter만 세 번 눌러 기본값으로 넘깁니다. 키는 C 드라이브 사용자 폴더 아래 .ssh 폴더에 두 파일로 생깁니다. 비밀키는 PC에 두고, .pub로 끝나는 공개키만 GitLab에 붙여 넣습니다. 마지막 ssh -T 명령으로 Welcome 문구가 나오면 성공입니다.")
    s.page("SSH 키 설정", "PC에는 " + blue("비밀키") + ", GitLab에는 " + blue("공개키(.pub)") + "만")
    steps = [("1", "키 생성 (CMD)", 'ssh-keygen -t ed25519 -C "gildong.hong@company.com"\n# 저장 위치 질문: Enter (기본 위치)\n# 암호(passphrase) 질문 두 번: Enter, Enter (특별한 이유 없으면 비워 둠)\n# 이미 키가 있어 덮어쓸지 물으면 n', 132),
             ("2", "저장 위치", "C:\\Users\\[본인사번]\\.ssh\\\n  id_ed25519       ← 비밀키 (PC에만, 공유 금지)\n  id_ed25519.pub   ← 공개키 (GitLab에 등록)", 108),
             ("3", "공개키 복사, 등록", "type C:\\Users\\[본인사번]\\.ssh\\id_ed25519.pub\n# ssh-ed25519 AAAA... 한 줄 전체 복사\n# 프로필 > Edit profile > SSH keys > Add new key > 붙여 넣기", 108),
             ("4", "연결 확인", "ssh -T git@gitlab.example.com\n# 처음 접속할 때 계속할지 물으면 yes\n# Welcome to GitLab, @gildong.hong! 나오면 성공", 108)]
    y = BODY_Y + 4
    for i, (n, h, c, hh) in enumerate(steps):
        s.dot(X0 + 24, y + 36, 44, BLUE)
        s.text(X0 + 2, y + 14, 44, 44, n, 22, True, WHITE, align="center", valign="middle")
        s.text(X0 + 64, y + 18, 300, 40, h, 22, True)
        s.code(X0 + 360, y, W - 360, hh, c, 17, fx={"enter": "fade-up", "order": i})
        if i < 3:
            s.line(X0 + 24, y + 60, X0 + 24, y + hh + 14, GRAY, 2, False)
        y += hh + 12
    S.append(s)

    s = Slide("pat", "PAT는 GitLab 화면에서 발급합니다. 저장소 읽기, 쓰기 권한 두 개만 주고 만료일을 정합니다. 토큰은 발급 화면에서 한 번만 보이니 바로 복사해 두세요. 첫 push 때 비밀번호 자리에 넣으면 Windows가 기억합니다.")
    s.page("PAT 발급과 사용", "토큰은 " + blue("비밀번호와 같음") + ": 공유, 커밋, 메신저 전송 금지")
    s.card(X0, BODY_Y + 8, 560, 330, "발급 (GitLab 화면)",
           "1. 프로필 > Edit profile > (Access >) Personal access tokens<br>2. Add new token<br>3. 이름, 만료일 입력<br>4. 권한: clone만 <b>read_repository</b>, push까지 <b>write_repository</b><br>5. 만든 뒤 토큰 바로 복사 (다시 볼 수 없음)", 20)
    s.card(X0 + 592, BODY_Y + 8, 560, 330, "사용 (첫 clone 또는 push)",
           "1. https 주소로 clone<br>2. 로그인 창이 뜨면<br>&nbsp;&nbsp;&nbsp;사용자 이름: GitLab 아이디<br>&nbsp;&nbsp;&nbsp;비밀번호: <b>발급한 토큰</b><br>3. Git 설치 때 함께 들어간 Git Credential Manager가 저장 (설정에 따라 다름)", 20)
    s.rect(X0, 512, W, 128, INK, r=8)
    s.text(X0 + 24, 526, W - 48, 100, "토큰이 노출되면 즉시 GitLab에서 Revoke 후 재발급<br>만료되면 Windows 자격 증명 관리자에서 git:https://gitlab... 항목 삭제 후 새 토큰 입력", 20, color=WHITE, lh=1.6)
    S.append(s)

    s = Slide("clone", "clone은 GitLab의 저장소를 내 PC로 통째로 복사하는 명령입니다. GitLab 프로젝트 화면의 Code 버튼에서 주소를 복사합니다. 만들어진 폴더 안의 .git 폴더가 이력 전체이니 지우지 않습니다.")
    s.page("clone: 저장소 받기", "GitLab 프로젝트 화면 " + blue("Code 버튼") + "에서 주소 복사")
    s.rect(X0, BODY_Y + 8, 520, 230, MIST, LINE, 1, 10)
    s.text(X0 + 20, BODY_Y + 20, 480, 30, "GitLab 프로젝트 화면 오른쪽 위", 18, color=SUB)
    s.rect(X0 + 340, BODY_Y + 60, 150, 44, BLUE, r=6)
    s.text(X0 + 340, BODY_Y + 60, 150, 44, "Code ▾", 20, True, WHITE, align="center", valign="middle")
    s.rect(X0 + 40, BODY_Y + 116, 450, 108, WHITE, LINE, 1, 6)
    s.text(X0 + 56, BODY_Y + 124, 420, 96, "Clone with SSH<br><code>git@gitlab.example.com:...</code><br>Clone with HTTPS<br><code>https://gitlab.example.com/...</code>", 16, lh=1.45)
    s.code(X0 + 552, BODY_Y + 8, 600, 230, """cd /c/work          # Git Bash 기준 (CMD는 cd /d C:\\work)
git clone git@gitlab.example.com:team/report.git
cd report
git status""", 20)
    s.text(X0, 410, W, 30, "clone 후 생기는 폴더", 21, True)
    s.code(X0, 450, 520, 190, """report/
  .git/        ← 이력 전체 (지우지 않음)
  README.md
  analysis.py""", 19)
    s.card(X0 + 552, 450, 600, 190, "알아 둘 점",
           "- origin: clone한 원격 저장소의 기본 이름<br>- 폴더를 옮겨도 .git만 있으면 이력 유지<br>- 바탕화면, OneDrive 동기화 폴더는 피함", 19)
    S.append(s)

    s = Slide("auth-error", "연결이 안 될 때는 오류 문구로 원인을 좁힙니다. SSH는 키, HTTPS는 저장된 자격 증명과 토큰부터 봅니다. 토큰을 다시 만들어도 프로젝트 권한이 없으면 해결되지 않습니다. 오류를 공유할 때는 주소에 토큰이 들어 있지 않은지 먼저 확인합니다.")
    s.page("연결이 안 될 때", "오류 문구로 원인을 좁힘: SSH는 " + blue("키") + ", HTTPS는 " + blue("저장된 자격 증명과 토큰"))
    s.table(X0, BODY_Y + 8, W, 400, [
        ["오류, 상황", "먼저 볼 것", "해결"],
        ["Permission denied (publickey)", "<code>git remote -v</code> 주소가 git@ 인지, 등록한 공개키", "<code>ssh -T</code>로 확인, 공개키 다시 등록"],
        ["HTTPS Authentication failed", "Windows 자격 증명 관리자에 남은 옛 정보", "git:https://... 항목 삭제 후 새 PAT 입력"],
        ["토큰 만료, 권한 부족", "PAT 만료일, read/write_repository 권한", "새 토큰 발급"],
        ["403, repository not found", "프로젝트 멤버인지, 주소 오타", "담당자에게 권한 요청"],
    ], [2.4, 3, 2.6], 17)
    s.rect(X0, BODY_Y + 428, W, 80, INK, r=8)
    s.text(X0 + 24, BODY_Y + 428, W - 48, 80, "주소에 토큰을 넣지 않음 (https://토큰@... 형식은 설정과 이력에 남음)<br>오류를 메신저에 붙여 넣기 전 토큰, 비밀번호가 들어 있지 않은지 확인", 18, color=WHITE, valign="middle", lh=1.6)
    S.append(s)

    # ---------- 03 매일 쓰는 흐름 ----------
    S.append(section("sec3", "03", "매일 쓰는 흐름", "status, add, commit, push, pull 다섯 개면 초급 업무의 대부분",
                     "세 번째 절이 초급의 핵심입니다. 파일 하나가 네 공간을 어떻게 지나가는지 차례로 봅니다."))
    S.append(flow_slide("flow0", 0, "Git에는 네 공간이 있습니다. 내가 고치는 작업 폴더, 커밋할 것을 담아 두는 스테이징, 내 PC의 저장소, 그리고 GitLab입니다. 앞의 셋은 내 PC 안에 있습니다."))
    S.append(flow_slide("flow1", 1, "git add는 이번 커밋에 넣을 파일을 고르는 단계입니다. 바뀐 파일이 여러 개여도 관련된 것만 골라 한 커밋으로 묶을 수 있습니다."))
    S.append(flow_slide("flow2", 2, "git commit은 스테이징에 담긴 내용을 스냅샷으로 기록합니다. 아직 내 PC에만 있어서 팀원은 볼 수 없습니다."))
    S.append(flow_slide("flow3", 3, "git push로 GitLab에 올려야 팀원이 볼 수 있습니다. 커밋은 자주, push는 작업 단위가 끝날 때 해도 됩니다."))
    S.append(flow_slide("flow4", 4, "반대로 팀원이 올린 변경은 git pull로 받습니다. 작업 시작 전에 pull 부터 하는 습관이 충돌을 줄입니다."))

    s = Slide("status", "git status는 지금 상태를 알려 주는 명령입니다. 출력 예시는 설명을 위해 힌트 일부를 줄였습니다. GitLab과의 비교는 마지막으로 fetch 한 시점 기준이라, 최신으로 확인하려면 git fetch 후 다시 봅니다. 무엇을 하기 전에 status 부터 보는 습관을 들이면 실수가 크게 줄어듭니다. 출력은 세 덩어리로 나눠 읽습니다.")
    s.page("git status 읽는 법", "명령 전후로 " + blue("git status") + " 확인이 실수를 줄이는 첫 습관")
    s.code(X0, BODY_Y + 8, 640, 500, """$ git status
On branch master
Your branch is up to date with 'origin/master'.

Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
        modified:   report.md

Changes not staged for commit:
  (use "git add <file>..." to update ...)
        modified:   analysis.py

Untracked files:
        notes.txt""", 17, lh=1.55)
    notes = [(BODY_Y + 30, "마지막 fetch 기준 GitLab과 비교", "ahead 2: 안 올린 커밋 2개"),
             (BODY_Y + 148, "Changes to be committed", "add 완료, 다음 커밋에 들어감"),
             (BODY_Y + 266, "Changes not staged", "고쳤지만 아직 add 안 함"),
             (BODY_Y + 384, "Untracked files", "Git이 처음 보는 새 파일")]
    for i, (y, h, b) in enumerate(notes):
        s.line(X0 + 650, y + 30, X0 + 690, y + 30, BLUE, 2, False)
        s.rect(X0 + 692, y, 460, 92, BLUE_PALE if i == 1 else MIST, "none", 0, 8, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 712, y + 10, 420, 30, h, 20, True, fx={"enter": "fade-up", "order": i})
        s.text(X0 + 712, y + 46, 420, 30, b, 18, color=SUB, fx={"enter": "fade-up", "order": i})
    S.append(s)

    s = Slide("routine", "하루 작업은 이 순서를 반복합니다. 시작할 때 pull, 일하면서 status와 add, commit을 반복하고, 끝날 때 push 합니다.")
    s.page("하루 작업 순서", "시작은 " + blue("pull") + ", 끝은 " + blue("push"))
    steps = [("git pull", "최신 상태 받기"), ("파일 수정", "평소처럼 작업"), ("git status", "바뀐 것 확인"),
             ("git add", "커밋할 것 고르기"), ("git commit", "기록"), ("git push", "GitLab에 올리기")]
    cw = 172
    for i, (c, d) in enumerate(steps):
        x = X0 + i * (cw + 24)
        s.rect(x, 230, cw, 130, BLUE_PALE if i in (0, 5) else MIST, BLUE if i in (0, 5) else LINE, 2 if i in (0, 5) else 1, 10,
               fx={"enter": "fade-up", "order": i})
        s.text(x + 8, 252, cw - 16, 34, c, 20, True, BLUE if i in (0, 5) else INK, align="center", font=MONO if i != 1 else F,
               fx={"enter": "fade-up", "order": i})
        s.text(x + 8, 300, cw - 16, 40, d, 17, color=SUB, align="center", fx={"enter": "fade-up", "order": i})
        if i < 5:
            s.line(x + cw + 2, 295, x + cw + 22, 295, DARK, 2)
    s.line(X0 + 2 * (cw + 24) + cw / 2, 380, X0 + 4 * (cw + 24) + cw / 2, 380, BLUE, 2, False, march=True)
    s.text(X0 + 2 * (cw + 24), 390, 3 * cw + 48, 30, "작업 중에는 이 구간을 여러 번 반복 (작은 커밋 여러 개)", 17, True, BLUE, align="center")
    s.code(X0, 460, W, 180, """git pull
git status
git add report.md analysis.py
git commit -m "3장 매출 표 갱신"
git push""", 19)
    S.append(s)

    s = Slide("msg", "커밋 메시지는 나중에 변경의 목적과 이유를 찾는 가장 중요한 단서입니다. 무엇을 했는지 한 줄로 적고, 이유가 필요하면 한 줄 띄우고 본문에 적습니다. 한 커밋에는 한 가지 변경만 담습니다.")
    s.page("커밋 메시지 작성", "제목 한 줄에 " + blue("무엇을 했는지") + ", 필요하면 본문에 이유")
    s.table(X0, BODY_Y + 8, 680, 340, [
        ["나쁜 예", "좋은 예"],
        ["수정", "3장 매출 표를 11월 기준으로 갱신"],
        ["asdf", "로그인 실패 시 오류 문구 표시"],
        ["여러 가지 고침", "(커밋 분리) 오타 수정 / 그래프 축 단위 변경"],
        ["final", "v1.0 배포용 설정값 반영"],
    ], [1, 2.4], 19, bold_first=False)
    s.code(X0 + 712, BODY_Y + 8, 440, 340, """3장 매출 표를 11월 기준으로 갱신

10월 마감 수치가 정정되어
11월 확정치로 교체함.

Refs #42""", 18)
    s.text(X0 + 712, BODY_Y + 356, 440, 30, "제목, 빈 줄, 본문, 이슈 번호 순서", 16, color=SUB, align="center")
    s.card(X0, 548, W, 124, "많이 쓰는 규칙",
           "- 제목은 50자 안쪽, 끝에 마침표 없음&nbsp;&nbsp;&nbsp;- 한 커밋에 한 가지 변경 (오타 수정과 기능 추가는 따로)<br>"
           "- 무엇을 했는지 동작 중심으로 (수정, 작업 같은 말만 쓰지 않음)&nbsp;&nbsp;&nbsp;- 관련 이슈가 있으면 번호 적기 (Refs #42)", 18)
    S.append(s)

    s = Slide("windows", "Windows에서 처음 Git을 쓰면 자주 보는 현상입니다. 대부분 파일이 잘못된 것이 아니라 표시나 설정 문제입니다. 특히 모든 줄이 바뀐 것으로 보이면 줄바꿈 문제이니 내용을 고치기 전에 확인합니다.")
    s.page("Windows에서 자주 만나는 현상", "대부분 " + blue("파일 문제가 아니라 표시, 설정 문제"))
    s.table(X0, BODY_Y + 8, W, 400, [
        ["현상", "원인", "확인, 해결"],
        ["한 줄만 고쳤는데 모든 줄이 바뀜", "줄바꿈(CRLF, LF) 차이", "<code>git ls-files --eol</code>, 저장소의 .gitattributes 확인"],
        ["한글 파일명이 \\354\\225... 로 보임", "경로 표시 방식", "<code>git config --global core.quotepath false</code>"],
        ["Filename too long", "Windows 경로 길이 제한", "<code>git config --global core.longpaths true</code>"],
        ["공백이 있는 경로에서 명령 실패", "인자가 나뉘어 전달됨", "경로를 따옴표로 감쌈 \"내 문서/보고서.md\""],
        ["엑셀, pptx가 열려 있어 실패", "파일 잠김", "파일을 닫고 다시 실행"],
    ], [2.6, 2, 3.4], 17)
    s.text(X0, BODY_Y + 430, W, 60, "이상하면 바로 고치지 말고 <code>git status</code>, <code>git diff</code>로 무엇이 바뀌었는지부터 확인", 19, True, lh=1.45)
    S.append(s)

    # ---------- 04 gitignore ----------
    S.append(section("sec4", "04", ".gitignore", "비밀번호, 데이터, 가상환경은 처음부터 올리지 않기",
                     "네 번째 절은 올리면 안 되는 파일을 막는 방법입니다. 한 번 올라간 비밀번호는 지워도 이력에 남기 때문에 처음부터 막는 것이 중요합니다."))

    s = Slide("ignore", ".gitignore 파일에 적은 패턴은 Git이 무시합니다. 저장소 맨 위에 두고 같이 커밋합니다. 이미 커밋한 파일은 .gitignore에 적어도 계속 추적되니 git rm --cached로 추적을 끊어야 합니다.")
    s.page(".gitignore 작성", "저장소 맨 위 " + blue(".gitignore") + " 파일에 적은 패턴은 Git이 무시")
    s.code(X0, BODY_Y + 8, 560, 500, """# 비밀 정보
.env
*.key
config/secret*.yaml

# 데이터, 결과물
data/
output/
*.csv
*.xlsx

# Python
__pycache__/
.venv/
*.pyc

# 개인 설정
.vscode/""", 18, lh=1.45)
    s.table(X0 + 592, BODY_Y + 8, 560, 280, [
        ["패턴", "뜻"],
        ["data/", "data 폴더 전체"],
        ["*.csv", "확장자가 csv인 모든 파일"],
        ["config/secret*", "config/ 아래 secret으로 시작하는 파일"],
        ["!sample.csv", "*.csv 뒤에 두면 예외 (폴더째 제외했으면 불가)"],
    ], [1.2, 2], 18)
    s.rect(X0 + 592, BODY_Y + 304, 560, 204, MIST, ORANGE, 2, 8)
    s.text(X0 + 612, BODY_Y + 316, 520, 186, "<b>이미 커밋한 파일은 계속 추적됨</b><br><code>git rm --cached data/raw.csv</code><br>로 추적을 끊고 커밋<br>팀원이 pull 하면 그 PC의 파일이 지워질 수 있어 미리 공지<br>비밀번호를 올렸다면 고급 과정 사고 대응", 19, lh=1.55)
    S.append(s)

    # ---------- 05 되돌리기 ----------
    S.append(section("sec5", "05", "기초 되돌리기", "push 하기 전, 내 PC 안에서 고치는 방법",
                     "다섯 번째 절은 되돌리기 기초입니다. 여기서는 push 하기 전의 실수만 다룹니다. push 한 뒤는 중급의 revert를 씁니다."))

    s = Slide("undo", "어느 단계에서 되돌리고 싶은지에 따라 명령이 다릅니다. restore는 파일을, amend는 방금 한 커밋을 고칩니다. 모두 push 하기 전에만 씁니다.")
    s.page("상황별 되돌리기", "모두 " + blue("push 전") + "에만 사용, push 후는 중급 과정 revert")
    s.table(X0, BODY_Y + 8, W, 360, [
        ["상황", "명령", "결과"],
        ["파일 수정을 취소하고 싶음 (add 전)", "git restore report.md", "add 하지 않은 수정을 버림 (add 한 내용은 남음)"],
        ["add를 취소하고 싶음", "git restore --staged report.md", "스테이징에서만 빼고 파일 수정은 유지"],
        ["방금 커밋 메시지를 고치고 싶음", "git commit --amend --only -m \"새 메시지\"", "메시지만 교체 (--only: 스테이징 내용은 넣지 않음)"],
        ["방금 커밋에 파일 하나를 빠뜨림", "git add 빠진파일<br>git commit --amend --no-edit", "마지막 커밋에 파일 추가 (먼저 git diff --staged로 범위 확인)"],
    ], [3, 3.4, 3.6], 18)
    s.rect(X0, 540, W, 100, INK, r=8)
    s.text(X0 + 24, 552, W - 48, 80, "git restore 파일명은 add 하지 않은 수정을 지움: 실행 전 git diff 파일명으로 확인<br>amend는 커밋을 새로 만듦: 이미 push 한 커밋에는 쓰지 않음", 19, color=WHITE, lh=1.6)
    S.append(s)

    s = Slide("amend", "amend는 마지막 커밋을 고치는 것처럼 보이지만 실제로는 새 커밋으로 바꿔 끼웁니다. 해시가 바뀌기 때문에 이미 push 한 커밋에 쓰면 팀원 이력과 어긋납니다.")
    s.page("commit --amend의 실제 동작", "고치는 것이 아니라 " + blue("새 커밋으로 교체") + " (해시가 바뀜)")
    for row, (y, last, lab, col) in enumerate([(250, "c3d4e5f", "amend 전", INK), (430, "f9e8d7c", "amend 후", BLUE)]):
        s.text(X0, y - 16, 160, 32, lab, 21, True, col)
        for i, x in enumerate((300, 520, 740)):
            if i:
                s.line(x - 190, y, x - 30, y, DARK, 2, False, start="arrow")
            last_one = i == 2
            s.dot(x, y, 48, (BLUE if row else WHITE) if last_one else WHITE,
                  "none" if (last_one and row) else INK, 0 if (last_one and row) else 3)
            s.text(x - 90, y + 32, 180, 26, ["a1b2c3d", "b2c3d4e", last][i], 16, color=SUB, font=MONO, align="center")
        s.text(800, y - 16, 380, 32, "메시지: \"표 추가\"" if row == 0 else "메시지: \"3장 매출 표 추가\"", 19)
    s.line(740, 290, 740, 400, ORANGE, 2, dashed=True)
    s.text(760, 330, 420, 30, "해시가 c3d4e5f → f9e8d7c 로 바뀜", 18, True, ORANGE)
    s.card(X0, 512, W, 136, "정리",
           "- 내 PC에만 있는 커밋: amend 자유롭게 사용<br>- 이미 push 한 커밋: amend 금지, 새 커밋을 하나 더 만듦", 19)
    S.append(s)

    # ---------- 06 GitLab 화면 ----------
    S.append(section("sec6", "06", "GitLab 화면", "자주 쓰는 메뉴가 어디 있는지",
                     "여섯 번째 절은 GitLab 웹 화면입니다. 왼쪽 메뉴 몇 개만 알면 대부분 찾을 수 있습니다."))

    s = Slide("gitlab-ui", "GitLab 프로젝트 화면의 왼쪽 메뉴입니다. 버전마다 이름이 조금 다릅니다. 예를 들어 최신 버전은 Issues가 Work items로 합쳐졌습니다. 그래도 Code, Plan, Build 묶음은 같습니다. 초급에서는 파란색 표시만 알면 됩니다.")
    s.page("GitLab 프로젝트 화면", "왼쪽 메뉴의 " + blue("Code, Plan") + " 두 묶음이 초급의 대부분")
    s.rect(X0, BODY_Y + 8, 300, 500, MIST, LINE, 1, 8)
    menu = [("프로젝트 이름", True, False), ("Manage", False, False), ("Plan", True, False), ("  Issues (Work items)", False, True),
            ("  Issue boards", False, False), ("Code", True, False), ("  Merge requests", False, True), ("  Repository", False, True),
            ("  Branches", False, False), ("  Commits", False, True), ("Build", True, False), ("  Pipelines", False, False), ("Settings", True, False)]
    for i, (m, head, hot) in enumerate(menu):
        y = BODY_Y + 22 + i * 37
        if hot:
            s.rect(X0 + 10, y - 4, 280, 34, BLUE_PALE, "none", 0, 4)
        s.text(X0 + 20, y, 260, 30, m.replace("  ", "&nbsp;&nbsp;&nbsp;&nbsp;"), 18, head, BLUE if hot else INK)
    s.table(X0 + 332, BODY_Y + 8, 820, 500, [
        ["하고 싶은 일", "메뉴"],
        ["파일 내용 보기, 내려받기", "Code > Repository"],
        ["누가 언제 무엇을 바꿨는지", "Code > Commits (커밋을 누르면 변경 내용)"],
        ["줄마다 마지막으로 바꾼 커밋, 사람", "파일 화면 > Blame"],
        ["할 일, 요청 등록", "Plan > Issues > New issue (최신: Plan > Work items)"],
        ["리뷰 요청 (중급)", "Code > Merge requests"],
        ["저장소 주소 복사", "프로젝트 첫 화면 > Code 버튼"],
        ["팀원 권한 확인", "Manage > Members"],
    ], [1.6, 2], 18)
    S.append(s)

    # ---------- 07 GUI ----------
    S.append(section("sec7", "07", "GUI 도구", "명령어 대신 버튼으로: VS Code, GitHub Desktop",
                     "마지막 절은 명령어가 낯선 분을 위한 GUI 도구입니다. 화면의 버튼이 앞에서 배운 명령과 하나씩 대응합니다."))

    s = Slide("gui-compare", "VS Code는 코드 편집과 Git을 한 화면에서 합니다. GitHub Desktop은 이름과 달리 GitLab 저장소에도 쓸 수 있고, 화면이 단순해서 처음 쓰기 좋습니다. 둘 다 내부에서는 같은 git 명령을 실행합니다.")
    s.page("VS Code와 GitHub Desktop", "둘 다 내부에서는 " + blue("같은 git 명령") + " 실행, 편한 것 하나 선택")
    s.table(X0, BODY_Y + 8, W, 400, [
        ["구분", "VS Code", "GitHub Desktop"],
        ["성격", "코드 편집기 + Git 기능 내장", "Git 전용 프로그램"],
        ["GitLab 연결", "SSH, PAT 모두 가능", "HTTPS 주소 + PAT 권장 (URL로 clone)"],
        ["장점", "편집, 비교, 충돌 해결을 한 화면에서", "화면 단순, 변경 내용 보기 쉬움"],
        ["한계", "메뉴가 많아 처음엔 낯섦", "GitLab MR, 이슈 기능 없음 (웹에서 처리)"],
        ["추천", "Python 등 코드 작업자", "문서, 데이터 위주 사용자"],
    ], [1.4, 3, 3], 19)
    s.text(X0, 570, W, 80, "VS Code에 GitLab 공식 확장 <b>GitLab</b> (GitLab.gitlab-workflow)을 설치하고 사내 주소와 PAT(api 권한)로 연결하면 MR, 이슈, 파이프라인도 편집기에서 확인 가능 " + check("사내 확장 설치 허용 여부"), 18, lh=1.45)
    S.append(s)

    s = Slide("vscode", "VS Code 왼쪽의 소스 제어 아이콘(Ctrl+Shift+G)을 누르면 이 화면이 나옵니다. 더하기 버튼이 add, 메시지 입력 후 Commit 버튼이 commit, Sync Changes가 pull과 push를 한 번에 합니다.")
    s.page("VS Code 소스 제어 화면", "버튼 하나가 " + blue("명령 하나") + "에 대응")
    px = X0
    s.rect(px, BODY_Y + 8, 460, 500, MIST, LINE, 1, 8)
    s.text(px + 16, BODY_Y + 18, 420, 28, "SOURCE CONTROL", 15, True, SUB, ls=1)
    s.rect(px + 16, BODY_Y + 56, 428, 44, WHITE, LINE, 1, 4)
    s.text(px + 28, BODY_Y + 56, 400, 44, "메시지 입력 (Ctrl+Enter 로 커밋)", 16, color=SUB, valign="middle")
    s.rect(px + 16, BODY_Y + 112, 428, 44, BLUE, r=4)
    s.text(px + 16, BODY_Y + 112, 428, 44, "✓ Commit", 18, True, WHITE, align="center", valign="middle")
    s.text(px + 16, BODY_Y + 176, 420, 28, "▾ Staged Changes", 16, True)
    s.text(px + 36, BODY_Y + 206, 400, 28, "report.md&nbsp;&nbsp;&nbsp;M", 16, font=MONO)
    s.text(px + 16, BODY_Y + 250, 420, 28, "▾ Changes", 16, True)
    s.text(px + 36, BODY_Y + 280, 360, 28, "analysis.py&nbsp;&nbsp;M", 16, font=MONO)
    s.rect(px + 400, BODY_Y + 278, 30, 30, WHITE, BLUE, 2, 4)
    s.text(px + 400, BODY_Y + 278, 30, 30, "+", 20, True, BLUE, align="center", valign="middle")
    s.text(px + 36, BODY_Y + 310, 360, 28, "notes.txt&nbsp;&nbsp;&nbsp;&nbsp;U", 16, font=MONO)
    s.rect(px + 16, BODY_Y + 440, 428, 44, WHITE, BLUE, 2, 4)
    s.text(px + 16, BODY_Y + 440, 428, 44, "⟳ Sync Changes 1↑ 0↓", 18, True, BLUE, align="center", valign="middle")
    s.table(X0 + 492, BODY_Y + 8, 660, 500, [
        ["화면", "같은 명령"],
        ["파일 옆 + 버튼", "git add 파일"],
        ["Staged Changes 목록", "git status 의 to be committed"],
        ["메시지 입력 + ✓ Commit", "git commit -m"],
        ["파일 클릭", "Changes: git diff<br>Staged: git diff --staged"],
        ["Sync Changes", "git pull 후 git push"],
        ["M, U 표시", "Modified (수정), Untracked (새 파일)"],
        ["Ctrl+Shift+P > Git: Clone", "git clone"],
    ], [1.6, 1.8], 18)
    S.append(s)

    s = Slide("desktop", "GitHub Desktop은 GitLab 계정 로그인 기능이 없어서 URL 탭으로 clone 합니다. 로그인 창이 뜨면 비밀번호 자리에 PAT를 넣습니다. 이후 체크박스, Commit 버튼, Push origin 버튼 순서로 씁니다.")
    s.page("GitHub Desktop으로 GitLab 쓰기", "clone은 " + blue("URL 탭") + ", 비밀번호 자리에는 " + blue("PAT"))
    steps = [("1", "clone", "File > Clone repository > <b>URL</b> 탭<br>https 주소 붙여 넣기 > Clone<br>아이디, 비밀번호 창이 뜨면 비밀번호에 PAT"),
             ("2", "변경 고르기", "왼쪽 Changes 탭에서<br>올릴 파일만 체크 (= git add)"),
             ("3", "커밋", "왼쪽 아래 Summary에 메시지<br>Commit to master 버튼 (= git commit)"),
             ("4", "올리기, 받기", "Push origin (= git push)<br>Fetch origin (= git fetch, 확인만)<br>Pull origin (= git pull)")]
    cw = (W - 3 * 24) // 4
    for i, (n, h, b) in enumerate(steps):
        x = X0 + i * (cw + 24)
        s.card(x, BODY_Y + 8, cw, 300, f"{n}. {h}", b, 18, dark=(i == 0), fx={"enter": "fade-up", "order": i})
        if i < 3:
            s.line(x + cw + 2, BODY_Y + 158, x + cw + 22, BODY_Y + 158, DARK, 2)
    s.card(X0, 488, W, 152, "자주 겪는 문제",
           "- Authentication failed: PAT 만료 또는 권한 부족 → 새 토큰 발급 후 Windows 자격 증명 관리자에서 기존 항목 삭제<br>"
           "- GitHub 계정 로그인 화면: 건너뛰어도 됨 (GitLab 사용에는 불필요)", 18)
    S.append(s)

    # ---------- 요약 ----------
    s = Slide("cheat", "초급 명령 요약입니다. 이 표만 있으면 혼자서 버전 관리하는 데 충분합니다. 같은 내용이 cheatsheet.md에도 있습니다.")
    s.page("초급 명령어 요약", "이 표의 명령만으로 " + blue("혼자 버전 관리") + " 가능")
    s.table(X0, BODY_Y + 8, W, 500, [
        ["하고 싶은 일", "명령", "하고 싶은 일", "명령"],
        ["저장소 받기", "git clone 주소", "상태 보기", "git status"],
        ["최신 받기", "git pull", "바뀐 내용 보기", "git diff"],
        ["커밋할 파일 고르기", "git add 파일", "이력 보기", "git log --oneline"],
        ["기록", "git commit -m \"메시지\"", "수정 취소", "git restore 파일"],
        ["올리기", "git push", "add 취소", "git restore --staged 파일"],
        ["사용자 등록", "git config --global user.name \"이름\"", "커밋 메시지 수정", "git commit --amend --only -m"],
        ["올리지 않을 파일", ".gitignore 에 적기", "추적 끊기", "git rm --cached 파일"],
    ], [1.5, 2.2, 1.5, 2.4], 18)
    S.append(s)

    s = Slide("next", "초급은 여기까지입니다. 혼자 쓰는 데 익숙해지면 중급 과정에서 브랜치와 Merge Request로 팀과 협업하는 방법을 다룹니다.")
    s.page("다음 단계: 중급 과정", "혼자 쓰기에서 " + blue("팀과 함께 쓰기") + "로")
    cw = (W - 64) // 3
    for i, (h, b) in enumerate([("브랜치", "master를 건드리지 않고<br>내 작업 공간 따로 만들기"),
                                ("Merge Request", "GitLab에서 리뷰 받고<br>master에 합치기"),
                                ("충돌 해결", "같은 줄을 둘이 고쳤을 때<br>합치는 방법")]):
        s.card(X0 + i * (cw + 32), 230, cw, 240, h, b, 20, dark=(i == 1))
    s.text(X0, 520, W, 60, "실습 과제: 개인 연습 저장소를 만들어 clone, 수정, commit, push를 다섯 번 반복", 22, True, align="center")
    S.append(s)

    write_deck(OUT, "Git 초급: 혼자서 버전 관리하기", "Git 초급", S)


if __name__ == "__main__":
    build()
