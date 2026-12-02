---
tags: [orchestration, night, scheduler, herdr, hc, skill]
level: intermediate
last_updated: 2026-12-02
review_status: unverified
document_type: template
category_major: "에이전트 오케스트레이션"
category_middle: "무인 실행"
category_minor: "야간 스케줄러"
note_kind: "템플릿"
classified_on: "2026-12-02"
---

# 자동화 등록과 스킬

> herdr automations에 항목을 등록하는 방법과, 긴 프롬프트를 스킬이나 `hc` 템플릿으로 옮겨 자동화에는 몇 줄만 남기는 방법.

## herdr 자동화에 등록한다

앱의 Automations 패널에서 `+`로 연다. cron, 폴더(repo), 작업 공간, 에이전트, 시작 프롬프트를 넣는다. 작업 공간은 **Repo root**를 고른다.

같은 내용이 `automations.yaml`에 저장되므로 파일을 직접 고쳐도 된다. 고친 것은 30초 안에 반영된다. `gate`, `timeout_minutes`, `close_workspace`는 이 파일에 직접 적는다.

| 파일 | 위치 (Windows) |
|---|---|
| 설정 `automations.yaml` | `%USERPROFILE%\.config\herdr\plugins\config\dnzzl.automations\` |
| 실행 기록 `history.jsonl` | `%USERPROFILE%\.local\state\herdr\plugins\dnzzl.automations\` |

이 위치는 소스의 기본값을 읽은 것이다. 환경 변수 `HERDR_PLUGIN_CONFIG_DIR`이 있으면 그 폴더를 쓴다. 그 자리에 없으면 패널에서 항목을 하나 저장한 뒤 `automations.yaml`을 파일 이름으로 찾는다.

```yaml
backend: hc                      # 데스크톱 앱. Windows 에서는 이것뿐이다
automations:
  - name: hourly-resume
    cron: "0 * * * *"            # 매시 정각
    repo: C:\work\parser         # 작업 폴더
    workspace: root              # 패널의 Repo root. 기본으로 이것을 쓴다
    agent: pi
    model: <사내 모델 이름>
    timeout_minutes: 50
    close_workspace: on-success
    gate: ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "if (Test-Path -LiteralPath 'C:\\work\\parser\\.tasks\\2026-12-02-input-check\\STOP') { exit 75 }; exit 0"]
    prompt: |
      작업 폴더: C:/work/parser
      상태 폴더: C:/work/parser/.tasks/2026-12-02-input-check
      (이어서 prompt.md 의 프롬프트 나머지, 또는 스킬을 부르는 두 줄)
```

| 설정 | 값 | 이유 |
|---|---|---|
| `workspace` | `root` (패널의 Repo root) | `repo` 폴더에서 바로 돌고 git을 요구하지 않는다. 회차마다 같은 폴더를 보므로 상태 폴더가 이어진다. 회차마다 space를 새로 열고, `close_workspace`로 정상 종료한 것은 닫을 수 있다. `existing`(패널의 Existing space)도 같은 폴더에서 돌지만 `workspace_id`가 필요하고, 그 space를 닫으면 회차가 전부 실패하며, 탭이 회차 수만큼 쌓인다. 밤새 돈 화면을 한 space에서 탭으로 넘겨 보고 싶을 때만 쓴다 |
| `cron` | `"0 * * * *"` | 5칸 crontab이다. 시험할 때는 `"*/10 * * * *"`로 줄인다 |
| `agent` | `pi` | 앱(`backend: hc`)에서 프롬프트를 받는 에이전트는 `claude`, `pi`, `copilot`(확인됨), `codex`(미확인)다 |
| `timeout_minutes` | `50` | 자동화가 에이전트를 기다리는 시간이다. 넘으면 `failed`로 기록된다. 에이전트를 끝내 주지는 않는다. 프롬프트는 45분에 스스로 멈추고, 잠금 기준 55분은 이 값보다 조금 길게 잡은 것이다. 이 값을 바꾸면 프롬프트의 45분과 55분도 같이 바꾼다 |
| `gate` | `STOP`이 있으면 종료 코드 75 | 회차를 시작하기 전에 도는 명령이다. 75로 끝나면 그 회차는 `skipped`로 기록되고 에이전트가 뜨지 않는다. 끝난 작업을 밤새 깨우는 비용이 프로세스 하나로 줄어든다. 셸을 거치지 않는 인자 목록이라 `powershell.exe`를 직접 적는다. 경로는 작은따옴표로 감싸서 공백이 있어도 된다. 큰따옴표 안이라 역슬래시는 두 번 쓴다. `gate`는 자동화가 Bash를 거치지 않고 직접 실행하므로 Windows 경로 그대로 적는다. 반대로 `prompt` 안의 폴더 두 줄은 pi가 Bash에서 쓰므로 `C:/work/parser`처럼 슬래시로 적는다. 0과 75가 아닌 종료 코드, 60초 초과는 `failed`가 된다 |
| `close_workspace` | `on-success` | 정상으로 끝난 회차의 화면을 닫는다. `existing`과는 같이 쓸 수 없다. 같이 적으면 항목이 거절된다. `existing`에서는 이 줄을 빼고, 쌓인 탭은 아침에 직접 닫는다. 패널에서는 설정할 수 없고 YAML에 적는다. 여기서 "정상"은 에이전트가 답을 끝냈다는 뜻이다. 작업이 `막힘`으로 끝나도 화면은 닫힌다. 작업의 결과는 `log.md`와 `status.md`에서 본다 |

자동화가 대신 해 주는 것과 해 주지 않는 것:

- **겹침은 자동화가 먼저 막는다.** 같은 자동화의 이전 회차가 아직 돌고 있으면 새 회차는 `skipped`가 되고 대기열에 쌓이지 않는다. 다만 패널의 `▶`(지금 실행)는 별도 프로세스라서 돌고 있는 회차를 보지 못한다. `run.lock`을 남겨 둔 이유다.
- **`STOP`은 두 곳에서 본다.** `gate`가 회차 시작 전에 보고, 프롬프트의 [0]2가 한 번 더 본다. `gate` 없이 손으로 돌려도 멈추게 하려는 것이다.
- **PC가 꺼져 있던 동안의 회차는 뒤늦게 한 번 돈다.** 기본값으로 2시간 안이면 깨어난 뒤 시작하고, 그보다 늦으면 `missed`로 기록된다.
- **명령으로도 다룬다.** `herdr-automations list`(일정과 마지막 결과), `herdr-automations run hourly-resume`(지금 실행), `herdr-automations history`(무엇이 언제 어떻게 끝났나).
- **멈출 때**는 패널의 Pause를 켜거나 항목에 `disabled: true`를 넣는다. 이것은 다음 예약을 막을 뿐이다. 이미 돌고 있는 회차는 `STOP` 파일로 멈춘다.
- **작업을 바꿀 때는 세 곳을 같이 바꾼다.** `repo`, 프롬프트의 폴더 두 줄, `gate`의 `STOP` 경로다. `gate`만 옛 상태 폴더를 가리키면, 거기 남은 `STOP` 때문에 새 작업이 한 번도 시작되지 않는다.
- **`history`의 `done`은 작업 성공이 아니다.** 에이전트가 답을 끝냈다는 뜻이다. `설정 대기`나 `건너뜀`으로 한 줄만 답한 회차도 `done`이다.

확인하지 못한 것:

- `timeout_minutes`를 넘기면 자동화는 `failed`로 기록하고 그 회차를 놓아 준다. 소스에는 에이전트를 끝내는 호출이 없다. 그래서 시간이 지난 에이전트가 계속 일하고 있을 수 있다. 다음 회차는 `run.lock`의 소유 터미널을 `hc get`으로 확인해서, 살아 있으면 건너뛴다. 시험 회차에서 실제로 그런지 본다.
- `gate`의 PowerShell 명령이 사내 PC에서 75를 돌려주는지. `STOP`이 없을 때와 있을 때 둘 다 `herdr-automations run`으로 확인한다. 없을 때는 에이전트가 뜨고, 있을 때는 `history`에 `skipped: gate: nothing to do (exit 75)`가 남아야 한다.
- `close_workspace`는 저장소 README가 "실제 예약 실행으로는 아직 확인하지 않았다"고 적고 있다. 이상하면 뺀다.
- Windows는 저장소가 "커뮤니티 지원"으로 분류한다. 관리자가 Windows에서 직접 돌려 보지 않는다.

## 스킬로 만든다

[매시간 프롬프트](./prompt.md)는 길다. 절차를 스킬로 옮기면 자동화에는 서너 줄만 남고, 절차를 고칠 때 한 곳만 고치면 된다.

### 무엇을 어디에 두나

| 곳 | 담는 것 | 바뀌는 때 |
|---|---|---|
| 자동화 프롬프트 | 작업 폴더, 상태 폴더, 정지 확인, 스킬을 부르는 한 줄 | 작업이 바뀔 때 폴더 두 줄만 |
| 스킬 (`SKILL.md`) | [0]~[6] 절차, 파일 형식, 금지 | 절차를 개선할 때 |
| `task.md` | 이번 작업의 목표, 범위, 검증 | 작업마다 |

정지 확인은 스킬 안에도 있지만 자동화 프롬프트에도 남긴다. 스킬을 읽기 전에 멈춰야 `STOP` 이후의 회차가 싸게 끝난다.

### 만드는 순서

1. 스킬 폴더를 만든다. 사용자 전체에 쓰려면 `~/.pi/agent/skills/hourly-resume/`, 그 저장소에서만 쓰려면 저장소의 `.pi/skills/hourly-resume/`이다.
2. 그 안에 `SKILL.md`를 만든다. 머리말에는 `name`과 `description`을 쓰고, 본문에는 [매시간 프롬프트](./prompt.md)의 블록에서 맨 위 두 줄(`작업 폴더:`, `상태 폴더:`)을 뺀 나머지를 그대로 넣는다.

   ```markdown
   ---
   name: hourly-resume
   description: Resume a long-running task once per scheduler tick using a per-task state folder (task.md, status.md, log.md, backup/, run.lock, STOP). Use when a scheduled or hourly prompt asks to continue the unattended task, or names hourly-resume.
   ---

   # 매시간 이어서 하기

   작업 폴더와 상태 폴더는 이 스킬을 부른 프롬프트에 적혀 있다. 상태 폴더가 적혀 있지 않으면
   아무것도 하지 말고 "상태 폴더 없음" 한 줄만 답해라.

   (여기에 "너는 스케줄러가 매시간..." 부터 프롬프트 블록 끝까지 붙여 넣는다)
   ```

3. `description`은 모델이 "지금 이 스킬을 읽어야 하나"를 판단하는 유일한 근거다. 무엇을 하는 스킬인지와 언제 쓰는지를 둘 다 쓴다. 이 폴더의 다른 설정과 같은 이유로 영어로 쓴다.
4. pi를 새로 띄워 스킬이 보이는지 확인한다. 자동 탐색에 의존하지 않으려면 `pi --skill <SKILL.md가 있는 폴더>`로 경로를 직접 준다.
5. 자동화 프롬프트를 아래로 바꾼다.

   ```text
   작업 폴더: <작업 폴더 절대경로>
   상태 폴더: <상태 폴더 절대경로>
   상태 폴더에 STOP 파일이 있으면 그 파일의 첫 줄만 읽고 "정지 상태: <첫 줄>" 한 줄만 답하고 끝내라.
   없으면 hourly-resume 스킬을 읽고 그 절차를 [0]부터 [6]까지 그대로 따라라.
   질문하지 마라.
   ```

6. [퇴근 전 확인](./test.md#퇴근-전-확인)을 스킬 버전으로 다시 한다. 스킬이 실제로 로드됐는지는 첫 회차의 답이 `log.md` 블록 형식인지, `status.md`와 `log.md`가 실제로 생겼는지, 두 번째 회차가 이어서 했는지로 판단한다.

### 스킬로 옮길 때 주의할 것

- **스킬은 부모 세션만 읽는다.** 이 폴더의 설정에서 자식은 스킬을 물려받지 않는다(`inheritSkills: false`). 검토자에게 줄 지시는 스킬 이름이 아니라 [4]f처럼 작업 문장 안에 전부 적는다.
- **스킬은 복사본이다.** 원본은 [매시간 프롬프트](./prompt.md)의 블록이다. 스킬만 고치면 다음에 문서에서 다시 복사할 때 사라진다. 고칠 때는 문서를 먼저 고친다.
- **작업별 내용을 스킬에 넣지 않는다.** 목표나 검증 명령이 스킬에 들어가면 작업마다 스킬을 고쳐야 하고, 프롬프트를 고정한다는 이점이 없어진다.
- **확인하지 못한 것**: 스킬 폴더 위치와 머리말 형식은 pi의 `--skill` 옵션과 일반적인 Agent Skills 규격을 따라 적었다. 사내 pi 버전의 문서에서 탐색 경로와 `/skill:<이름>` 명령이 있는지 확인한다.

### 스킬 대신 `hc` 템플릿으로

`hc` 템플릿도 같은 역할을 한다. herdr 자동화는 앱에서 `agent`와 `model` 대신 `template`을 받는다. 템플릿이 에이전트, 모델, 지시를 가져오고 자동화의 `prompt`는 그 템플릿의 작업 문장으로 들어간다.

`hc --skill`의 설명에 따르면 템플릿은 `~/.config/herdr-core/templates/<이름>.md` 파일이고, 머리말에 `name`, `description`, `command`(모델 포함)를 쓰고 본문에 지시를 쓴다. 본문에 [매시간 프롬프트](./prompt.md)에서 폴더 두 줄을 뺀 나머지를 넣는다.

```yaml
  - name: hourly-resume
    cron: "0 * * * *"
    repo: C:\work\parser
    workspace: root
    template: hourly             # agent 와 model 줄은 지운다. 같이 쓰면 거절된다
    timeout_minutes: 50          # gate, close_workspace 도 그대로 둔다
    prompt: |
      작업 폴더: C:/work/parser
      상태 폴더: C:/work/parser/.tasks/2026-12-02-input-check
      이번 회차를 시작해라.
```

스킬과의 차이는 템플릿이 어떤 프로그램과 모델로 띄울지까지 정한다는 것이다. 스킬은 에이전트가 읽기로 판단해야 읽히지만, 템플릿의 본문은 항상 첫 메시지에 들어간다. 약한 모델에는 이쪽이 더 확실하다. 템플릿의 `command`에 pi의 세션 이어받기 옵션을 넣지 않는다. 회차마다 새 대화여야 한다.

## 관련 문서

- [개요와 설계](./README.md) · [task.md 만들기](./task-md.md) · [매시간 프롬프트](./prompt.md) · [자동화 등록과 스킬](./automations.md) · [시험과 아침 확인](./test.md)
