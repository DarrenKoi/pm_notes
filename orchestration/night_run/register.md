---
tags: [orchestration, night, scheduler, windows, task-scheduler]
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

# 작업 스케줄러 등록

> 실행 파일 `run.cmd`의 원본과, Windows 작업 스케줄러에 등록하고 확인하고 해제하는 명령. [START.md](./START.md)가 이 문서의 틀에 값을 채워 상태 폴더에 `run.cmd`와 `register.md`를 만든다. 등록 명령은 사람이 PowerShell에 붙여 넣는다.

**이 문서의 명령은 Windows에서 돌려 보지 않았다.** macOS에서 썼고, 문법은 Microsoft 문서와 Codex 검토로만 확인했다. [낮 점검](./test.md#낮-점검)을 통과하기 전에는 밤을 걸지 않는다.

## 누가 무엇을 맡나

| 일 | 누가 | 비고 |
|---|---|---|
| 정해진 시각에 깨우기, 도는 시간대 | 작업 스케줄러 (트리거) | |
| 같은 작업의 회차가 겹치지 않게 하기 | 작업 스케줄러 (`IgnoreNew`) | 건너뛴 회차는 `run.cmd`에 들어오지 않아 `runs.log`에도 없다 |
| 끝나지 않는 회차 끊기 | 작업 스케줄러 (실행 시간 제한) | 끊긴 뒤에는 `RUNNING`이 남아 그 밤의 나머지 회차가 돌지 않는다. 스냅샷 실패나 `RUNNING` 삭제 실패 뒤에도 남는다 |
| 이전 회차가 끝났는지 확인 | `run.cmd` (`RUNNING` 폴더) | 끝났다고 확인되지 않으면 에이전트를 부르지 않는다 |
| 작업 시작 전 원본 보관 | `run.cmd` (`snapshot` 폴더) | 작업당 한 번. 뺀 폴더와 폴더 밖을 가리키는 링크의 대상은 담지 않는다 |
| 회차의 시작, 종료 코드, 에이전트 출력 기록 | `run.cmd` (`runs.log`, `agent-out.log`) | 에이전트가 뜨지도 못한 회차도 여기에는 남는다 |
| 작업이 어디까지 됐는지, 죽은 회차의 뒷정리, 검증 | 에이전트 ([매시간 절차](./prompt.md)) | |
| 예약 멈추기, `RUNNING` 풀기 | 사람 | |

## 실행 파일 (`run.cmd`)

상태 폴더에 이 내용 그대로 둔다. 바꾸는 곳은 `call`이 든 줄의 괄호 안, 에이전트 명령뿐이다. 괄호 밖의 출력 넘기기는 그대로 둔다.

```bat
@echo off
rem night_run launcher. Keep this file ASCII only.
rem State folder = this file's folder. Work folder = the task's "Start in" folder.
set "S=%~dp0"
if exist "%S%STOP" (>>"%S%runs.log" echo %DATE% %TIME% skip STOP& exit /b 0)
if not exist "%S%run-prompt.txt" (>>"%S%runs.log" echo %DATE% %TIME% error no run-prompt.txt& exit /b 2)
mkdir "%S%RUNNING" 2>nul || (>>"%S%runs.log" echo %DATE% %TIME% skip RUNNING& exit /b 3)
if exist "%S%snapshot.ready" goto run
if exist "%S%snapshot\" (>>"%S%runs.log" echo %DATE% %TIME% error snapshot incomplete& exit /b 4)
robocopy "%CD%" "%S%snapshot" /E /XJ /SL /R:1 /W:1 /NFL /NDL /NP >>"%S%runs.log"
if errorlevel 8 (>>"%S%runs.log" echo %DATE% %TIME% error snapshot failed& exit /b 4)
>"%S%snapshot.ready" echo %DATE% %TIME%
if not exist "%S%snapshot.ready" (>>"%S%runs.log" echo %DATE% %TIME% error snapshot.ready not written& exit /b 4)
:run
>>"%S%runs.log" echo %DATE% %TIME% start
( call pi -p "Read the file %S%run-prompt.txt as UTF-8 text and follow it exactly." ) >>"%S%agent-out.log" 2>&1
set "rc=%ERRORLEVEL%"
>>"%S%runs.log" echo %DATE% %TIME% exit %rc%
rmdir "%S%RUNNING" || (>>"%S%runs.log" echo %DATE% %TIME% error RUNNING not removed& exit /b 5)
exit /b %rc%
```

| 줄 | 하는 일 | 이유 |
|---|---|---|
| `set "S=%~dp0"` | 상태 폴더를 이 파일의 위치에서 얻는다 | 경로를 파일에 적지 않는다. 그래서 파일은 ASCII로만 남고, 경로에 한글이나 공백이 있어도 된다. cmd는 한글이 든 UTF-8 배치 파일을 틀리게 읽는다 |
| `STOP` 확인 | 있으면 에이전트를 부르지 않는다 | 끝난 작업에 매시간 모델을 깨우지 않는다 |
| `mkdir RUNNING` | 폴더가 이미 있으면 건너뛴다 | 이전 회차가 끝났다고 확인되지 않은 것이다. 만들기와 확인이 한 번에 되므로 두 회차가 같이 통과하지 못한다 |
| `robocopy` | 첫 회차 직전에 작업 폴더를 `snapshot`에 복사한다. 폴더 밖을 가리키는 링크(junction, 심볼릭 링크)는 따라가지 않는다 | 모델이 백업이나 복구를 틀려도 아침에 되돌릴 원본이 남는다. 복사가 실패하거나 도중에 끊기면 그 뒤로는 돌지 않는다 |
| `call ... -p "Read the file ..."` | 에이전트를 한 번 돌린다 | 명령줄에는 영문 한 줄만 넘긴다. 여러 줄 한글 프롬프트를 인수로 넘기는 것은 셸마다 깨지는 방식이 다르다 |
| `exit /b %rc%` | 에이전트의 종료 코드를 작업의 결과로 넘긴다 | 스케줄러의 "마지막 실행 결과"에서 실패가 보인다. `0`은 프로세스가 끝났다는 뜻일 뿐이고 작업의 성공은 `log.md`로 본다 |

지켜야 할 것이 있다.

- **상태 폴더는 작업 폴더 밖에 둔다.** 안에 있으면 스냅샷이 자기 자신을 복사한다.
- **작업 폴더가 드라이브 맨 위(`C:\`)면 안 된다.** 큰 폴더면 스냅샷이 오래 걸리고 디스크를 쓴다. 감당할 수 없으면 `robocopy` 줄에 `/XD node_modules .venv`처럼 뺄 폴더를 적는다. 스냅샷을 아예 뜨지 않으려면 상태 폴더에 빈 `snapshot.ready` 파일을 미리 만든다. 그때는 되돌릴 원본이 단위별 `backup/`뿐이다.
- **`RUNNING`이 남으면 사람이 푼다.** 실행 파일이 강제로 끝났거나(시간 제한, 재부팅), 스냅샷이 실패했거나, 폴더를 지우지 못한 것이다. [아침 확인](./test.md#running이-남아-있을-때)의 순서대로 한다.
- **경로에 `%`나 `!`가 있으면 쓰지 않는다.** 시험하지 않았다.

### 에이전트 명령 줄

에이전트 CLI마다 다른 것은 이 한 줄이다. 절차 프롬프트는 같다. 줄에 넣어야 하는 것은 셋이다.

1. 대화 없이 한 번 돌고 끝나는 실행 방식
2. 도구 실행을 사람에게 묻지 않게 하는 옵션. 없으면 첫 회차가 승인을 기다리며 시간 제한까지 멈춰 있다
3. 모델 지정 (기본 모델이 아닌 것을 쓸 때)

| CLI | 줄의 모양 | 확인 |
|---|---|---|
| pi (사내) | `( call pi -p "Read the file ..." )` | 미검증. 9월 판이 `pi -p`를 썼다. 모델과 승인 옵션은 `pi --help`로 확인해 같은 줄에 넣는다 |
| Claude Code | `( call claude -p "Read the file ..." )` + 승인 옵션 | 미검증. 승인 옵션은 `claude --help`로 확인한다 |
| Codex | `( call codex exec "Read the file ..." )` + 승인 옵션 | 미검증. `codex exec --help`로 확인한다 |
| 그 밖 | 그 CLI의 비대화 실행 방식 | 낮 점검 3번을 통과한 줄만 쓴다 |

`call`은 CLI가 `.cmd`로 설치돼 있을 때 배치 파일로 돌아오게 한다. `.exe`여도 그대로 둔다. 출력 넘기기는 `call` 줄 안이 아니라 괄호 밖에 건다.

승인을 끄면 에이전트는 등록한 계정의 권한으로 무엇이든 한다. "시작 위치"는 시작하는 폴더일 뿐이고 폴더 밖 접근을 막지 않는다. 쓰기 범위를 좁히는 옵션이 CLI에 있으면 쓴다. 이 한계는 [개요의 알려진 한계](./README.md#알려진-한계)에 적었다.

## 등록한다

사람이 PowerShell 창에 붙여 넣는다. 에이전트에게 시키지 않는다. 처음 돌려 보는 명령이라 실패했을 때 사람이 오류를 직접 봐야 한다. 관리자 창이 아닌 보통 창에서 한다.

```powershell
$S = '<상태 폴더. 예: C:\work\night\task1\2026-12-02-task1>'
$W = '<작업 폴더. 예: C:\work\parser>'
$N = 'night-run-<작업 이름>'
$T = '<시작 일시. 예: 2026-12-02 19:00>'

$action    = New-ScheduledTaskAction -Execute "$S\run.cmd" -WorkingDirectory $W
$trigger   = New-ScheduledTaskTrigger -Once -At (Get-Date $T) `
               -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Hours 11)
$settings  = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew `
               -ExecutionTimeLimit (New-TimeSpan -Hours 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$cred      = Get-Credential -UserName "$env:USERDOMAIN\$env:USERNAME" -Message 'night_run: Windows 로그인 비밀번호'

Register-ScheduledTask -TaskName $N -Action $action -Trigger $trigger -Settings $settings `
  -User $cred.UserName -Password $cred.GetNetworkCredential().Password -RunLevel Limited
Remove-Variable cred
Get-ScheduledTaskInfo -TaskName $N | Format-List NextRunTime, LastRunTime, LastTaskResult
```

| 값 | 뜻 | 바꿀 때 |
|---|---|---|
| `$T`, 1시간, 11시간 | `$T`에 시작해 1시간마다 11시간 동안. 19시면 06시까지 12번이다. 하룻밤만 돈다 | `$T`는 날짜까지 적고 지금보다 뒤여야 한다. 등록한 뒤 `NextRunTime`이 그 값인지 본다. 다음 날 밤에 또 돌리거나 멈춘 것을 다시 켤 때는 `$T`를 새로 적어 다시 등록한다. 같은 이름의 예약이 있으면 먼저 지운다 |
| `IgnoreNew` | 이전 회차가 도는 동안 새 회차를 시작하지 않는다 | 바꾸지 않는다 |
| 실행 시간 제한 3시간 | 회차 하나가 3시간을 넘기면 스케줄러가 끊는다 | 회차는 보통 45분 안에 스스로 끝난다. 이 값은 멈춰 버린 회차를 끊는 용도다. 끊기면 `RUNNING`이 남아 그 밤은 거기서 끝난다. 마지막 회차도 시작한 뒤 최대 3시간을 돌 수 있으니, 아침에는 예약을 멈추고 끝난 것을 확인한 뒤에 작업 폴더를 쓴다 |
| `Get-Credential`, `-User`, `-Password`, `Limited` | 계정과 비밀번호를 스케줄러에 저장해, 로그온해 있지 않아도 보통 권한으로 돈다 | 비밀번호는 뜨는 창에만 넣는다. 명령 줄이나 파일에 적지 않고 에이전트에게 알려 주지도 않는다. 저장이 막혀 있으면 아래의 [비밀번호를 저장할 수 없을 때](#비밀번호를-저장할-수-없을-때)로 간다 |

하룻밤만 도는 것이 기본이다. 매일 밤 돌리려면 `-Once` 대신 매일 트리거에 같은 반복을 붙인다. 이 모양은 확인하지 않았다.

```powershell
$daily = New-ScheduledTaskTrigger -Daily -At '19:00'
$daily.Repetition = $trigger.Repetition      # 위에서 만든 $trigger 의 반복을 옮긴다
Set-ScheduledTask -TaskName $N -Trigger $daily
```

### 비밀번호를 저장하면 달라지는 것

- **로그오프해도, 재시작한 뒤에도 돈다.** 다만 재시작으로 끊긴 회차의 `RUNNING`은 남는다.
- **비밀번호를 바꾸면 그날부터 돌지 않는다.** 회사의 주기적 변경 뒤에는 예약을 지우고 다시 등록한다. `runs.log`에 줄이 없고 `LastTaskResult`가 로그온 실패로 나온다.
- **계정에 "일괄 작업으로 로그온" 권한이 있어야 한다.** 없으면 등록할 때 경고가 나오거나 회차가 시작하지 못한다. 회사 정책으로 막혀 있는지는 낮 점검으로만 알 수 있다.
- **화면이 없는 세션에서 돈다.** 콘솔 창이 뜨지 않는다. 연결해 둔 네트워크 드라이브(`Z:` 같은 것)는 보이지 않으니 작업 폴더와 상태 폴더는 로컬 디스크에 둔다. 에이전트 CLI의 로그인 정보가 이 세션에서도 읽히는지는 낮 점검에서 확인한다.

### 비밀번호를 저장할 수 없을 때

정책으로 저장이 막혀 있으면 로그온해 있을 때만 도는 방식으로 등록한다. `$cred` 줄을 빼고 등록 줄을 아래로 바꾼다. 퇴근할 때 로그오프하지 않고 화면만 잠가야 하고, 회차마다 콘솔 창이 하나 떴다가 닫힌다.

```powershell
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $N -Action $action -Trigger $trigger -Settings $settings -Principal $principal
```

### 화면에서 넣을 때

PowerShell 명령이 막혀 있으면 작업 스케줄러(`taskschd.msc`)의 "작업 만들기"에서 같은 값을 넣는다. 등록한 뒤 확인할 때도 이 표를 쓴다.

| 탭 | 칸 | 값 |
|---|---|---|
| 일반 | 보안 옵션 | "사용자의 로그온 여부에 관계없이 실행". "암호를 저장 안 함"은 끈다. "가장 높은 수준의 권한으로 실행"도 끈다. 확인을 누르면 뜨는 창에 계정과 비밀번호를 넣는다 |
| 트리거 | 새로 만들기 | 한 번, 시작은 정한 시작 일시(`$T`). "작업 반복 간격" 1시간, "기간"은 정한 반복 기간(예: 11시간) |
| 동작 | 프로그램/스크립트 | `run.cmd`의 전체 경로 |
| 동작 | 시작 위치 | 작업 폴더. 따옴표 없이 적는다 |
| 조건 | 전원 | "컴퓨터의 AC 전원이 켜져 있는 경우에만 작업 시작"을 끈다 |
| 설정 | 다음 시간 이상 작업이 실행되면 중지 | 3시간 |
| 설정 | 작업이 이미 실행 중이면 | "새 인스턴스 시작 안 함" |

## 밤을 잃는 가장 흔한 이유

회차 겹침보다 이것들이 먼저다.

- **절전.** PC가 절전에 들어가면 아무것도 돌지 않는다. 전원 설정에서 끄거나 PowerShell에서 `powercfg /change standby-timeout-ac 0`을 실행한다. 화면만 꺼지는 것은 괜찮다.
- **비밀번호 변경.** 저장해 둔 비밀번호가 맞지 않으면 회차가 시작하지 못한다. 바꾼 뒤에는 다시 등록한다.
- **야간 재시작.** 보안 패치로 PC가 재시작되면 그 밤의 나머지를 잃고 `RUNNING`이 남는다.
- **승인 대기.** 에이전트 명령 줄에 승인 옵션이 빠지면 첫 회차가 멈춘 채 3시간을 쓴다.
- **스케줄러 환경.** 스케줄러가 띄운 프로세스는 PATH, 프록시, 인증 변수가 내 터미널과 다를 수 있다. 낮 점검을 손으로가 아니라 예약 작업으로 하는 이유다.

## 확인하고 멈추고 지운다

```powershell
$N = 'night-run-<작업 이름>'
Get-ScheduledTaskInfo -TaskName $N | Format-List NextRunTime, LastRunTime, LastTaskResult   # 다음 시각과 마지막 결과
Get-ScheduledTask -TaskName $N | Select-Object State                                        # Running 이면 지금 돌고 있다
Start-ScheduledTask -TaskName $N        # 지금 한 번 돌린다. 예약으로 도는 중에는 쓰지 않는다
Stop-ScheduledTask -TaskName $N         # 돌고 있는 회차를 끊는다. RUNNING 이 남는다
Disable-ScheduledTask -TaskName $N      # 예약을 멈춘다. 등록은 남는다
Enable-ScheduledTask -TaskName $N
Unregister-ScheduledTask -TaskName $N -Confirm:$false   # 등록을 지운다
```

멈추는 방법은 세 가지고 세기가 다르다.

| 하고 싶은 것 | 방법 | 결과 |
|---|---|---|
| 다음 회차부터 안 돌게 | 상태 폴더에 `STOP` 파일을 만든다 (빈 파일이면 된다) | 돌고 있는 회차는 다음 확인 지점에서 "수동 정지"로 끝난다. 새 회차는 에이전트를 부르지 않는다 |
| 예약 자체를 멈춤 | `Disable-ScheduledTask` | 돌고 있는 회차는 끝까지 돈다 |
| 지금 도는 회차를 끊음 | `Stop-ScheduledTask` | 고치던 파일이 반쯤 남을 수 있다. `RUNNING`이 남으므로 [푸는 순서](./test.md#running이-남아-있을-때)를 따른다 |

같은 작업 폴더를 고치는 작업은 하나만 등록한다. `IgnoreNew`와 `RUNNING`은 작업 하나 안에서만 듣는다.

낮 점검에서 스케줄러의 동작이 기대와 다르면, 19시에 한 번만 시작해 실행 파일 안에서 회차를 차례로 도는 방식이 대안이다. 이전 회차가 끝나야 다음이 시작하므로 겹침이 구조상 생기지 않는다. 이 문서에는 넣지 않았다.

## 관련 문서

- [개요](./README.md) · [시작 파일](./START.md) · [매시간 절차](./prompt.md) · [task.md 만들기](./task-md.md) · [시험과 아침 확인](./test.md)
