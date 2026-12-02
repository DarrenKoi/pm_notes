# 4단계: 패널 등록

> 패널을 쓸 수 있게 된 날 하는 일이다. [START.md](./START.md)가 만든 값을 그대로 넣는다.

순서: [1 저장소 정보](./01-repos.md) → [2 문제 목록](./02-problems.md) → [3 스케줄러 만들기](./START.md) → **4 패널 등록**

## 넣을 값

상태 폴더의 `panel.md`에 적힌 값을 넣는다. 칸마다의 이유는 [자동화 등록](./automations.md)에 있다.

| 칸 | 값 |
|---|---|
| NAME | `panel.md`의 값 |
| SCHEDULE | `panel.md`의 값. Custom이면 "Next:" 줄에서 다음 시각을 확인한다 |
| REPO | 고칠 폴더 (둘이면 첫째) |
| RUNS IN | Repo root |
| CLOSE WORKSPACE | 켠다 |
| AGENT | `pi` |
| MODEL | `HCP-Big-Latest` |
| PROMPT | `panel-prompt.txt`의 내용 전부 |
| TIMEOUT (MINUTES) | `120` |
| MCP CONFIG | 비운다 |

## 순서

1. 처음 쓰는 것이면 [시험 순서](./test.md)를 연습용 폴더에서 먼저 한다.
2. 위 값으로 항목을 만든다.
3. [퇴근 전 확인](./test.md#퇴근-전-확인)을 한다.
4. [문제 목록](./02-problems.md)의 상태를 바꾼다. 방안만이면 `방안 실행 중`, 바로 구현이면 `구현 중`.
5. 아침에 상태 폴더를 본다. 방안만이면 [아침에 확인한다](./prompt-plan.md#아침에-확인한다), 바로 구현이면 [아침 확인](./test.md)을 따른다.
6. 방안이 나왔으면 pi에 START.md를 다시 가리킨다. pi가 승인 여부를 묻고, 승인하면 구현용 상태 폴더에 `task.md`, `panel-prompt.txt`, `panel.md`를 새로 만든다.
7. 패널에서 그 항목을 Pause하고 이전 회차의 터미널이 끝났는지 확인한다. PROMPT와 REPO를 새 `panel.md`의 값으로 바꾸고 "Next:" 줄에서 다음 시각을 확인한 뒤 다시 켠다. PROMPT만 바꾸고 REPO를 그대로 두지 않는다.

## 만든 작업을 고칠 때

그 항목을 Pause하고 pi에 [FIX.md](./FIX.md)를 가리킨다. 새 시도로 다시 만들어졌으면 PROMPT와 REPO를 새 `panel.md`의 값으로 같이 바꾼다.

## 문서 폴더를 옮기거나 절차를 고칠 때

패널의 PROMPT에는 `prompt.md`의 절대경로가 들어 있다. 등록된 작업은 회차마다 그 파일을 읽는다.

- 문서 폴더를 옮기면 등록된 작업은 절차 파일을 찾지 못하고 "설정 오류" 한 줄만 답한다. 옮기기 전에 그 항목들을 Pause하고, 옮긴 뒤 pi에 "START.md 를 읽고 `<문제 ID>` 의 패널 파일만 다시 만들어 줘"라고 해서 PROMPT를 바꿔 넣는다.
- `prompt.md`나 `prompt-plan.md`를 고치면 등록된 모든 작업이 다음 회차부터 새 절차로 돈다. 고치기 전에 Pause하고, 연습용 폴더에서 한 번 돌려 본 뒤 다시 켠다.
