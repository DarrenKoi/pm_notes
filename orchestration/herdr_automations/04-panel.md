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
4. [문제 목록](./02-problems.md)의 상태를 바꾼다. 방안만이면 `방안 확인 중`, 바로 구현이면 `구현 중`.
5. 아침에 상태 폴더를 본다. 방안만이면 [아침에 확인한다](./prompt-plan.md#아침에-확인한다), 바로 구현이면 [아침 확인](./test.md)을 따른다.
6. 방안을 승인했으면 [템플릿 C](./prompt-plan.md#템플릿-c-승인한-방안을-taskmd로-옮기기)로 구현용 `task.md`를 만들고, PROMPT를 새 `panel-prompt.txt`로 바꿔 넣는다. pi에 START.md를 다시 가리키면 이 일을 해 준다.
