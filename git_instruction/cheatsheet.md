---
tags: [git, cheatsheet]
last_updated: 2026-11-30
note_kind: "명령어 요약"
---

# Git 명령어 요약

> 초급, 중급, 고급 deck의 명령을 한 장에. 자세한 설명은 각 deck 참고.

## 초급: 혼자 쓰기

| 하고 싶은 일 | 명령 |
|---|---|
| 사용자 등록 (PC마다 1회) | `git config --global user.name "이름"`, `git config --global user.email "메일"` |
| SSH 키 만들기 | `ssh-keygen -t ed25519 -C "메일"` |
| GitLab 연결 확인 | `ssh -T git@gitlab.example.com` |
| 저장소 받기 | `git clone 주소` |
| 상태 보기 | `git status` |
| 최신 받기 | `git pull` |
| 커밋할 파일 고르기 | `git add 파일` |
| 기록 | `git commit -m "메시지"` |
| 올리기 | `git push` (처음: `git push -u origin 브랜치`) |
| 바뀐 내용 보기 | `git diff` |
| 이력 보기 | `git log --oneline` |
| 수정 취소 (add 전) | `git restore 파일` |
| add 취소 | `git restore --staged 파일` |
| 방금 커밋 고치기 (push 전) | `git commit --amend` |
| 이미 올린 파일 추적 끊기 | `git rm --cached 파일` |

## 중급: 팀과 쓰기

| 하고 싶은 일 | 명령 |
|---|---|
| 브랜치 만들고 이동 | `git switch -c feature/이름` |
| 브랜치 이동 | `git switch 이름` |
| 브랜치 목록 | `git branch -a` |
| main 최신 내용 반영 | `git merge main` 또는 `git rebase origin/main` (내 브랜치만) |
| 충돌 해결 후 | `git add 파일`, `git commit` (rebase 중이면 `git rebase --continue`) |
| rebase 그만두기 | `git rebase --abort` |
| 하던 작업 치우기 | `git stash push -u -m "메모"` |
| 치운 작업 꺼내기 | `git stash pop` |
| 이력 그래프 | `git log --oneline --graph --all` |
| 두 브랜치 차이 | `git diff main..feature/이름` |
| 줄별 작성자 | `git blame -L 10,20 파일` |
| 올린 커밋 취소 | `git revert 해시` |
| 올리기 전 커밋 취소 | `git reset HEAD~1` (`--hard`는 파일 변경까지 삭제) |
| 태그 | `git tag -a v1.0.0 -m "설명"`, `git push origin v1.0.0` |
| 지워진 원격 브랜치 정리 | `git fetch --prune` |

## 고급: 이력 관리와 자동화

| 하고 싶은 일 | 명령 |
|---|---|
| 커밋 정리 | `git rebase -i main` (pick, reword, squash, fixup, drop) |
| 정리용 커밋 표시 | `git commit --fixup 해시`, `git rebase -i --autosquash main` |
| 정리 후 올리기 | `git push --force-with-lease` |
| 커밋 하나 옮기기 | `git cherry-pick -x 해시` |
| 원인 커밋 찾기 | `git bisect start`, `git bisect bad`, `git bisect good 태그`, `git bisect reset` |
| 자동 bisect | `git bisect run 테스트명령` |
| HEAD 이동 기록 | `git reflog` |
| 날린 커밋 살리기 | `git branch rescue 해시` |
| 큰 파일 LFS | `git lfs install`, `git lfs track "*.pt"` |
| 이력에서 파일 제거 | `git filter-repo --invert-paths --path 파일` (먼저 비밀 값 교체) |
| pre-commit 설치 | `pip install pre-commit`, `pre-commit install` |
