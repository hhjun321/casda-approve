#!/usr/bin/env bash
# 짧은 승인. 사용자만 실행한다. 보통은 대화창에 "승인"만 입력한다(.harness/hooks/user_ok.sh가 호출).
#   직접 실행: ! bash .harness/scripts/ok.sh <작업> [항목] ["<범위>"]
#   승인자: git config user.name
#   항목(생략 시): spec.md에 "작은 작업 합치기 적용"이 있으면 tasks(산출물 spec.md),
#                 그 밖에는 spec → plan → tasks → implement 중 원장에 없는 첫 항목
#   산출물: spec=spec.md / plan=plan.md + work/<작업>/*.md(spec·tasks·corrections 제외) / tasks=tasks.md
#           implement=evidence/*/reviews/<작업>-*.md / 합친 작업 tasks=spec.md
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || { echo "usage: ok.sh <작업> [항목] [\"<범위>\"]" >&2; exit 2; }
task=$1 item=${2:-} scope=${3:-"대화창 승인"}
who=$(git config user.name || true)
[ -n "$who" ] || { echo "거부: git config user.name 이 비어 있습니다" >&2; exit 1; }
w="work/$task"
[ -f "$w/spec.md" ] || { echo "거부: $w/spec.md 없음" >&2; exit 1; }
has() { grep -F "\"task\":\"$task\"" .harness/ledger.jsonl 2>/dev/null | grep -qF "\"item\":\"$1\""; }
merged=0; grep -q '작은 작업 합치기 적용' "$w/spec.md" && merged=1
if [ -z "$item" ]; then
  if [ "$merged" = 1 ]; then item=tasks
  else for s in spec plan tasks implement; do has "$s" || { item=$s; break; }; done
  fi
  [ -n "$item" ] || item=implement
fi
case "$item" in
  spec) files="$w/spec.md" ;;
  plan) files="$w/plan.md $(ls "$w"/*.md | grep -vE '/(spec|plan|tasks|corrections)\.md$' | tr '\n' ' ')" ;;
  tasks) if [ "$merged" = 1 ]; then files="$w/spec.md"; else files="$w/tasks.md"; fi ;;
  implement) files=$(ls evidence/*/reviews/"$task"-*.md 2>/dev/null | tr '\n' ' ') ;;
  *) echo "거부: 알 수 없는 항목 $item (spec|plan|tasks|implement)" >&2; exit 2 ;;
esac
[ -n "${files// /}" ] || { echo "거부: $item 산출물이 없습니다" >&2; exit 1; }
echo "승인: $task $item / 승인자 $who / 산출물: $files"
# shellcheck disable=SC2086
exec bash .harness/scripts/approve.sh "$task" "$item" "$who" "$scope" $files
