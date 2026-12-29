#!/usr/bin/env bash
# UserPromptSubmit 훅. 사용자가 대화창에 메시지 전체로 "승인" 또는 "승인 <작업>"만 입력하면 ok.sh로 원장에 기록한다.
# 사용자 입력에서만 돈다(모델은 이 훅을 부를 수 없다). 결과는 stdout으로 main-agent 문맥에 들어간다.
# 한계: hc send로 다른 세션이 "승인"을 입력창에 넣으면 같은 입력으로 보인다. guard.sh가 그런 hc send를 막는다(문자열 검사).
input=$(cat)
prompt=$(printf '%s' "$input" | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{process.stdout.write(String(JSON.parse(s).prompt||"").trim())}catch(e){}})')
case "$prompt" in
  승인|"승인 "*) ;;
  *) exit 0 ;;
esac
task=${prompt#승인}; task=${task# }
cd "${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}" || exit 0
# 작업을 생략하면 가장 최근에 바뀐 work/<작업>/ (patches 제외)
[ -n "$task" ] || task=$(ls -td work/*/ 2>/dev/null | grep -v '/patches/' | head -n 1 | xargs -r basename)
if ! printf '%s' "$task" | grep -qE '^[A-Z]+-[0-9]{3}$'; then
  echo "승인 훅: 작업 ID를 찾지 못했습니다('$task'). \"승인 <작업 ID>\"로 다시 입력하세요."
  exit 0
fi
out=$(bash .harness/scripts/ok.sh "$task" 2>&1); rc=$?
echo "승인 훅(사용자 입력 \"$prompt\"): rc=$rc"
echo "$out"
exit 0
