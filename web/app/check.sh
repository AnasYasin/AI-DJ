#!/usr/bin/env bash
# Builds the page and checks it in a headless browser:  web/app/check.sh [set second | home] [set.json]
# Prints the harness JSON (src/harness.ts) and writes shots/<second>.png, a screenshot to look at.
# The set is the techno set with every gimmick, copied from where the mixer wrote it.
set -euo pipefail
cd "$(dirname "$0")"
at=${1:-380}
cp "${2:-../../data/interim/mixes/techno_repeat/set.json}" public/set.json
npm run build --silent
node node_modules/vite/bin/vite.js preview --port 4173 --strictPort > /dev/null 2>&1 &
server=$!
trap 'kill $server' EXIT
until curl -s localhost:4173 > /dev/null; do sleep 0.2; done
chrome="timeout 60 google-chrome --headless=new --no-sandbox --hide-scrollbars"
mkdir -p shots
$chrome --virtual-time-budget=20000 --dump-dom "http://localhost:4173/?test" 2> /dev/null |
  grep -o 'RESULT.*END' | sed 's/^RESULT//; s/END$//' | node -e 'console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0, "utf8")), null, 1))'
[ "$at" = home ] && url="http://localhost:4173/" || url="http://localhost:4173/?t=$at"
$chrome --window-size=1680,1000 --virtual-time-budget=3000 --screenshot="shots/$at.png" "$url" 2> /dev/null
echo "screenshot: $PWD/shots/$at.png"
