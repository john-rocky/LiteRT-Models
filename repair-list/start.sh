#!/bin/bash
# start.sh : starts the model's server and the page on this Mac. The first time it downloads the model. Control + C stops both.
# config.json keeps LiteRT-LM from writing a second copy of the model's numbers to the disk; the first answer after a start then takes longer.
set -eu
cd "$(dirname "$0")"
command -v uvx > /dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
for port in 8000 9379; do
  if nc -z localhost $port 2> /dev/null; then echo "Another program uses port $port on this Mac. Stop it first."; exit 1; fi
done
lm() { uvx --from litert-lm==0.21.0 litert-lm "$@"; }
[ -e "${LITERT_LM_DIR:-$HOME/.litert-lm}/models/MiniCPM-o-5_5/model.litertlm" ] ||
  lm import --from-huggingface-repo=litert-community/MiniCPM-o-5_5 MiniCPM-o-5_5_int4.litertlm MiniCPM-o-5_5
trap 'kill $(jobs -p) 2> /dev/null' EXIT
uv run --no-project python -m http.server 8000 --bind 127.0.0.1 > /dev/null 2>&1 &
{ until nc -z localhost 9379 2> /dev/null; do sleep 0.5; done; echo "Ready: open http://localhost:8000 in Chrome. Control + C stops the page and the model."; } &
lm serve --config config.json --cors-origin http://localhost:8000
