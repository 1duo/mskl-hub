#! /bin/sh
# The whole point, end to end, in one script.
#
# It resolves the kernel the way an application does, plans the model, opens the
# device, and generates. No submodule, no code generation, no cross-compile.
#
# usage: ./examples/e2e.sh [variant] [weights] [manifest] [tokenizer]
set -eu

VARIANT="${1:-build/sdk-v73}"
WEIGHTS="${2:?weights.hexmo.bin}"
MANIFEST="${3:?manifest.json}"
TOKENIZER="${4:-}"
PYTHON="${PYTHON:-python}"

echo "== 1. what is this variant"
"$PYTHON" -m mskl_hub.cli info "$VARIANT"

echo
echo "== 2. is it intact"
"$PYTHON" -m mskl_hub.cli verify "$VARIANT"

echo
echo "== 3. what model does it run"
"$PYTHON" -m mskl_hub.cli plan "$VARIANT"

echo
echo "== 4. how it composes"
"$PYTHON" -m mskl_hub.cli compose "$VARIANT" --weights "$WEIGHTS" --manifest "$MANIFEST"

echo
echo "== 5. run it"
"$PYTHON" -m mskl_hub.cli bench "$VARIANT" --weights "$WEIGHTS" --manifest "$MANIFEST" --tokens 16

if [ -n "$TOKENIZER" ]; then
  echo
  echo "== 6. text in, text out"
  "$PYTHON" -m app.chat "The capital of France is" \
      --kernel "$VARIANT" --weights "$WEIGHTS" --manifest "$MANIFEST" \
      --tokenizer "$TOKENIZER" --max-tokens 16
fi
