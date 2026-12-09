#!/usr/bin/env bash
# Fetch the external code this repo runs on, at the pinned commits (docs/UPSTREAM.md).
# Nothing in these folders is ever edited; they are git-ignored here.
#
#   scripts/setup_external.sh            # clone both (skips a folder that already exists)
#
#   upstream/MobileAgent              X-PLUG/MobileAgent @ c4cd0a8, sparse: Mobile-Agent-v3.5 only
#   third_party/open-alternative-jev  ikermoel/open-alternative-jev @ 3689c67 (only used by one S1 test)
set -euo pipefail
J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$J"

UP_URL=https://github.com/X-PLUG/MobileAgent.git
UP_REV=c4cd0a8f9ddedad24dd8a3daf3a56ca69343849f
JEV_URL=https://github.com/ikermoel/open-alternative-jev.git
JEV_REV=3689c67aed7e710cd44f23d41706139f29aae57e

if [[ -d upstream/MobileAgent/.git ]]; then
  echo "[setup] upstream/MobileAgent exists: $(git -C upstream/MobileAgent rev-parse HEAD)"
else
  mkdir -p upstream
  git clone --filter=blob:none --no-checkout "$UP_URL" upstream/MobileAgent
  git -C upstream/MobileAgent sparse-checkout set Mobile-Agent-v3.5
  git -C upstream/MobileAgent checkout --detach "$UP_REV"
fi

if [[ -d third_party/open-alternative-jev/.git ]]; then
  echo "[setup] third_party/open-alternative-jev exists: $(git -C third_party/open-alternative-jev rev-parse HEAD)"
else
  mkdir -p third_party
  git clone "$JEV_URL" third_party/open-alternative-jev
  git -C third_party/open-alternative-jev checkout --detach "$JEV_REV"
fi

test "$(git -C upstream/MobileAgent rev-parse HEAD)" = "$UP_REV" || { echo "upstream not at $UP_REV"; exit 1; }
test -d upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5/android_world || { echo "android_world missing"; exit 1; }
echo "[setup] ok"
