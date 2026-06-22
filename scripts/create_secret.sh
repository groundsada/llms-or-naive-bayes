#!/usr/bin/env bash
# Create/replace the 'llm-secret' Secret in the mfsada namespace WITHOUT writing the
# token into any committed file (this repo is public). Reads the token from the
# environment (or prompts), then applies it via kubectl.
#
# Usage:
#   NRP_LLM_TOKEN=xxxxx scripts/create_secret.sh
#   HF_TOKEN=hf_xxx NRP_LLM_TOKEN=xxxxx scripts/create_secret.sh
set -euo pipefail

export KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
NS="${NS:-mfsada}"

NRP_LLM_TOKEN="${NRP_LLM_TOKEN:-}"
HF_TOKEN="${HF_TOKEN:-}"

if [[ -z "$NRP_LLM_TOKEN" ]]; then
  read -rsp "NRP managed-endpoint token: " NRP_LLM_TOKEN
  echo
fi
if [[ -z "$NRP_LLM_TOKEN" ]]; then
  echo "ERROR: NRP token is required." >&2
  exit 1
fi

kubectl -n "$NS" create secret generic llm-secret \
  --from-literal=nrp_token="$NRP_LLM_TOKEN" \
  --from-literal=hf_token="$HF_TOKEN" \
  --dry-run=client -o yaml | kubectl apply -f -

echo "Secret 'llm-secret' applied to namespace $NS."
