#!/usr/bin/env bash
# Collect /results/*.json from finished bayes-* job pods into the local results/ dir,
# then they can be committed. Jobs auto-GC (ttlSecondsAfterFinished=24h), so run this
# promptly after a job Completes.
#
# Usage:
#   scripts/collect_results.sh                 # all completed bayes-* pods
#   scripts/collect_results.sh bayes-ncurve    # only pods whose name matches the filter
#
# Env: KUBECONFIG (default ~/.kube/config), NS (default mfsada).
set -euo pipefail

export KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
NS="${NS:-mfsada}"
FILTER="${1:-bayes-}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/results"
mkdir -p "$DEST"

echo "Namespace=$NS  filter=$FILTER  dest=$DEST"

# Find pods (job pods carry the job name as a prefix) that match the filter and are
# Succeeded or Running (results may exist mid-run for long jobs).
pods=$(kubectl -n "$NS" get pods --no-headers -o custom-columns=":metadata.name,:status.phase" \
        | awk -v f="$FILTER" '$1 ~ f && ($2=="Succeeded" || $2=="Running") {print $1}')

if [[ -z "$pods" ]]; then
  echo "No matching pods found."
  exit 0
fi

for pod in $pods; do
  echo "=== $pod ==="
  # List json files under /results in the pod; copy each one out, prefixed by pod name.
  files=$(kubectl -n "$NS" exec "$pod" -- sh -c 'ls /results/*.json 2>/dev/null || true' || true)
  if [[ -z "$files" ]]; then
    echo "  (no /results/*.json)"
    continue
  fi
  for f in $files; do
    base=$(basename "$f")
    out="$DEST/$base"
    if kubectl -n "$NS" cp "$pod:$f" "$out" >/dev/null 2>&1; then
      echo "  pulled $base"
    else
      echo "  FAILED to pull $f"
    fi
  done
done

echo "Done. Review and 'git add results/ && git commit'."
