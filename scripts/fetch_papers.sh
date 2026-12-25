#!/usr/bin/env bash
# Re-download every arXiv PDF listed in papers/INDEX.md into papers/pdf/.
set -euo pipefail
cd "$(dirname "$0")/../papers"
mkdir -p pdf
grep -oE '^\| [0-9]{4}\.[0-9]{5}' INDEX.md | tr -d '| ' | sort -u | while read -r id; do
  [ "$id" = "2603.02263" ] && continue  # withdrawn
  [ -s "pdf/$id.pdf" ] || curl -sSL -m 120 -o "pdf/$id.pdf" "https://arxiv.org/pdf/$id"
done
