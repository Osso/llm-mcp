#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

cargo install --force --path .

echo "Installed llm-mcp to ~/.cargo/bin"
