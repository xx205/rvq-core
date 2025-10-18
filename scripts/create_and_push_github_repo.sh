#!/usr/bin/env bash
set -euo pipefail

# Create a new GitHub repo and push current project safely using a PAT.
#
# Usage:
#   scripts/create_and_push_github_repo.sh <repo-name>
#
# Requirements:
#   - First line of user_name_and_email.txt: GitHub username (second line ignored)
#   - github_token.txt: a Personal Access Token with 'repo' scope

REPO_NAME=${1:-rvq-core}

if [[ ! -f github_token.txt ]]; then
  echo "[ERROR] github_token.txt not found. Aborting." >&2
  exit 1
fi

if [[ ! -f user_name_and_email.txt ]]; then
  echo "[ERROR] user_name_and_email.txt not found. Aborting." >&2
  exit 1
fi

GITHUB_USER=$(sed -n '1p' user_name_and_email.txt | tr -d '\r\n')
# Intentionally ignore the second line (password). Use token instead.
GITHUB_TOKEN=$(sed -n '1p' github_token.txt | tr -d '\r\n')

if [[ -z "$GITHUB_USER" || -z "$GITHUB_TOKEN" ]]; then
  echo "[ERROR] Missing GitHub username or token." >&2
  exit 1
fi

# Initialize git if needed
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git init -b main
fi

# Basic git identity (use noreply email by default)
git config user.name "${GITHUB_USER}"
git config user.email "${GITHUB_USER}@users.noreply.github.com"

# Ensure .gitignore is respected before first commit
git add .
if ! git diff --cached --quiet; then
  git commit -m "chore: initial project skeleton"
fi

# Create the GitHub repository (idempotent if already exists)
API_URL="https://api.github.com/user/repos"
if command -v jq >/dev/null 2>&1; then
  CREATE_PAYLOAD=$(jq -n --arg name "$REPO_NAME" '{name: $name, private: false}')
else
  # Fallback without jq
  CREATE_PAYLOAD='{"name":"'"$REPO_NAME"'","private":false}'
fi

HTTP_CODE=$(curl -sS -o /tmp/gh_create_resp.json -w "%{http_code}" \
  -H "Authorization: token ${GITHUB_TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  -d "$CREATE_PAYLOAD" \
  "$API_URL" || true)

if [[ "$HTTP_CODE" != "201" && "$HTTP_CODE" != "422" ]]; then
  echo "[ERROR] Failed to create repo (HTTP $HTTP_CODE). See /tmp/gh_create_resp.json" >&2
  exit 1
fi

# Use a temporary remote that embeds the token for the push, then scrub it.
SAFE_REMOTE="https://github.com/${GITHUB_USER}/${REPO_NAME}.git"
TEMP_REMOTE="https://${GITHUB_TOKEN}@github.com/${GITHUB_USER}/${REPO_NAME}.git"

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$TEMP_REMOTE"
else
  git remote add origin "$TEMP_REMOTE"
fi

git push -u origin main

# Replace tokenized remote with safe URL to avoid storing credentials in config
git remote set-url origin "$SAFE_REMOTE"

echo "[OK] Pushed to $SAFE_REMOTE (main). Token was not retained in remote URL."
