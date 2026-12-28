#!/usr/bin/env bash
# Puts a version on the server:  sudo deploy/update.sh <image tag>
# The tag is the commit. GitHub runs this after a merge to main. By hand it goes back to any older one.
# It waits up to 30 minutes until nobody listens (NOW=1 skips that), because an update ends every set.
# When the new version is not well, the last good one is started again and this fails.
set -euo pipefail
tag=${1:?which image tag}
cd "$(dirname "$0")"
set -a; . /srv/aidj/server.env; set +a   # REPO, SITE, SECRET, AWS_DEFAULT_REGION
good=/srv/aidj/good                       # the tag that was last started and well
exec 9>/run/aidj-update.lock; flock 9     # one update at a time

health() { curl -fsS -m 60 http://127.0.0.1:8000/api/health 2>/dev/null; }

start() {
  IMAGE=$REPO:$1 docker compose -f compose.yml up -d --remove-orphans || return 1
  # Caddy holds the config file it was started with: the checkout puts a new file beside it, which
  # the container does not see. So it is handed the file as it is now (2026-12-18).
  IMAGE=$REPO:$1 docker compose -f compose.yml exec -T caddy caddy reload --adapter caddyfile --config /dev/stdin < Caddyfile >/dev/null 2>&1 || true
  for _ in $(seq 60); do health >/dev/null && return 0; sleep 5; done
  return 1
}

echo "get $tag"
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}" >/dev/null 2>&1
docker pull -q "$REPO:$tag" >/dev/null

# in memory, gone with a restart of the machine. A quoted value is taken as it is.
install -d -m 700 /run/aidj
(umask 077; aws secretsmanager get-secret-value --secret-id "$SECRET" --query SecretString --output text |
  jq -r "to_entries[] | \"\(.key)='\(.value)'\"" > /run/aidj/app.env)

if [ -z "${NOW:-}" ]; then
  for _ in $(seq 60); do
    n=$(health | jq -r .listening || true)
    [ "${n:-0}" = 0 ] && break
    echo "$n listening, waiting"; sleep 30
  done
fi

if start "$tag"; then
  echo "$tag" > $good
  docker image prune -af >/dev/null
  echo "running $tag"
else
  echo "$tag is not well. Its log: docker logs aidj-app-1" >&2
  docker logs --tail 200 aidj-app-1 > "/srv/aidj/logs/failed_$tag.log" 2>&1 || true
  [ -s $good ] && start "$(cat $good)" && echo "back on $(cat $good)" >&2
  exit 1
fi
