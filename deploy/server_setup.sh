#!/usr/bin/env bash
# Once, on a new Ubuntu server:  sudo deploy/server_setup.sh <ECR repository uri> <address>
# Run again after new music or a new dataset is on S3: it only fetches what is missing.
set -euo pipefail
repo=${1:?the ECR repository uri}; site=${2:?the address, such as dj.example.com}
bucket=s3://aidj-telfy; root=/srv/aidj; data=$root/data

apt-get update -q
apt-get install -yq docker.io docker-compose-v2 jq curl git
command -v aws >/dev/null || snap install aws-cli --classic
if ! swapon --show | grep -q .; then
  fallocate -l 4G /swapfile; chmod 600 /swapfile; mkswap /swapfile; swapon /swapfile
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

mkdir -p $root/{models,logs,cache,caddy} $data/interim
cat > $root/server.env <<EOF
REPO=$repo
SITE=$site
SECRET=AIDJ/app
AWS_DEFAULT_REGION=us-east-1
EOF
export AWS_DEFAULT_REGION=us-east-1

get() { aws s3 sync --only-show-errors "$bucket/$1" "$2"; }
date=$(aws s3 ls $bucket/dataset/ | awk '/PRE/ {print $2}' | sort | tail -1)
get "dataset/$date" "$data/dataset/${date%/}"
aws s3 cp --only-show-errors $bucket/models/pair_model.pt $root/models/pair_model.pt
get models/cache $root/cache
for pair in djdata:raveform djdata_djs:djs; do
  # curves: the waveform on the decks
  for kind in tracks segments voice curves; do get "${pair%:*}/$kind" "$data/djdata/${pair#*:}/$kind"; done
done
echo "tracks: $(find $data/djdata/*/tracks -type f | wc -l)"; df -h / | tail -1
