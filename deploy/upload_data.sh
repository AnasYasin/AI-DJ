#!/usr/bin/env bash
# From the laptop: what the server needs and S3 does not have. Only what changed is sent.
#   AWS_PROFILE=telfy deploy/upload_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
bucket=s3://aidj-telfy
date=$(ls -d data/dataset/20* | tail -1 | xargs basename)
aws s3 sync "data/dataset/$date" "$bucket/dataset/$date" --exclude "*.bak*"
aws s3 cp models/pair_model.pt $bucket/models/pair_model.pt
aws s3 sync data/djdata/raveform/voice $bucket/djdata/voice
aws s3 sync data/djdata/djs/voice $bucket/djdata_djs/voice
# the beat and tempo models, so the server does not wait on a slow university server
aws s3 cp ~/.cache/torch/hub/checkpoints/beat_this-final0.ckpt $bucket/models/cache/.cache/torch/hub/checkpoints/beat_this-final0.ckpt
rhythm=$(find ~/.cache ~/.local/share -name "deeprhythm-0.7.pth" | head -1)
aws s3 cp "$rhythm" "$bucket/models/cache/${rhythm#"$HOME"/}"
