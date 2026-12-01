#!/bin/bash
set -euo pipefail

dockerd --host=unix:///var/run/docker.sock &
dockerd_pid=$!

cleanup() {
    kill "$dockerd_pid" 2>/dev/null || true
    wait "$dockerd_pid" 2>/dev/null || true
}
trap cleanup EXIT

for _ in {1..120}; do
    if docker info >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$dockerd_pid" 2>/dev/null; then
        echo "dockerd exited before becoming ready" >&2
        exit 1
    fi
    sleep 1
done

if ! docker info >/dev/null 2>&1; then
    echo "Timed out waiting for dockerd to become ready" >&2
    exit 1
fi

aws ecr get-login-password --region "$AWS_REGION" | \
    docker login --username AWS --password-stdin "$ECR_REGISTRY"

/actions-runner/run.sh --jitconfig "$GH_JIT_CONFIG"