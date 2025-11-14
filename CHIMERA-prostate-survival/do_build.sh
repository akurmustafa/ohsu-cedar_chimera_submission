#!/usr/bin/env bash

# Stop at first error
set -e

# Ensure storage tmp exists on host
mkdir -p /tmp/akur/docker_storage/tmp
chmod 700 /tmp/akur/docker_storage/tmp

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
DOCKER_IMAGE_TAG="example-algorithm-prostate-cancer-biochemical-recurrence-prediction"

echo "Starting to build image with tag: $DOCKER_IMAGE_TAG"

docker build \
  --platform=linux/amd64 \
  --tag "$DOCKER_IMAGE_TAG"  \
  "$SCRIPT_DIR" 2>&1

echo "Returned from do_build.sh"