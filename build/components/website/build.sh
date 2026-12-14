#!/bin/bash

set -euo pipefail

sphinx-build doc .component-build/website/html
tar -czf .component-build/website/website.tgz -C .component-build/website/html .
