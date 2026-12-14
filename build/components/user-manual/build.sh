#!/bin/bash

set -euo pipefail

sphinx-build doc/user-manual .component-build/user-manual/html
tar -czf .component-build/user-manual/user-manual.tgz -C .component-build/user-manual/html .
