"""Lit config for Torq compiler pass tests. Run through tests/compiler/test_lit.py."""

import lit.formats

config.name = "Torq"
config.suffixes = [".mlir"]
config.test_format = lit.formats.ShTest()
