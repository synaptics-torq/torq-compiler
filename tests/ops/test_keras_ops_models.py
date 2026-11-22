"""Regressions of the keras_ops models that do not require the compiler."""

from pathlib import Path

import pytest

from . import keras_ops_models as models
from torq.testing import keras_builder
from torq.testing.keras_builder import functional, layers, sequential


@pytest.mark.ci
def test_names_independent_of_models_built_before():
    # the names end up in the TFLite and MLIR files, whose contents give the keys of the compile
    # and run results: they must not depend on the tests run before in the pytest worker
    import tensorflow as tf

    builds = [
        sequential((8, 8, 4), layers.Conv2D(4, 3)),
        functional((4, 16), lambda x: tf.keras.layers.Lambda(lambda t: t * 2)(x)),
    ]
    first = [build() for build in builds]
    again = [build() for build in reversed(builds)][::-1]
    for a, b in zip(first, again):
        assert [t.name for t in a.inputs] == [t.name for t in b.inputs]
        assert [layer.name for layer in a.layers] == [layer.name for layer in b.layers]


@pytest.mark.ci
def test_src_hash_covers_keras_builder(tmp_path, monkeypatch):
    (tmp_path / "example.py").write_text("CASES = {}\n")
    monkeypatch.setattr(models, "KERAS_OPS_DIR", tmp_path)
    builder = tmp_path / "keras_builder.py"
    builder.write_bytes(Path(keras_builder.__file__).read_bytes())
    monkeypatch.setattr(keras_builder, "__file__", str(builder))
    models._family_modules.cache_clear()
    try:
        before = models._family_modules()["example"].src_hash
        builder.write_text(builder.read_text() + "\n# changed\n")
        models._family_modules.cache_clear()
        assert models._family_modules()["example"].src_hash != before
    finally:
        models._family_modules.cache_clear()
