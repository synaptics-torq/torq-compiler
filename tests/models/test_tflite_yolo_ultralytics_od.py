"""Compare full-model YOLO detections on bus.jpg against a TFLite CPU reference.

Ultralytics LiteRT exports INT8 TFLite with FP32 I/O. The export uses COCO8 for
smoke-test calibration, not deployment. Torq takes NCHW signed pixel bytes,
while the LiteRT reference keeps normalized FP32 input.

LiteRT INT8 export disables YOLO26's end-to-end head; these tests exercise its
standard detection head with external NMS, not NMS-free inference.

The selected .pt weights, bus.jpg, and coco8.zip are cached locally and in the
shared pytest cache when configured. On a cache miss, TORQ_YOLO_ULTRA_ASSETS
can supply local copies of the pinned downloads instead of fetching them.
"""

import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from ultralytics.utils import ROOT, YAML
from ultralytics.utils.downloads import safe_download

from torq.testing.sim_compile_only import compile_only_on_sim
from torq.testing.yolo import bbox_iou, fixture_data, letterbox
from torq.testing.yolo_litert_export import export_int8_litert
from torq.testing.versioned_fixtures import (
    content_hash,
    versioned_cached_data_fixture,
    versioned_generated_file_fixture,
    versioned_hashable_object_fixture,
    versioned_unhashable_object_fixture,
)

_WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
_WEIGHTS_SHA256 = {
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolov8s.pt": "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
}
MODELS = tuple(_WEIGHTS_SHA256)
_COCO8_ASSET = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip",
    "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9",
)
_BUS_ASSET = (
    "https://ultralytics.com/assets/bus.jpg",
    "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63",
)
CONF_THRESH = 0.25
IOU_THRESH = 0.7
MAX_DET = 300


@versioned_hashable_object_fixture
def pt_filename(case_config):
    return case_config["pt_filename"]


@versioned_hashable_object_fixture
def input_size(request):
    return request.param


def _preprocess_image(img_path, new_shape):
    """Letterbox-resize an image file to new_shape.

    Returns (NCHW float32 [0,1], NCHW int8 pixels minus 128, pad, orig_shape).
    """
    img = cv2.imread(str(img_path))
    assert img is not None, f"Could not read {img_path}"
    nhwc, pad = letterbox(img, new_shape, normalize=False)
    nchw = np.ascontiguousarray(np.transpose(nhwc, (0, 3, 1, 2)))
    fp32 = nchw.astype(np.float32) / 255.0
    # Flipping the high bit represents UINT8 values minus 128 as signed bytes.
    int8 = np.bitwise_xor(nchw, 0x80).view(np.int8)
    return fp32, int8, pad, img.shape[:2]


def _decode_boxes(raw, orig_shape, pad):
    """raw: [1, 84, N] -> [N, 6] rows (x, y, w, h, score, cls) in original-image pixels."""
    out = raw[0].T
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    s = float(max(orig_shape))  # input size in original-image pixels
    x = (cx - w / 2) * s - pad[1] * s
    y = (cy - h / 2) * s - pad[0] * s
    w, h = w * s, h * s
    scores = out[:, 4:].max(axis=1)
    cls = out[:, 4:].argmax(axis=1).astype(np.int64)
    return np.stack([x, y, w, h, scores, cls], axis=1)


def _od_postprocess(dets, conf_thresh, iou_thresh, max_det, img_w, img_h):
    """dets: [N, 6] (x, y, w, h, score, cls) in original-image pixels.

    Returns [(cls, score, [x, y, w, h]), ...], clipped, NMS-suppressed, score-descending.
    """
    keep = dets[dets[:, 4] > conf_thresh]
    if len(keep) == 0:
        return []
    boxes = np.ascontiguousarray(keep[:, :4], dtype=np.float32)
    scores = keep[:, 4].astype(np.float32)
    # NMSBoxes is class-agnostic, so run it separately for each class.
    idx = []
    for cls in np.unique(keep[:, 5]):
        sel = np.nonzero(keep[:, 5] == cls)[0]
        kept = cv2.dnn.NMSBoxes(boxes[sel], scores[sel], conf_thresh, iou_thresh)
        kept = kept.flatten() if kept.size else np.array([], dtype=int)
        idx.extend(sel[kept])
    idx = sorted(idx, key=lambda i: -scores[i])[:max_det]
    out = []
    for i in idx:
        x1, y1, w, h = boxes[i]
        x2, y2 = min(float(img_w), x1 + w), min(float(img_h), y1 + h)
        x1, y1 = max(0.0, x1), max(0.0, y1)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        out.append((int(keep[i, 5]), float(keep[i, 4]), [x1, y1, x2 - x1, y2 - y1]))
    out.sort(key=lambda d: d[1], reverse=True)
    return out


def _compare_detections(ref_dets, tst_dets, iou_threshold=0.5):
    """Match same-class detections first, then count wrong-class matches by IoU."""
    class_mismatch = 0
    shifts, score_diffs = [], []
    used, matched_ref = set(), set()
    for same_class in (True, False):
        for ref_idx, (ref_cls, ref_score, ref_box) in enumerate(ref_dets):
            if ref_idx in matched_ref:
                continue
            best_idx, best_iou = None, 0.0
            for j, (tst_cls, _, tst_box) in enumerate(tst_dets):
                if j in used or (tst_cls == ref_cls) != same_class:
                    continue
                iou = bbox_iou(ref_box, tst_box)
                if iou > best_iou:
                    best_idx, best_iou = j, iou
            if best_idx is None or best_iou < iou_threshold:
                continue
            used.add(best_idx)
            matched_ref.add(ref_idx)
            if not same_class:
                class_mismatch += 1
            tst_box = tst_dets[best_idx][2]
            shifts.append(max(abs(ref_box[0] - tst_box[0]), abs(ref_box[1] - tst_box[1]),
                              abs(ref_box[2] - tst_box[2]) / 2, abs(ref_box[3] - tst_box[3]) / 2))
            score_diffs.append(abs(ref_score - tst_dets[best_idx][1]))

    return {
        "matched": len(matched_ref),
        "class_mismatch": class_mismatch,
        "missing_in_torq": len(ref_dets) - len(matched_ref),
        "extra_in_torq": len(tst_dets) - len(used),
        "mean_box_shift": float(np.mean(shifts)) if shifts else 0.0,
        "max_box_shift": float(np.max(shifts)) if shifts else 0.0,
        "mean_score_diff": float(np.mean(score_diffs)) if score_diffs else 0.0,
        "max_score_diff": float(np.max(score_diffs)) if score_diffs else 0.0,
    }


@versioned_hashable_object_fixture
def yolo_ultra_weights_asset(pt_filename):
    name = fixture_data(pt_filename)
    return f"{_WEIGHTS_URL}/{name}", _WEIGHTS_SHA256[name]


@versioned_hashable_object_fixture
def yolo_ultra_coco8_asset():
    return _COCO8_ASSET


@versioned_hashable_object_fixture
def yolo_ultra_bus_asset():
    return _BUS_ASSET


def _fetch_pinned_asset(asset, destination):
    url, expected_sha256 = asset
    seeds = os.environ.get("TORQ_YOLO_ULTRA_ASSETS")
    name = url.rsplit("/", 1)[-1]
    seed = Path(seeds).expanduser() / name if seeds else None
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        downloaded = Path(tmp) / name
        if seed is not None and seed.is_file():
            shutil.copyfile(seed, downloaded)
        else:
            safe_download(url, file=downloaded, unzip=False)
        actual_sha256 = content_hash(downloaded)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"SHA256 mismatch for {url}: expected {expected_sha256}, got {actual_sha256}"
            )
        downloaded.replace(destination)


@versioned_generated_file_fixture("pt")
def yolo_ultra_pt_file(request, versioned_file, yolo_ultra_weights_asset):
    _fetch_pinned_asset(yolo_ultra_weights_asset, versioned_file)


@versioned_generated_file_fixture("zip")
def yolo_ultra_coco8_zip(request, versioned_file, yolo_ultra_coco8_asset):
    _fetch_pinned_asset(yolo_ultra_coco8_asset, versioned_file)


@versioned_generated_file_fixture("jpg")
def yolo_ultra_bus_file(request, versioned_file, yolo_ultra_bus_asset):
    _fetch_pinned_asset(yolo_ultra_bus_asset, versioned_file)


@versioned_hashable_object_fixture
def yolo_ultra_calib_data():
    data = YAML.load(ROOT / "cfg" / "datasets" / "coco8.yaml")
    del data["path"], data["download"]
    return data


@versioned_generated_file_fixture("tflite")
def yolo_ultra_int8_tflite(request, versioned_file, pt_filename, yolo_ultra_pt_file,
                          yolo_ultra_coco8_zip, input_size, yolo_ultra_calib_data):
    """Export INT8 TFLite with FP32 I/O using the cached COCO8 archive."""
    with tempfile.TemporaryDirectory(prefix="yolo_ultra_") as tmp:
        export_dir = Path(tmp)
        pt = export_dir / pt_filename
        shutil.copyfile(yolo_ultra_pt_file, pt)
        with ZipFile(yolo_ultra_coco8_zip) as archive:
            archive.extractall(export_dir)
        calib_yaml = export_dir / "coco8.yaml"
        YAML.save(calib_yaml, dict(yolo_ultra_calib_data, path=str(export_dir / "coco8")))
        # in a child process on macOS (see yolo_litert_export)
        export_int8_litert(pt, calib_yaml, input_size, versioned_file)


def _rewrite_stablehlo_constants(mlir_text):
    from iree.compiler import ir

    # The LiteRT export carries keep_stablehlo_constant metadata; converter
    # 2026.02.0 leaves these constants alongside TOSA.
    # Remove this normalization when the converter or Torq input path handles the mix.
    # Tracking: https://github.com/synaptics-torq/torq-compiler-dev/issues/3395
    with ir.Context():
        module = ir.Module.parse(mlir_text)
        constants = []
        unsupported = set()

        def collect(op):
            if op.name == "stablehlo.constant":
                constants.append(op)
            elif op.name.startswith("stablehlo."):
                unsupported.add(op.name)
            return ir.WalkResult.ADVANCE

        module.operation.walk(collect)
        if unsupported:
            raise RuntimeError(f"Unexpected StableHLO ops in TOSA input: {', '.join(sorted(unsupported))}")

        for op in constants:
            with ir.InsertionPoint(op):
                replacement = ir.Operation.create(
                    "tosa.const", results=[op.result.type],
                    attributes={"values": op.attributes["value"]}, loc=op.location,
                )
            op.result.replace_all_uses_with(replacement.result)
            op.erase()
        module.operation.verify()
        return str(module), len(constants)


@versioned_generated_file_fixture("mlir")
def yolo_ultra_mlir_model_file(request, versioned_file, tflite_mlir_model_file):
    text, count = _rewrite_stablehlo_constants(tflite_mlir_model_file.read_text())
    versioned_file.write_text(text)
    print(f"Rewrote {count} stablehlo.constant ops to tosa.const in {tflite_mlir_model_file}")

@versioned_unhashable_object_fixture
def yolo_ultra_bus_image(input_size, yolo_ultra_bus_file):
    """bus.jpg letterboxed to the input size: NCHW f32, NCHW i8, pad, orig_shape.

    Both input formats and the postprocessing metadata come from one letterbox operation.
    """
    return _preprocess_image(yolo_ultra_bus_file, (input_size, input_size))


@versioned_cached_data_fixture
def yolo_ultra_input_data(request, mlir_io_spec, yolo_ultra_bus_image):
    return [yolo_ultra_bus_image[0]]


@versioned_unhashable_object_fixture
def torq_runtime_input_data(yolo_ultra_bus_image):
    return [yolo_ultra_bus_image[1]]


@pytest.fixture(params=MODELS, ids=lambda name: name.removesuffix(".pt"))
def case_config(request, input_size, runtime_hw_type):
    return {
        "pt_filename": request.param,
        "input_size": input_size.data,
        "tflite_model_file": "yolo_ultra_int8_tflite",
        "mlir_model_file": "yolo_ultra_mlir_model_file",
        "input_data": "yolo_ultra_input_data",
        # Convert the FP32 detection head to BF16; take signed pixels as input.
        "torq_compiler_options": ["--torq-convert-dtypes",
                                  "--torq-eliminate-input-quantize-prefix"],
        "torq_runtime_timeout": 500,
    }


@pytest.mark.ci
@pytest.mark.fpga_ci
@pytest.mark.astra_machina_sl_ci
@pytest.mark.parametrize("input_size", (640, 320, 224), indirect=True)
def test_yolo_ultra_detections(request, case_config, chip_config, yolo_ultra_bus_image, torq_compiled_model,
                               tflite_reference_results):
    # the results only when the case runs (see tests/sim-compile-only.txt); case_config and
    # chip_config parametrize the test
    if compile_only_on_sim(request):
        return
    torq_results = request.getfixturevalue("torq_results")

    tflite_raw = np.asarray(fixture_data(tflite_reference_results)[0], dtype=np.float32)
    torq_raw = np.asarray(fixture_data(torq_results)[0], dtype=np.float32)

    _, _, pad, orig_shape = fixture_data(yolo_ultra_bus_image)

    for raw in (tflite_raw, torq_raw):
        assert 0 <= np.median(raw[0, 0, :]) <= 1, "Expected normalized LiteRT boxes"
    print("\n[Detection Comparison] normalized boxes")

    tflite_dets = _od_postprocess(
        _decode_boxes(tflite_raw, orig_shape, pad),
        CONF_THRESH, IOU_THRESH, MAX_DET, orig_shape[1], orig_shape[0])
    torq_dets = _od_postprocess(
        _decode_boxes(torq_raw, orig_shape, pad),
        CONF_THRESH, IOU_THRESH, MAX_DET, orig_shape[1], orig_shape[0])

    match = _compare_detections(tflite_dets, torq_dets)

    for label, detections in (("TFLite", tflite_dets), ("Torq", torq_dets)):
        print(f"  {label} detections ({len(detections)}):")
        for i, (cls, score, box) in enumerate(detections[:5]):
            print(f"    [{i}] cls={cls:2d}  score={score:.4f}  box={box}")
    print(f"  Matched: {match['matched']}  missing: {match['missing_in_torq']}  "
          f"extra: {match['extra_in_torq']}  class_mismatch: {match['class_mismatch']}")
    print(f"  Box shift px: mean={match['mean_box_shift']:.2f}  max={match['max_box_shift']:.2f}")
    print(f"  Score diff:   mean={match['mean_score_diff']:.4f}  max={match['max_score_diff']:.4f}")

    assert tflite_dets, "TFLite reference found no detections on bus.jpg"
    assert match["class_mismatch"] == 0, \
        f"{match['class_mismatch']} matched detections have wrong classes"
    assert match["matched"] >= max(1, len(tflite_dets) // 2), \
        f"Only {match['matched']}/{len(tflite_dets)} reference detections matched " \
        f"(missing={match['missing_in_torq']}, extra={match['extra_in_torq']})"
    # IoU matching can miss systematic box shifts and extra detections.
    assert match["max_box_shift"] <= 0.10 * max(orig_shape), \
        f"max box shift {match['max_box_shift']:.1f} px exceeds " \
        f"{0.10 * max(orig_shape):.0f} px (10% of the image)"
    assert match["extra_in_torq"] <= max(2, len(tflite_dets) // 2), \
        f"{match['extra_in_torq']} extra detections in Torq " \
        f"(limit {max(2, len(tflite_dets) // 2)}): possible broken head or NMS"