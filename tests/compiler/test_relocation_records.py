import re
import subprocess
from pathlib import Path

import pytest

# IR checks for the relocation bookkeeping. The compiler records every address
# word in the NSS CFG blobs as a #torq_hl.addr_word entry (blob offset, tag,
# baked value) in the descriptor's torq_addr_words attribute; the serializer
# later poisons those words and turns the entries into the vmfb relocation
# table (with --torq-emit-relocations). The serializer requires each recorded
# value to equal the blob word at its offset, which this test verifies
# directly against the printed IR.

TESTDATA = Path(__file__).parent.parent / "testdata"

MODEL = TESTDATA / "tosa_ops" / "dw_4x4_stride2_pad21_11x11x8.mlir"

DESCRIPTOR_RE = re.compile(r"torq_hl\.descriptor .*code \[([^\]]*)\].*torq_addr_words = \[")
ADDR_WORD_RE = re.compile(r"#torq_hl\.addr_word<(\d+), (\d+), (\d+)>")


@pytest.mark.ci
def test_addr_words_match_blob(torq_compiler, runtime_hw_type, chip_config, tmp_path):
    # runtime_hw_type is unused, but requesting it makes the plugin run the test for each chip.
    """Every recorded address word carries the exact baked value of the blob
    word at its offset — the invariant the serializer relies on when it
    poisons the word and emits a relocation record for it."""
    cmd = [
        str(torq_compiler.file_path),
        str(MODEL),
        "-o",
        str(tmp_path / "model.vmfb"),
        f"--torq-hw={chip_config.data['target']}",
        "--torq-target-host-triple=native",
        "--torq-emit-relocations",
        "--mlir-disable-threading",
        "--mlir-print-ir-after=torq-compile-nss-invocations",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr[-4000:]}"

    checked = 0
    for line in proc.stderr.splitlines():
        match = DESCRIPTOR_RE.search(line)
        if not match:
            continue
        code = [int(b) & 0xFF for b in match.group(1).split(",")]
        for offset, _tag, value in ADDR_WORD_RE.findall(line):
            offset, value = int(offset), int(value)
            word = int.from_bytes(code[offset : offset + 4], "little")
            assert word == value, (
                f"addr_word at blob offset {offset} records value {value:#x} "
                f"but the blob word there is {word:#x}"
            )
            checked += 1

    assert checked > 0, "no torq_addr_words found on any descriptor op"
