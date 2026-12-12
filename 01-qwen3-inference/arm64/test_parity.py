"""Compare greedy token IDs to the native x86-64 build after make export-check."""
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

FIXTURES = Path("build/export-test")
X86 = ["build/asm-llm", "-t", "1"]


def run(command, model, prompt, count):
    return subprocess.run(
        [*command, "-m", model, "--tokens", prompt, "-n", str(count), "--print-tokens"],
        capture_output=True, timeout=60,
    )


def tokens(command, model, prompt, count, expected_length=None):
    result = run(command, model, prompt, count)
    lines = re.findall(rb"^GEN_TOKENS:(.*)$", result.stderr, re.M)
    length = count if expected_length is None else expected_length
    if result.returncode or len(lines) != 1 or not re.fullmatch(rb"(?:\d+(?:,\d+)*)?", lines[0]):
        raise AssertionError((command, model, result.returncode, result.stderr[-500:]))
    ids = list(map(int, lines[0].split(b","))) if lines[0] else []
    if len(ids) != length:
        raise AssertionError((command, model, prompt, ids, length))
    return ids


def compare(arm, model, prompt="1,2", count=8, expected_length=None):
    ref = tokens(X86, model, prompt, count, expected_length)
    got = tokens(arm, model, prompt, count, expected_length)
    if got != ref:
        raise AssertionError((model, prompt, ref, got))
    print("PASS", model.name, prompt, got)
    return ref


def reject(arm, model, prompt="1,2", count=1):
    result = run(arm, model, prompt, count)
    if (result.returncode != 2 or b"GEN_TOKENS:" in result.stderr
            or not result.stderr.startswith((b"error:", b"usage:"))):
        raise AssertionError((model, prompt[:32], count, result.returncode, result.stderr[-500:]))


def edit(path, offset, value, fmt="I"):
    with path.open("r+b") as output:
        output.seek(offset)
        output.write(struct.pack("<" + fmt, value))


def check(arm, tmp):
    for name in ("new-fp16", "new-fp32", "s4a", "untied"):
        model = FIXTURES / (name + ".asmbin")
        for prompt in ("1,2", "0", "23,42,151935,7,9"):
            compare(arm, model, prompt)

    base = FIXTURES / "new-fp16.asmbin"
    variant = tmp / "v2-no-flag.asmbin"
    shutil.copyfile(base, variant)
    edit(variant, 60, 3)  # v2 still implies FP16
    compare(arm, variant)
    variant = tmp / "v1-with-fp16.asmbin"
    shutil.copyfile(base, variant)
    edit(variant, 4, 1)
    compare(arm, variant)

    # Force EOS at the first prediction. Only this case permits zero tokens.
    variant = tmp / "eos.asmbin"
    shutil.copyfile(base, variant)
    first = tokens(X86, base, "1,2", 1)[0]
    edit(variant, 48, first)
    compare(arm, variant, expected_length=0)

    for bad in ("", "1,", ",1", "1,,2", "-1", "3x", "151936", "4294967296",
                "18446744073709551616", "1," * 8192 + "1"):
        reject(arm, base, bad)
    for bad in (0, -1, 8193, 4294967297, "1x"):
        reject(arm, base, count=bad)
    print("PASS prompt and generation bounds")

    model = tmp / "edited.asmbin"
    shutil.copyfile(base, model)
    with model.open("rb") as source:
        header = source.read(128)
    layers = struct.unpack_from("<Q", header, 80)[0]
    for offset, fmt, value in (
        (0, "I", 0), (4, "I", 4), (60, "I", 15), (60, "I", 6), (60, "I", 5),
        (8, "I", 0), (12, "I", 33), (16, "I", 256), (20, "I", 3), (24, "I", 0),
        (28, "I", 17), (32, "I", 32), (36, "I", 1), (64, "Q", 2**64 - 1),
        (40, "I", 0), (44, "I", 0x7fc00000), (44, "I", 0xbf800000),
        (72, "Q", 2**64 - 1), (80, "Q", layers + 1), (88, "Q", 64),
        (96, "Q", 2**64 - 1), (112, "Q", 128),
    ):
        edit(model, offset, value, fmt)
        reject(arm, model)
        with model.open("r+b") as output:
            output.write(header)
    shutil.copyfile(FIXTURES / "untied.asmbin", model)
    for offset in (1, 129, 2**64 - 64):
        edit(model, 112, offset, "Q")
        reject(arm, model)
    shutil.copyfile(base, model)
    tok = struct.unpack_from("<Q", header, 64)[0]
    with model.open("rb") as source:
        source.seek(tok + 8)
        offsets = struct.unpack("<Q", source.read(8))[0]
    edit(model, tok + offsets, 0xffffffff)
    reject(arm, model)
    edit(model, tok + offsets, 0)
    edit(model, tok + offsets + 4 * struct.unpack_from("<I", header, 32)[0], 0xffffffff)
    reject(arm, model)
    edit(model, tok + 8, 2**64 - 8, "Q")
    reject(arm, model)
    for length in (127, 1, 0):
        model.write_bytes(header[:length])
        reject(arm, model)
    print("PASS malformed headers, tensor ranges, context and truncated files")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: test_parity.py [runner ...] arm64-binary")
    with tempfile.TemporaryDirectory() as directory:
        check(sys.argv[1:], Path(directory))
