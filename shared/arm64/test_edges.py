"""Additional ARMv8-A cases using the same test_math binary protocol."""

import math
import struct
import subprocess
import sys


def main():
    command = sys.argv[1:]
    data = bytearray(5488)
    short = subprocess.run(command, input=data[:-1], capture_output=True, timeout=10)
    assert short.returncode == 1 and not short.stdout, "accepted truncated input"

    # Large RoPE positions expose a sign error in split pi/2 reduction.
    angles = [float(i * 100000) for i in range(-32, 32)]
    struct.pack_into("<64f", data, 256, *angles)

    # Four empty blocks, then a dot of 127*(-128) + 2*3 - 2*5.
    # With amax=127, ties 1.5 and -2.5 must round to even.
    struct.pack_into("<3f", data, 2048 + 128 * 4, 127, 1.5, -2.5)
    scales = [0.0, 2**-24, -2**-14, 1.0, 65504.0, math.inf, -math.inf, math.nan]
    for base, stride, fmt in [(2688, 180, "f"), (4128, 170, "e")]:
        for i, scale in enumerate(scales):
            row = base + i * stride
            struct.pack_into("<3b", data, row + 128, -128, 3, 5)
            struct.pack_into("<5" + fmt, data, row + 160, 1, 1, 1, 1, scale)

    raw = subprocess.check_output(command, input=data, timeout=10)
    assert len(raw) == 2112
    for offset, fn in [(256, math.sin), (512, math.cos)]:
        actual = struct.unpack_from("<64f", raw, offset)
        assert all(abs(y - fn(x)) < 1e-6 for x, y in zip(angles, actual)), fn
    for offset in (2048, 2080):
        for scale, y in zip(scales, struct.unpack_from("<8f", raw, offset)):
            expected = struct.unpack("<f", struct.pack("<f", -16260 * scale))[0]
            assert math.isnan(y) if math.isnan(expected) else y == expected, (scale, y)
    # 127 / 2^-123 overflows FP32, but the second quantized byte is 64.
    data = bytearray(5488)
    struct.pack_into("<2f", data, 2048, 2**-123, 2**-124)
    data[2689] = 1
    struct.pack_into("<f", data, 2688 + 160, 2**123)
    raw = subprocess.check_output(command, input=data, timeout=10)
    assert abs(struct.unpack_from("<f", raw, 2048)[0] - 64 / 127) < 1e-6
    print("PASS: short input, large angles, Q8 rounding and FP32/FP16 scale edges")


if __name__ == "__main__":
    main()
