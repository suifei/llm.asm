# Qwen3 token inference on ARMv8-A Linux

This single-threaded baseline runs greedy decoding on Q8_0 Qwen3
`.asmbin` v1 and v2 models with tied or separate output weights.
It takes pre-tokenized input and writes a single `GEN_TOKENS:` line to
stderr. It stops before either model EOS token. Text tokenization,
sampling, v3/v4 formats and optional ISA extensions are outside this target.

## Run on 64-bit Raspberry Pi OS

Use GNU make and binutils. For a self-contained check, install Python 3
and NumPy, then run these commands from the repository root.

```sh
make -C shared/arm64 test
make -C 01-qwen3-inference/arm64 smoke
```

The smoke test builds a tiny synthetic model in a temporary directory.
It checks 32 generated token IDs against recorded x86-64 results,
including a 40-token prompt that exercises RMSNorm reduction order.
The x86-64 CI test below also verifies those reference IDs.

To run your own model, use

```sh
make -C 01-qwen3-inference/arm64
01-qwen3-inference/arm64/build/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

Supply a comma-separated list of 1–8192 unsigned decimal IDs and a
generation limit of 1–8192. The prompt length plus the limit minus one
must fit the model context. Invalid input or a load failure exits with
status 2. The loader maps the model read-only and sizes the KV cache
for the requested context. Keep the model file unchanged while in use.

## Compare with x86-64 on Linux

Use an x86-64 host with NASM, GNU make, AArch64 binutils, qemu-user,
Python 3 and NumPy. Run these commands from the repository root.

```sh
make inference
python3 scripts/test_export.py --work build/export-test --engine build/asm-llm
make -C 01-qwen3-inference/arm64 test
readelf -d 01-qwen3-inference/arm64/build/asm-llm
```

The default cross runner is `qemu-aarch64 -cpu cortex-a72`. The test
compares each generated token ID with the local x86-64 build using
synthetic models. It also checks early EOS, malformed headers, tensor
and tokenizer bounds, and invalid command-line inputs. These fixtures
require no model downloads.
