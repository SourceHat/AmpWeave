# AmpWeave

**A Rust and CUDA model serving engine tuned for NVIDIA Ampere GPUs.**

Serve local checkpoints through an OpenAI-compatible API. AmpWeave uses a
shared paged Q8 KV cache, reuses prompt prefixes, and supports speculative
decoding on models with a draft head. The native server runs without Python
or PyTorch.

[Quick start](#quick-start) | [Serving guide](docs/serving.md) | [Measurements](#measured-on-ampere)

## Quick start

### 1. Build from source

Use Linux x86-64 with an NVIDIA driver compatible with CUDA 13.1, the CUDA
13.1 toolkit, a C++ compiler, CMake 3.24 or newer, and Rust installed through
[rustup](https://rustup.rs/). The repository pins the Rust toolchain.

```sh
git clone https://github.com/SourceHat/AmpWeave.git
cd AmpWeave

cargo run --release --locked -p ampweave-tools -- prepare-native
cargo build --release --locked -p ampweave --features native

export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target/release/ampweave --version
```

For a toolkit installed elsewhere, see the [build settings](docs/serving.md#build-settings).

### 2. Serve a checkpoint

This example uses [Cyber-Frost-35B EXL3 at 6.84 bpw](https://huggingface.co/SourceHat-Labs/Cyber-Frost-35B-EXL3-6.84bpw)
on one GPU with at least 48 GiB. Download it with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), or
use a compatible local checkpoint.

```sh
hf download SourceHat-Labs/Cyber-Frost-35B-EXL3-6.84bpw \
  --revision 16f1e59d0666b48bb35e1fdb2c305bc40c4ed2e8 \
  --local-dir models/cyber-frost

nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
```

Set `GPU_UUID` to the UUID of the GPU you want to use. The server listens
on localhost.

```sh
GPU_UUID="GPU-your-device-uuid"

target/release/ampweave serve-qwen4 \
  --device "$GPU_UUID" \
  --model-dir models/cyber-frost \
  --served-model-name cyber-frost \
  --max-context 32768 --kv-tokens 32768 --max-running 1 \
  --host 127.0.0.1 --port 8000
```

### 3. Send a request

In a second terminal, check readiness and send a Responses API request:

```sh
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"cyber-frost","input":"What is a KV cache? Answer in one sentence.","max_output_tokens":128,"store":false}'
```

Both Responses and Chat Completions support JSON and streaming. The
[serving guide](docs/serving.md#api) covers tools, authentication, and metrics.

## Measured on Ampere

These are per-GPU results for Cyber-Frost-35B EXL3 K8 on NVIDIA CMP 170HX.
The Q8 KV pool is shared across requests.

| GPU memory | Shared Q8 KV tokens | Concurrent slots |
| --- | ---: | ---: |
| 48 GiB | 631,808 | 2 |
| 64 GiB | 1,924,096 | 4 |

See the [Cyber-Frost test settings](docs/serving.md#cyber-frost-measurements).
In a separate [Inkling benchmark](docs/inkling-measurements.md) on a 64 GiB
CMP 170HX, single-request decode at 2K reached 38.66 tokens/s, versus
21.48 tokens/s for the matched EXL3 control, with identical output.

## Documentation

- [Serving guide](docs/serving.md): model commands, API behavior, memory settings, and containers.
- [AmpWeave v1](docs/ampweave-v1.md): checkpoint format, converter, and verification tools.
- [Text sampling](docs/text-sampling.md): reproducibility, kernel selection, and measurements.
- [Third-party notices](THIRD_PARTY.md).

## License

AmpWeave's source and binaries are available under the
[AmpWeave Community License](LICENSE). Personal use is free. Organizations
can use AmpWeave commercially for free up to US$10 million in consolidated
gross revenue in their most recently completed fiscal year. Above that
limit, contact the maintainers for a commercial license.

You can fork, modify, and redistribute AmpWeave under the same terms. You
can keep private changes private. Dependencies and model weights keep
their own licenses.
