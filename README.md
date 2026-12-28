# AmpWeave

**A general-purpose inference engine built in Rust and CUDA.**

Serve text, vision, image, and video models on NVIDIA GPUs through
OpenAI-compatible APIs. AmpWeave runs local checkpoints without a Python
or PyTorch runtime.

[Quick start](#quick-start) | [Model commands](docs/serving.md#model-commands) | [Serving guide](docs/serving.md)

| Workload | Example model families | API |
| --- | --- | --- |
| Text generation and tools | Qwen, Inkling, GLM5, DeepSeek V4.1, MiMo, HY4 | Chat Completions and Responses |
| Image input for chat | Supported Qwen and Inkling vision models | Chat Completions and Responses |
| Image generation and editing | Qwen Image, MiniMax H3 | Images |
| Video generation | Wan | Videos |

Load supported AWQ, EXL3, GGUF, and AmpWeave checkpoints. Run on one GPU
or split supported models across several. Text serving supports streaming,
shared paged KV with prefix reuse, and speculative decoding with compatible
draft heads. Readiness and Prometheus metrics are built in.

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

Choose the [model command](docs/serving.md#model-commands) for your local
checkpoint. This example serves a Qwen4 MoE EXL3 checkpoint on one GPU.

```sh
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
```

Set `MODEL_DIR` to the checkpoint directory and `GPU_UUID` to the GPU that
will serve it. The example binds to localhost.

```sh
MODEL_DIR="/path/to/checkpoint"
GPU_UUID="GPU-your-device-uuid"

target/release/ampweave serve-qwen4 \
  --device "$GPU_UUID" \
  --model-dir "$MODEL_DIR" \
  --served-model-name local-model \
  --max-context 32768 --kv-tokens 32768 --max-running 1 \
  --host 127.0.0.1 --port 8000
```

### 3. Send a request

In a second terminal, check readiness and send a Responses API request:

```sh
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "input": "Explain prompt caching in one sentence.",
    "reasoning": {"effort": "none"},
    "store": false,
    "max_output_tokens": 128
  }'
```

Both Responses and Chat Completions support JSON and streaming. The
[serving guide](docs/serving.md#api) covers tools, authentication, and metrics.

## Documentation

- [Serving guide](docs/serving.md): model commands, API behavior, memory settings, and containers.
- [Model support matrix](docs/model-support-matrix.md): Qwen and Cyber-Frost variants, serving paths, and promotion gates.
- [DeepSeek V4.1 performance recipe](docs/deepseek-v41-performance.md): the three-slot FP8 KV and peer-prefill configuration.
- [Open-source release plan](docs/open-source-release-plan.md): support matrix, release gates, and the held publication step.
- [Benchmark example](docs/inkling-measurements.md): matched prefill and decode on NVIDIA CMP 170HX.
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
