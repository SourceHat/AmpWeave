# Native chat deployment recipes

Pick a checkpoint **and** its matching loader. A source revision identifies
the base model; it cannot substitute for a converted pack. These examples
describe the loader inputs and settings. For results tied to a particular
binary, see the [support matrix](model-support-matrix.md) and
[qualification record](qualification.md).

| Family | Starting layout | Speculation | Image encoder |
| --- | --- | --- | --- |
| [Qwen4 and Cyber-Frost EXL3](#qwen4-and-cyber-frost-exl3) | 1 GPU | MTP plus lookup | In checkpoint |
| [GLM 5.3 Flash and Apex](glm5-next.md) | 3 GPUs | MTP | In checkpoint |
| [DeepSeek 1214 EXL3](#deepseek-v41-flash-1214) | 3 or 4 GPUs | DSpark5 | In checkpoint |
| [DeepSeek 1214 FITQ](fitq.md#serving) | 3 GPUs | DSpark5 from EXL3 | Dense BF16 EXL3 companion |
| [Mistral 5 Nano Balanced](mistral5-native.md) | 1 GPU | MTP | Appended Pixtral GGUF |
| [Inkling 2 Mini](#inkling-2-mini) | 1 GPU | Prompt lookup | In pack, or matching companion for GGUF |
| [HY4 Flash EXL3](#hy4-flash-exl3) | 2 or 3 GPUs | DFly2-B6 | Text only |

## Before starting

Use a [native build](serving.md#build-settings) on `PATH`. Set the variables
in your chosen recipe to absolute local paths. Use a complete immutable
snapshot unless the recipe specifies individual files. For example, with
the Hugging Face CLI, set `REPO`, `REVISION` and `MODEL_DIR`, then run:

```sh
hf download "$REPO" --revision "$REVISION" --local-dir "$MODEL_DIR"
```

The examples target dedicated 64 GiB SM80 devices unless specified. Select
the actual UUIDs from `nvidia-smi -L`, in pipeline order for multiple GPUs.
Run one example at a time. The commands bind to loopback; see
[API access](serving.md#api) before exposing a server.

```sh
export CUDA_VISIBLE_DEVICES="GPU-first"
export AMPWEAVE_KV_SLOT_THRESHOLDS=524288,1048576,1572864,2097153,2621441,3145729,3670017
```

For example, use `CUDA_VISIBLE_DEVICES="GPU-first,GPU-second,GPU-third"`
for three cards. Replace the placeholders, including the `GPU-` prefix,
with complete UUIDs. The optional [slot thresholds](serving.md#memory-and-concurrency)
reduce the `--max-running` ceiling to match the shared pool. Eight slots
do not reserve eight full contexts. Keep headroom for other GPU users or
reduce the memory fraction on a shared system.

## Qwen4 and Cyber-Frost EXL3

For Qwen4 use the complete
[8.68 bpw snapshot](https://huggingface.co/SourceHat-Labs/Qwen4-35B-A3B-EXL3-8.68bpw/tree/ca44807e9fedd6b958ef56049a2aaaf50dcd3312),
including its original MTP block, visual weights, processor and tokenizer.
Keep the indexed n-gram data on fast local storage. The
[quick start](../README.md#quick-start) uses the published draft and a
smaller fixed pool. To match the throughput measurements, first
[refresh the draft](#reproduce-the-qwen4-benchmarks). For automatic sizing
on one dedicated card:

```sh
ampweave serve-qwen4 --model-dir "$MODEL_DIR" --served-model-name local-model \
  --host 127.0.0.1 --port 8000 --max-context 1048576 --max-running 8 \
  --kv-tokens 262144 --gpu-memory-utilization 0.995 --reserve-mib 0 \
  --mtp-depth 2 --short-mtp-depth 3 --int8-draft-head --int8-draft-experts \
  --mixed-draft --prompt-lookup-depth 64 --generated-lookup \
  --default-thinking-temperature 1.0 --default-thinking-top-p 0.95 \
  --default-thinking-top-k 20 --vision --vision-device cpu
```

For Cyber-Frost K6 or K8, use its own routed EXL3 pack, tokenizer and
template and change the floor to `--kv-tokens 32768`. The
[upstream model](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B/tree/b29059d794f1d1f6f91ee501f881e16b54a4abd3)
identifies the source, not a drop-in K6 or K8 pack. NVFP4 weights use a
[different runtime](serving.md#cyber-frost-and-nvfp4).

### Reproduce the Qwen4 benchmarks

The 48 GiB and 64 GiB measurements used the same K8 target with 31 MTP
tensors from a later Qwen revision. This step is optional for serving.
Start with the unmodified quick-start pack in `MODEL_DIR`. Allow 30 GB
of extra space for two sets of upstream shards and the three rewritten
shards, plus any download cache. Use Python 3.11 or newer.

```sh
work="$PWD/qwen4-draft"
mkdir -p "$work"
hf download Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --include 'model.safetensors.index.json' --include 'model-0003[123]-of-00033.safetensors' \
  --local-dir "$work/original"
hf download Qwen/Qwen4-35B-A3B \
  --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d \
  --include 'model-0003[123]-of-00033.safetensors' --local-dir "$work/updated"
python3 -B tools/ampweave/refresh_qwen4_mtp.py \
  --base "$MODEL_DIR" --old "$work/original" --new "$work/updated" \
  --manifest tools/ampweave/qwen4-k8-mtp.json --output "$work/serving"
MODEL_DIR="$work/serving"
```

The output directory must be new. The helper compares the two upstream
revisions, replaces only the draft tensors, and verifies the resulting
shards against the [benchmark hashes](../tools/ampweave/qwen4-k8-mtp.json).
It links the other files to the base pack, so keep that pack in place.
Use the new `MODEL_DIR` with the serving command above and the
[matched benchmark settings](qualification.md#reproducing-the-short-workloads).

## DeepSeek V4.1 Flash 1214

Use the [2.5 bpw EXL3 snapshot](https://huggingface.co/SourceHat-Labs/DeepSeek-V4.1-Flash-1214-EXL3-2.5bpw/tree/2b040a4d53f944717d4c8272deabae9daa2da3f7)
on three peer-connected GPUs. Set `ENGRAM_DIR` to the original FP8
[index and two table shards](fitq.md#check-before-loading) on NVMe.
The EXL3 model supplies both DSpark and the CPU vision tower.

```sh
ampweave serve-deepseek --model-dir "$MODEL_DIR" --engram-dir "$ENGRAM_DIR" \
  --served-model-name deepseek-v4.1-flash-1214 --host 127.0.0.1 --port 8000 \
  --prompt-1214 --max-context 524288 --max-running 8 \
  --kv-tokens 1572864 --auto-kv-slot-budget 1572864 --workspace-mib 256 \
  --transport require-peer --pipeline-prefill --idle-chunk 256 --mixed-chunk 256 \
  --dspark --sampled-dspark --vision
```

For the [3.4 bpw EXL3 snapshot](https://huggingface.co/SourceHat-Labs/DeepSeek-V4.1-Flash-1214-EXL3-3.4bpw/tree/2bd300f9120d04aa9a4b31cd20fe5dd22b68ff38),
use four peer-connected GPUs and change **both** token arguments to
`--kv-tokens 524288 --auto-kv-slot-budget 524288`. These are shared
floors. Check the actual pool after loading each variant. The
[FITQ command](fitq.md#serving) uses different chunks, workspace and
companion flags. Do not carry over the EXL3 prefill pipeline.

## Inkling 2 Mini

### EXL3 and AmpWeave v1

Use the exact `SNAPSHOT_LOCK` for the converted `MODEL_DIR`. It must
describe the files you are serving, including any altered weights. The
source pins for the conversions are
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7)
and [Derisked](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked/tree/c352150aacc7d0ca4f6e4f4994cfe39b1077daa8).
See the [pack guide](ampweave-v1.md) for the Derisked conversion. The
server detects image support from the pack configuration.

```sh
ampweave serve --model-dir "$MODEL_DIR" --snapshot-lock "$SNAPSHOT_LOCK" \
  --served-model-name local-model --host 127.0.0.1 --port 8000 \
  --max-context 1048576 --kv-tokens 1048576 --max-running 8 \
  --idle-chunk 256 --mixed-chunk 64 --gpu-memory-utilization 0.99 \
  --gpu-greedy --prompt-lookup-depth 4 --vision-device cpu
```

For the Derisked AmpWeave v1 pack use `--mixed-chunk 256`. On a 48 GiB
device the stock EXL3 example starts with `1007360` for both context
and KV floor. The modified 8.6 bpw EXL3 variant uses `393216` for both.
Treat each lock, context and measured pool independently.

Allow enough time for uncached prefill. On one 64 GiB card, Inkling
8.6 bpw retrieved a key from 1,042,601 uncached input tokens. Prefill
took 125.5 minutes (138.4 tokens/s) with a four-hour client timeout.
The measured pool held 2,172,416 positions across five slots. For
interactive use, choose a shorter prompt or reuse an existing prefix.

### GGUF with a separate vision tower

Set `MODEL_FILE` and `MODEL_SHA256` from your GGUF conversion record.
Use its matching `TOKENIZER_DIR`. For images, `VISION_DIR` must contain
the matching dense visual weights, configuration, tokenizer and template.
The loader checks text geometry, EOS, tokenizer and template identity;
the tokenizer must include `<|unused_200054|>`. The example pairs
Derisked GGUF with the Derisked AmpWeave v1 pack. To run text only,
omit `--vision-model-dir` and its value.

```sh
ampweave serve-gguf --model-file "$MODEL_FILE" --model-sha256 "$MODEL_SHA256" \
  --tokenizer-dir "$TOKENIZER_DIR" --vision-model-dir "$VISION_DIR" \
  --served-model-name local-model --host 127.0.0.1 --port 8000 \
  --max-context 524288 --kv-tokens 524288 --max-running 8 \
  --idle-chunk 256 --mixed-chunk 64 --gpu-memory-utilization 0.99 \
  --gpu-greedy --int8-decode --prompt-lookup-depth 4
```

These identifiers describe specific conversions, not every file with
the same quantization name:

| Derisked GGUF | SHA-256 |
| --- | --- |
| Q3_K_M | `7a3d9b77b493270fbd8d607e5950cbceac85ab791bc32e77edd21de0c3d14838` |
| Q4_K_M | `287b1734ff315fb4dfb994d2b6affac4b44b50d9e93da3592dffd1fa58cd8a23` |

## HY4 Flash EXL3

This native path requires an already converted pack from the
[HY4 Flash source](https://huggingface.co/tencent/Hy4-flash/tree/d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959).
Set `FIXED_DIR` to the common weights and tokenizer, `EXPERT_DIR` to the
matching EXL3 expert variant, `ENGRAM_MANIFEST` to the NVMe table
manifest (`state.json`), and `DRAFT_DIR` to the
[DFly2-B6 snapshot](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6/tree/0124b55995600047285a720d7b8c46905029db0f).
Use two peer-connected devices for 4.875 bpw or three for 8.0 bpw.
This command uses a fixed pool and is text only.

```sh
ampweave serve-hy4 --fixed "$FIXED_DIR" --experts "$EXPERT_DIR" \
  --engram "$ENGRAM_MANIFEST" --dfly2-b6 "$DRAFT_DIR" \
  --served-model-name local-model --host 127.0.0.1 --port 8000 \
  --max-context 524288 --kv-tokens 1048576 --max-running 2 \
  --idle-chunk 256 --mixed-chunk 128 --vram-limit-mib 63488 \
  --workspace-mib 2048 --transport require-peer
```

`--dfly2-b6` enables drafting by default. Each six-row block has one
anchor and up to five proposals. The target verifies proposals before
committing them. Check `ampweave_draft_proposed_tokens_total` and
`ampweave_draft_accepted_tokens_total` over an eligible request.
For a target-only comparison, send the same prompt, seed and sampler
with `"speculative_decoding": false`. See the
[local check](serving.md#local-check) for a controlled pair.

## Other loaders

MiMo V2 and Flash Next expose `--vision --vision-device cpu` and
`--mtp-depth 1` for compatible checkpoints. These switches do not load a
separate DFlash model. See `ampweave serve-mimo --help` and
`ampweave serve-flash-next --help` for the required inputs. For the
experimental dense and SenseNova Loop paths, see
[hybrid serving](qwen-hybrid.md). Check the
[support matrix](model-support-matrix.md) before relying on any of these
paths; a loader alone does not establish checkpoint compatibility.

After startup, use the [local check](serving.md#local-check) with your
served ID and port. For a multimodal deployment also send an
[inline image](serving.md#image-input) and verify that the answer changes
when the content changes. See [troubleshooting](serving.md#troubleshooting)
for startup, admission and image errors.
