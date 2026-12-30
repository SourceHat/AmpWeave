# Decision, image and video servers

Use the [native distribution](../README.md#install) and select one
dedicated GPU by its full UUID in `CUDA_VISIBLE_DEVICES`. The examples
share a loopback port; run one at a time. They use separate checkpoints
and APIs. Start with [the tested configurations](model-support-matrix.md#other-endpoints)
and wait for `GET /readyz` to return 200 before sending work.

## SystemOne decisions

Clef and RLCD score a nonempty set of typed questions against one state.
They return probabilities and zero generated tokens. They do not support
chat, speculative decoding or image input.

Download `Clef-Q8_0.gguf` from the
[Clef GGUF snapshot](https://huggingface.co/ggml-org/Clef-GGUF/tree/d2aa75cb425ae922b5c3c15ef3157d417b7f7641).
Set `MODEL_DIR` to the directory containing the file.

```sh
ampweave serve-clef --model-file "$MODEL_DIR/Clef-Q8_0.gguf" \
  --model-sha256 537d3c88008b8a4bcdf12d9b79f1e3161fbe02f530b84048bb8f16461b01ddb3 \
  --max-context 262144 --idle-chunk 2048 --vram-limit-mib 36864 \
  --served-model-name cloudflare-clef --host 127.0.0.1 --port 8000
```

From another terminal:

```sh
python3 -B tools/ampweave/check_systemone.py http://127.0.0.1:8000 cloudflare-clef
```

For RLCD, the [source checkpoint](https://huggingface.co/SourceHat-Labs/RLCD-27B/tree/e7ed1038dc9dac8a20133ba8b6b4b96e43ee33a8)
is in safetensors format. This command needs a converted GGUF with its
trained joint decision head. The hash identifies the conversion, not a
file in that source snapshot. The RLCD contract uses a text `context`
and an optional list of `evidence` strings.

```sh
ampweave serve-clef --model-file "$MODEL_DIR/SourceHat-RLCD-27B-Q8_0.gguf" \
  --model-sha256 1a02fe739054c5091d63956c6f60287112e3f459f39a53b33d9c245c4773f9e3 \
  --max-context 262144 --idle-chunk 2048 --vram-limit-mib 36864 \
  --int8-projections --served-model-name sourcehat-rlcd-27b \
  --host 127.0.0.1 --port 8000
```

Run the same checker with model `sourcehat-rlcd-27b` and `--rlcd`.
It checks probability sums and score consistency, repeats the request
with opaque IDs for RLCD, and expects malformed questions to return 400.

## Images

These small generation and reference-edit examples use 512 x 512 images
and six steps. For Qwen Image, point `MODEL_DIR` at the complete
[BF16 snapshot](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3).

```sh
ampweave serve-qwen-image --model-dir "$MODEL_DIR" --steps 6 \
  --size 512x512 --default-size 512x512 --reference-resolution 256 \
  --served-model-name qwen-image-2.1 --host 127.0.0.1 --port 8000
```

For H3 use the [Comfy-Org ConvRot weights](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/892de7cb61df49753bf15145a711154803a355cb)
under `H3_DIR`. Point `H3_SUPPORT` at the separate
[MiniMax tokenizer snapshot](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/fbde899fffb5c5225ee8dd7027680113746af42e).

```sh
ampweave serve-minimax-h3-image --steps 6 --size 512x512 --default-size 512x512 \
  --denoiser "$H3_DIR/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors" \
  --conditioner "$H3_DIR/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
  --tokenizer "$H3_SUPPORT/tokenizer/tokenizer.json" \
  --visual-vae "$H3_DIR/vae/minimax_h3_image_vae_fp16.safetensors" \
  --served-model-name minimax-h3-image --host 127.0.0.1 --port 8000
```

Use `POST /v1/images/generations`. For H3 replace the model ID in
this request with `minimax-h3-image`.

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A blue ceramic teapot on a white table","size":"512x512","steps":6,"seed":14327}' \
  | python3 -c 'import base64,json,sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"], validate=True))' > teapot.png
```

For `POST /v1/images/edits`, include an `image` field containing a PNG
data URL and a prompt describing the edit. See the
[serving guide](serving.md#api) for endpoint conventions.

## Wan video

The Remix recipe uses separate high- and low-noise experts for text
and first-frame conditioning. The
[Remix snapshot](https://huggingface.co/FX-FeiHou/wan2.2-Remix/tree/4369125a0f1157c6b8768df18b7e81bacd5fdc1f)
identifies the source. Set `T2V_HIGH` and `T2V_LOW` to compatible FP8
v2.0 experts, and `I2V_HIGH` and `I2V_LOW` to the FP8 v3.0 pair.
Set `UMT5` to the BF16 UMT5-XXL encoder and `WAN_VAE` to
`split_files/vae/wan_2.1_vae.safetensors` from the
[Wan components](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/tree/5df3a4a3ed0628002308022198249dbbbd045d09).
Model files are separate from the server archive. Set `FFMPEG` to an
absolute path to FFmpeg with libx264 support.

```sh
ampweave serve-wan --default-size 320x192 --size 320x192 --fps 8 \
  --default-seconds 1 --chunk-seconds 1 --sampling-preset remix \
  --ffmpeg "$FFMPEG" --text-encoder "$UMT5" --vae "$WAN_VAE" \
  --t2v-high "$T2V_HIGH" --t2v-low "$T2V_LOW" \
  --i2v-high "$I2V_HIGH" --i2v-low "$I2V_LOW" \
  --served-model-name wan2.2-a14b --host 127.0.0.1 --port 8000
```

Submit a short job:

```sh
curl -fsS http://127.0.0.1:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-a14b","prompt":"A paper boat on a calm lake","seconds":1,"steps":6,"size":"320x192","seed":1214}'
```

Expect HTTP 202. Use the returned `id` in `GET /v1/videos/{id}`.
Once the state is `completed`, fetch `GET /v1/videos/{id}/content` for
the MP4. For image conditioning, supply a PNG data URL in `first_frame`.
If the server rejects a size, use a resolution enabled at launch.
The one-second example is a format and playback check, not a quality
or throughput benchmark.
