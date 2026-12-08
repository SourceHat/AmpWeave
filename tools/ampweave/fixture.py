"""Generate an independent synthetic input and verify a v1 expert shard."""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import struct
import subprocess
import tempfile


PREFIX = "model.llm.layers.0.mlp.experts."
H, I = 64, 32


def shard(path, tensors):
    header, body = {}, bytearray()
    for name, (dtype, shape, data) in sorted(tensors.items()):
        offset = len(body)
        body.extend(data)
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, len(body)])
    js = json.dumps(header,separators=(",",":")).encode()
    js += b" " * (-len(js) % 8)
    path.write_bytes(struct.pack("<Q",len(js))+js+body)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")


def generate(root, tool):
    with tempfile.TemporaryDirectory() as scratch:
        work=Path(scratch)
        source=work/"source"
        source.mkdir()
        cfg = dict(model_type="inkling2_loop",eos_token_id=2, text_config={
            "model_max_length":4096,"num_hidden_layers":1,"hidden_size":H,"intermediate_size":I,
            "n_routed_experts":1,"num_experts_per_tok":1,"num_key_value_heads":1,"num_attention_heads":1,
            "head_dim":128,"swa_num_attention_heads":1,"swa_num_key_value_heads":1,"swa_head_dim":128,
            "sliding_window_size":1024,"sconv_kernel_size":4,"local_layer_ids":[],
            "loop_config":dict(core_start=0,core_end=1,num_passes=1,gate_rank=4),
            "mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":1.0,"rms_norm_eps":1e-6,
            "d_rel":16,"rel_extent":16,"qk_l2_clip_threshold":22.6274,"rel_l2_clip_threshold":8.0,
            "log_scaling_alpha":0.1,"log_scaling_n_floor":8192,
            "n_layers_per_attn_res_block":1,"vocab_size":128,"unpadded_vocab_size":128,"final_logit_softcapping":30.0,
        })
        write(source/"config.json",cfg)
        tensors={}
        for part, rows, cols in (("w13",2*I,H),("w2",H,I)):
            name=PREFIX+part+"_weight"
            data=bytes(((r+c*3)%16)+((r*2+c)%16)*16 for r in range(rows) for c in range(cols//2))
            tensors[name]=("U8",[1,rows,cols//2],data)
            tensors[name+"_scale"]=("F8_E4M3",[1,rows,cols//16],bytes([0x38])*(rows*cols//16))
            for suffix in ("_amax","_outer_scale_denominator"):
                tensors[name+suffix]=("F32",[1],struct.pack("<f",1.0))
        shard(source/"model.safetensors",tensors)
        source_lock=work/"source.lock.json"
        write(source_lock,{"schema":1,"repo":"synthetic/ampweave-fixture","revision":"0"*40,
                          "sha256":{p.name:digest(p) for p in source.iterdir()}})
        calibration=work/"calibration"
        calibration.mkdir()
        f=calibration/"model.safetensors"
        shard(f,{"layer0.moments":("F32",[1,H],struct.pack(f"<{H}f",*range(1,H+1)))})
        write(calibration/"calibration.json",{"format":"ampweave-routed-moments-v1","sha256":digest(f),"visits":{"0":1}})
        subprocess.run([str(tool.resolve()),"ampweave-pack","--source",str(source),"--source-lock",str(source_lock),
                        "--calibration",str(calibration),"--out",str(root),"--layer","0"],check=True)


def verify(root):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    tile = 32
    packed_width = H - tile
    layout = {
        "down.q": ("I8", [1, H // tile, I // tile, tile, tile], "b"),
        "down.scale": ("F32", [1, H], "f"),
        "gate_up.columns": ("I32", [H], "i"),
        "gate_up.kept": ("BF16", [1, 2, I, tile], "H"),
        "gate_up.q": ("I8", [1, 2, I // tile, packed_width // tile, tile, tile], "b"),
        "gate_up.scale": ("F32", [1, 2, I], "f"),
    }
    shard_name = "ampweave-layer-000.safetensors"
    index_name = "model.safetensors.index.json"
    spec = json.loads((root / "snapshot.lock.json").read_text())
    require(
        spec["sha256"].keys() == {shard_name, index_name, "ampweave.json", "calibration.json"},
        "unexpected files in the synthetic seal",
    )
    for name, expected in spec["sha256"].items():
        require(digest(root / name) == expected, f"wrong digest for {name}")

    data = (root / shard_name).read_bytes()
    size, = struct.unpack_from("<Q", data)
    start = 8 + size
    require(start <= len(data), "truncated header")
    header = json.loads(data[8:start])
    weight_map = {PREFIX + name: shard_name for name in layout}
    index = json.loads((root / index_name).read_text())
    manifest = json.loads((root / "ampweave.json").read_text())
    require(header.keys() == weight_map.keys() and index["weight_map"] == weight_map,
            "unexpected tensor names or shard map")
    require(
        manifest["format"] == "ampweave-v1"
        and manifest["weight_bytes"] == index["metadata"]["total_size"] == len(data) - start,
        "wrong format or payload size",
    )
    values = {}
    cursor = 0
    for name in sorted(layout, key=lambda name: header[PREFIX + name]["data_offsets"][0]):
        dtype, shape, code = layout[name]
        entry = header[PREFIX + name]
        begin, end = entry["data_offsets"]
        fmt = "<" + code
        require(
            entry["dtype"] == dtype and entry["shape"] == shape and begin == cursor
            and end - begin == prod(shape) * struct.calcsize(fmt),
            f"invalid layout for {name}",
        )
        values[name] = [v for (v,) in struct.iter_unpack(fmt, data[start + begin:start + end])]
        cursor = end
    require(cursor == len(data) - start, "payload has missing or unindexed bytes")

    e2m1 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)

    def source_value(row, col):
        c, lane = divmod(col, 2)
        return e2m1[((row + c * 3) if lane == 0 else (row * 2 + c)) % 16]

    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    def scale(row):
        return f32(max(map(abs, row)) / 127 or 1.0)

    def quantize(weight, row_scale):
        return max(-127, min(127, round(f32(weight / row_scale))))

    gate_up = [[source_value((r % I) * 2 + r // I, c) for c in range(H)] for r in range(2 * I)]
    importance = [0.] * H
    for row in gate_up:
        original_scale = scale(row)
        for c, weight in enumerate(row):
            error = f32(weight - f32(quantize(weight, original_scale) * original_scale))
            importance[c] += (c + 1) * error * error
    protected = set(sorted(range(H), key=lambda c: (-importance[c], c))[:tile])
    columns = sorted(set(range(H)) - protected) + sorted(protected)
    require(values["gate_up.columns"] == columns, "wrong protected channel order")

    def verify_matrix(name, rows, order):
        width = len(order)
        for r, row in enumerate(rows):
            expected_scale = scale([row[c] for c in order])
            require(values[name + ".scale"][r] == expected_scale, f"wrong {name} row scale")
            for c, src in enumerate(order):
                tile_offset = (r // tile) * (width // tile) + c // tile
                offset = tile_offset * tile * tile + (r % tile) * tile + c % tile
                require(values[name + ".q"][offset] == quantize(row[src], expected_scale),
                        f"wrong {name} weight in tile {tile_offset}")

    verify_matrix("gate_up", gate_up, columns[:packed_width])
    for r, row in enumerate(gate_up):
        for c, src in enumerate(columns[packed_width:]):
            bits = struct.unpack("<I", struct.pack("<f", row[src]))[0] >> 16
            require(values["gate_up.kept"][r * tile + c] == bits, "wrong protected BF16 weight")
    down = [[source_value(r, c) for c in range(I)] for r in range(H)]
    verify_matrix("down", down, range(I))
    print("Synthetic expert shard: all six tensors match the documented layout and values")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--generate-with",type=Path)
    a=p.parse_args()
    if a.generate_with: generate(a.directory,a.generate_with)
    verify(a.directory)
