"""Collect the routed moments directly from a local Inkling reference."""
import argparse
import json
from pathlib import Path
import random

import torch
from safetensors.torch import save_file
from transformers import AutoProcessor
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from moments import digest


CORPORA = (("c4.utf8", 8), ("wiki.utf8", 8), ("code.utf8", 8), ("technical.utf8", 4), ("multilingual.utf8", 4))
SEED = 20261120
TOKENS = 256
CHUNK = 2


def run(args):
    cfg=json.loads((args.reference/"config.json").read_text())["text_config"]
    loop=cfg["loop_config"]
    visits={i: loop["num_passes"] if loop["core_start"]<=i<loop["core_end"] else 1
            for i in range(cfg["num_hidden_layers"])}
    h,e=cfg["hidden_size"],cfg["n_routed_experts"]
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32=False
    tokenizer=AutoProcessor.from_pretrained(args.reference,local_files_only=True).tokenizer
    reference=Inkling2LoopForConditionalGeneration.from_pretrained(args.reference,local_files_only=True,
        dtype=torch.bfloat16,device_map={"":args.device},experts_implementation="eager",
        attn_implementation="eager").eval()
    text_model=reference.model.language_model
    rng=random.Random(SEED)
    corpus_hashes={}
    sequences=[]
    for name,count in CORPORA:
        path=args.corpus/name
        corpus_hashes[name]=digest(path)
        source=path.read_text()
        for _ in range(count):
            offset=rng.randrange(len(source)-8192)
            row=tokenizer.encode(source[offset:offset+8192],add_special_tokens=False)
            if len(row)<TOKENS:
                raise ValueError(f"Calibration source {name} had too few tokens")
            sequences.append(row[:TOKENS])
    rng.shuffle(sequences)
    sums={i:torch.zeros((e,h),dtype=torch.float64) for i in visits}
    routed={}
    def collect(i):
        def hook(_,inputs):
            routed.setdefault(i,[]).append(tuple(x.detach().cpu().contiguous() for x in inputs))
        return hook
    handles=[layer.mlp.experts.register_forward_pre_hook(collect(i)) for i,layer in enumerate(text_model.layers)]
    try:
        with torch.inference_mode():
            for j in range(0,len(sequences),CHUNK):
                routed.clear()
                text_model(input_ids=torch.tensor(sequences[j:j+CHUNK],device=args.device),use_cache=False)
                if {i:len(x) for i,x in routed.items()}!=visits:
                    raise ValueError("The reference did not execute the declared visits")
                for i,frames in sorted(routed.items()):
                    x,ids,weights=(torch.cat(parts) for parts in zip(*frames,strict=True))
                    x=x.double().reshape(-1,h)
                    ids=ids.long().reshape(len(x),-1)
                    weights=weights.double().reshape_as(ids)
                    out=torch.zeros((len(x),e),dtype=torch.float64)
                    out.scatter_add_(1,ids,weights.square())
                    sums[i].addmm_(out.T,x.square())
    finally:
        for handle in handles: handle.remove()
    args.out.mkdir()
    payload=args.out/"model.safetensors"
    save_file({f"layer{i}.moments":x.float() for i,x in sums.items()},payload)
    receipt={"format":"ampweave-routed-moments-v1","sha256":digest(payload),"visits":visits,
             "capture_identity":{"revision":args.reference_revision,"transformers":args.transformers_revision,
             "corpora":dict(CORPORA),"corpus_sha256":corpus_hashes,
             "seed":SEED,"sequence_tokens":TOKENS,"sequences_per_chunk":CHUNK}}
    (args.out/"calibration.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","corpus","out"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    cli.add_argument("--reference-revision",required=True)
    cli.add_argument("--transformers-revision",required=True)
    cli.add_argument("--device",default="cuda:0")
    cli.add_argument("--threads",type=int,default=4)
    run(cli.parse_args())
