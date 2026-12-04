"""Export the official CUDA-generated complex RoPE cache without loading weights.

Run under the DS41 heavy lock using ref/python.sh. This imports the official
module unchanged and calls its own precompute_freqs_cis function.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types
import torch

p=argparse.ArgumentParser()
p.add_argument("--weights",type=Path,required=True)
p.add_argument("--inference-dir",type=Path,default=None)
p.add_argument("--rows",type=int,default=8192)
p.add_argument("--output",type=Path,required=True)
a=p.parse_args()
assert 1<=a.rows<=1048576
inf=a.inference_dir or (a.weights/"inference")
sys.path.insert(0,str(inf))
try:
    import kernel as _kernel_probe  # noqa: F401
except ModuleNotFoundError as exc:
    # Windows does not ship tilelang Python wheels; export-rope only invokes pure-PyTorch precompute_freqs_cis.
    if exc.name and exc.name.split(".")[0] == "tilelang":
        stub = types.ModuleType("kernel")
        for _fn in ("act_quant", "fp4_act_quant", "fp4_gemm", "fp8_gemm", "hc_split_sinkhorn", "sparse_attn"):
            setattr(stub, _fn, None)
        sys.modules["kernel"] = stub
    else:
        raise
from model import precompute_freqs_cis
c=json.loads((inf/"config.json").read_text(encoding="utf-8"))
a.output.parent.mkdir(parents=True,exist_ok=True)
tmp=a.output.with_suffix(".partial")
torch.set_default_device("cuda")
with tmp.open("wb") as f:
    for original,base in ((0,c["rope_theta"]),(c["original_seq_len"],c["compress_rope_theta"])):
        cis=precompute_freqs_cis(c["rope_head_dim"],a.rows,original,base,c["rope_factor"],c["beta_fast"],c["beta_slow"])
        f.write(torch.view_as_real(cis).cpu().numpy().tobytes())
tmp.replace(a.output)
meta=dict(schema="ds41-rope-v1",rows=a.rows,source_sha256=hashlib.sha256((inf/"model.py").read_bytes()).hexdigest(),sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),torch=torch.__version__,dtype="F32",layout="[2,rows,32,2] pure-SWA then compressed")
Path(str(a.output)+".json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8",newline="\n")
print(json.dumps(meta))
