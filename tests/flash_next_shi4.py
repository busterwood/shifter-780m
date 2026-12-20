"""Requantize complete gate/up and down matrices from three production-codec layers."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import Weights

w=Weights(sys.argv[1],sys.argv[2])
for layer in (0,16,40):
    for names in (("gate","up"),("down",)):
        matrices=[]
        for name in names:
            tensor=f"blk.{layer}.ffn_{name}_exps.weight"
            k,n,_=w.desc[tensor]["shape"]
            matrices.append(w.rows(tensor,0,n))
        matrix=np.concatenate(matrices)
        bits=matrix.view(np.uint32)
        bf16=((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)
        block=512 if k%512==0 else 128
        result=subprocess.check_output([sys.argv[3],sys.argv[4],str(k),str(len(matrix)),str(block)],
                                       input=bf16.tobytes())
        print(json.dumps(dict(layer=layer,expert=0,projections=names,columns=k,rows=len(matrix),
                              block=block,relative_weight_l2=float(result))),flush=True)
