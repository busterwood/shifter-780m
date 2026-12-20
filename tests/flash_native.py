"""Run native SHI4 and GGUF on the same ten routed experts, including gate/up/down."""
import json,sys,subprocess,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import Weights, FlashNext, silu
w=Weights(sys.argv[1],"build/flash-next")
ids=list(map(int,Path(sys.argv[2]).read_text().splitlines()[0].split()))
class Capture(FlashNext):
    def moe(self,p,x):
        if p in ("blk.0.","blk.16.","blk.40."):
            s=self.w.batch(p+"ffn_gate_inp.weight",x[-1:])
            top=np.argsort(-s,axis=1,kind="stable")[:,:self.top_experts]
            np.savez(p+"npz",x=x[-1:],top=top)
        return super().moe(p,x)
if "capture" in sys.argv:
    Capture(w).prefill(ids)
for layer in (0,16,40):
    p=f"blk.{layer}."
    sample=np.load(p+"npz")
    x,top=sample["x"],sample["top"]
    ref=w.routed(p,x,top)[0]
    start=time.monotonic()
    for _ in range(20): w.routed(p,x,top)
    gguf_ms=(time.monotonic()-start)*50
    times=[]
    for names in (["gate","up"],["down"]):
        matrices=[]
        for expert in top[0]:
            rows=[]
            for name in names:
                tensor=p+"ffn_"+name+"_exps.weight"
                k,n,_=w.desc[tensor]["shape"]
                rows.append(w.rows(tensor,int(expert)*n,n))
            matrices.append(np.concatenate(rows))
        mat=np.stack(matrices)
        bits=mat.view(np.uint32)
        bf16=((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)
        inputs=np.repeat(x,len(top[0]),axis=0) if len(names)==2 else hidden
        r=subprocess.run(["build/native","build/spv",str(k),str(mat.shape[1]),str(len(mat))],
                         input=bf16.tobytes()+inputs.astype(np.float32).tobytes(),capture_output=True,check=True)
        measured=np.frombuffer(r.stdout,np.float32).reshape(len(mat),-1)
        expected=(mat@inputs[:,:,None]).squeeze(-1)
        err=np.linalg.norm(measured-expected)/np.linalg.norm(expected)
        fit,ms,l2=map(float,r.stderr.splitlines()[-1].split())
        times.append(ms)
        print(layer,names,"fit_s",fit,"native_ms",ms,"weight_err",l2,"projection_err",float(err),flush=True)
        if not np.isfinite(err) or err>0.5: raise ValueError("check projection")
        if len(names)==2:
            gate,up=np.split(measured,2,axis=1)
            hidden=silu(gate)*up
    print(layer,"gguf_ms",gguf_ms,"shi4_ms",sum(times),"expert_rel_l2",np.linalg.norm(measured-ref)/np.linalg.norm(ref),flush=True)
