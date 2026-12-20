"""Activate the routed SHI4 test kernels for all Flash Next layers."""
import ctypes as C
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import Weights
lib=C.CDLL("./build/shi/native.so")
lib.shi_run.argtypes=[C.c_int]+[C.c_void_p]*5+[C.c_uint]
def native(self,prefix,inputs,selected):
    layer=int(prefix.split('.')[1])
    ids=np.ascontiguousarray(selected,np.int32)
    tokens,used=ids.shape
    x=np.ascontiguousarray(inputs,np.float32)
    assert used==10 and x.shape==(tokens,2560)
    desc=[]
    for part in ('gate','up','down'):
        key=prefix+'ffn_'+part+'_exps.weight'
        k,n,m=self.desc[key]['shape']
        assert m==512 and n*k==640*2560
        desc.append(self.address(key,0,n*m))
    types=(C.c_int*3)(*(v[0] for v in desc))
    src=(C.c_void_p*3)(*(v[1] for v in desc))
    out=np.empty((tokens,used,2560),np.float32)
    self.misses=lib.shi_run(layer,types,src,ids.ctypes.data,x.ctypes.data,out.ctypes.data,tokens)
    if self.misses<0: raise RuntimeError("native expert failed")
    return out
Weights.routed=native
