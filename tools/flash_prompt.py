"""Plan a token tile using the same weights and recurrent state as decode."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np


class PromptGraph:
    def __init__(self, graph):
        self.graph = g = graph
        self.limit = min(4096,max(1,int(os.getenv("SHIFTER_FN_TILE","512"))))
        self.lib = g.w.lib
        self.lib.fn_prompt.argtypes = [C.c_void_p,C.c_size_t,C.c_uint32]
        self.lib.fn_tiled.argtypes = [C.c_bool]
        self.lib.fn_tiled(os.getenv("SHIFTER_FN_TILED","1")=="1")
        self.res,self.host = g.buffer(self.limit*10240)
        self.position,self.params = g.buffer(self.limit*65)
        # Scores span slots 12..15, routed output spans 14..15. Avoid a
        # single multi-GiB mapping when widening the token dimension.
        self.mapping = {}
        for first in range(0,16,4):
            addr,_ = g.buffer(self.limit*16384*4)
            self.mapping.update({g.slot(first+i):addr+65536*i*self.limit for i in range(4)})
        self.mapping.update({g.res:self.res,g.position:self.position})
        self.rot,table = g.buffer(g.gpu_limit*64)
        angles = np.arange(g.gpu_limit)[:,None]*g.freqs
        table = table.reshape(-1,64)
        table[:,:32],table[:,32:] = np.cos(angles),np.sin(angles)
        self.pool = {}
        self.norms = {}
        for name in g.short_cache:
            dev,data = g.buffer(g.gpu_limit//4*64)
            self.pool[name] = dev,data.view(np.float16).reshape(-1,128)
            g.prefix = name
            self.norms[name] = (g.fp("indexer.q_norm.weight",128),g.fp("indexer.k_norm.weight",128))
        # Reuse a 128 MiB score buffer across independent query slices.
        self.slice_size = 512
        self.dots,_ = g.buffer(65536*min(self.limit,self.slice_size))
        self.keep,_ = g.buffer(512*self.limit)
        self.last = None
        self.saved = {}
        self.plans = {}
        self.verified_logits = self.head = None
        if g.output_ops is not None and os.getenv("SHIFTER_FN_VERIFY_HEAD") == "1":
            # Each retained output tile produces [batch, rows]. Keep its
            # original layout until the last dispatch completes.
            self.head, self.head_host = g.buffer(8*g.w.desc["output.weight"]["shape"][1])
            self.head_tiles = []
            offset = 0
            for op,_,typ,addr,x,y,k,n,*_ in g.output_ops.tolist():
                if op==12 and x==g.x:
                    self.head_tiles.append((offset,n))
                    offset += n
            if offset != g.w.desc["output.weight"]["shape"][1]:
                raise ValueError("Incomplete verification output plan")
        self.readers = ThreadPoolExecutor(max_workers=8)

    def checkpoints(self):
        # Save the small convolution rings, but only the rank-one GDN
        # updates, never a full 108 MiB state for each speculative token.
        if self.saved:
            return
        for p,(ring,state) in self.graph.states.items():
            r,rview = self.graph.buffer(7*ring.size)
            s,_ = self.graph.buffer(8*(2048+6144+48))
            self.saved[p] = (r,s,rview.reshape(7,*ring.shape))

    def commit(self,model,accepted):
        if not self.last[2] or not 1<=accepted<=self.last[0]:
            raise ValueError("Invalid pending verifier state")
        self.replay[:,4] = accepted
        if self.lib.fn_prompt(self.replay.ctypes.data,len(self.replay),1):
            raise RuntimeError("Vulkan GDN commit failed")
        if accepted==self.last[0]:
            return
        # KV is append-only. The next tile overwrites any rejected suffix.
        del model.history[accepted-self.last[0]:]
        for p,(ring,state) in self.graph.states.items():
            ring[:] = self.saved[p][2][accepted-1]
        for p,rings in self.ple_states.items():
            model.rings[p] = rings[accepted-1]

    def plan(self,batch,sparse,verify):
        g = self.graph
        segments = []
        replay = []
        ops = []
        def emit(op,groups,*args):
            ops.append([op,groups,*args,*([0]*(12-len(args)))])
        def cut(kind,p):
            arr = np.array(ops,dtype=np.uint64)
            segments.append((arr,np.flatnonzero(arr[:,0]==15),kind,p))
            ops.clear()
        layers = 0
        for records,kind,p in (g.sparse_segments if sparse else g.short_segments):
            for i,(op,groups,*a) in enumerate(records.tolist()):
                # Only patch exact base addresses. Job-table offsets and
                # gated activation offsets below depend on the batch size.
                a = [self.mapping.get(x,x) for x in a]
                if op==4:
                    emit(17,80,*a[:3],batch,self.saved[f"blk.{layers}."][0] if verify else 0)
                elif op==5:
                    emit(18,32*batch,a[0])
                elif op==6:
                    state,q,alpha,bias,decay,beta,y = a[:7]
                    log = self.saved[f"blk.{layers}."][1] if verify else 0
                    emit(19,1536,state,q,bias,decay,batch,alpha,beta,y,log)
                    if verify:
                        replay.append([25,1536,state,log]+[0]*10)
                elif op==7:
                    emit(20,48*batch,*a[:3])
                elif op==8:
                    emit(8,1,*a)
                    emit(10,0)
                    types = [int(x[2]) for x in records[i+1:i+11] if x[0]==13]
                    assert len(types)==3
                    supported = [(16,18,22),(16,18,22),(6,20,42)]
                    mask = sum(1<<(16+j) for j,t in enumerate(types) if t in supported[j])
                    if mask == 7<<16:
                        mask |= 1<<19
                    emit(21,1,a[2],mask+batch*10,0,*a[3:])
                elif op==14 and sparse:
                    emit(op,groups,*a)
                    name = f"blk.{layers}."
                    args = (self.position,a[8],self.pool[name][0],self.mapping[g.slot(9)],
                            *self.norms[name],self.rot,self.dots,self.keep)
                    emit(10,0)
                    emit(22,5,*args)
                    for start in range(0,batch,self.slice_size):
                        q = list(args)
                        q[0] += start*65*4
                        q[3] += start*512*4
                        q[8] += start*512*4
                        for tag in (23,24):
                            emit(10,0)
                            emit(tag,1,*q,min(self.slice_size,batch-start))
                elif op in (15,16) and sparse:
                    a[4 if op==15 else 5]=self.keep
                    emit(op,groups,*a)
                elif op==11:
                    if a[2]==6400:
                        a[1] = a[0]+25600*batch
                    emit(11,groups*batch,a[0],a[1],a[2]*batch)
                elif op==13:
                    job = (int(records[i,3])-g.slot(12))//240
                    assert job in (0,1,2)
                    emit(13,groups,a[0],job,a[2],a[3])
                else:
                    emit(op,groups,*a)
                if op==9:
                    layers += 1
                    # Bound individual submissions on a power-limited APU.
                    # The next layer reads the same resident residual.
                    if batch>8 and layers%(2 if batch>2048 else 4)==0 and layers<48:
                        emit(10,0)
                        cut("continue",p)
            if verify and kind=="done" and self.head is not None:
                # Append the HC mixer and the vocabulary tiles in the same
                # submission. Only the tile outputs need batch-sized offsets.
                offset = 0
                for op,groups,*args in g.output_ops.tolist():
                    if op==12 and args[2]==g.x:
                        args[3] = self.head+4*batch*offset
                        offset += args[5]
                    emit(op,groups,*(self.mapping.get(x,x) for x in args))
            cut(kind,p)
        if verify:
            self.replay = np.array(replay,dtype=np.uint64)
        self.segments = segments
        self.last = (batch,sparse,verify)

    def prefill(self,model,tokens,verify=False):
        g = self.graph
        n = len(tokens)
        base = len(model.history)
        if not (1<=n<=self.limit and base+n<=g.gpu_limit):
            raise ValueError("Invalid GPU prompt length")
        if base<g.short_limit<base+n:
            raise ValueError("Split the prompt at the sparse attention boundary")
        if g.short_start is None:
            if base:
                for p,(kv,_) in g.short_cache.items():
                    kv[:base] = model.cache[p][:base]
                    if base>=g.short_limit:
                        self.pool[p][1][:base//4] = model.pools[p][1][:base//4]
                    k = base%4
                    if k:
                        raw = g.short_cache[p][1]
                        first = (base-k)%len(raw)
                        raw[first:first+k] = model.pools[p][0][:k]
            g.short_start = base
        elif base==g.short_limit:
            for p,(_,pooled) in self.pool.items():
                g.pool_history(model,p,pooled,base)
        sparse = base>=g.short_limit
        if verify:
            if n>8:
                raise ValueError("Verification supports up to eight tokens")
            self.checkpoints()
            self.ple_states = {}
        key = (n,sparse,verify)
        if key in self.plans:
            self.segments,self.last = self.plans[key],key
        elif key!=self.last:
            self.plan(*key)
            if n<=8:
                self.plans[key] = self.segments
        # The 320M-row n-gram table is demand paged. Fault disjoint
        # slices concurrently while the first transformer layer runs.
        reads = []
        if n>=128:
            history = model.history[-2:] + list(tokens)
            shift = min(base,2)
            step = (n+7)//8
            for i in range(0,n,step):
                prev = history[max(0,shift+i-2):shift+i]
                reads.append(self.readers.submit(model._ple_embeddings,tokens[i:i+step],prev))
        elif 1<n<16:
            # A verifier tile shares both predecessors. Fetch its n-grams
            # while layer zero runs, before committing any speculative state.
            reads.append(self.readers.submit(model._ple_embeddings, list(tokens), model.history[-2:]))
        pos = np.arange(base,base+n)
        params = self.params[:n*65].reshape(n,65)
        params[:,0] = pos
        params[:,1:33] = np.cos(pos[:,None]*g.freqs)
        params[:,33:] = np.sin(pos[:,None]*g.freqs)
        res = self.host[:n*10240].reshape(n,4,2560)
        res[:] = np.stack([g.w.rows("token_embd.weight",token,1) for token in tokens])
        for ops,idx,kind,p in self.segments:
            ops[idx,1] = 6*min(base+n,2051)
            if sparse:
                ops[ops[:,0]==23,1] = (base+n+15)//16
            if kind=="done" and g.output_pending:
                ops = g.with_output(ops,self.res)
            if self.lib.fn_prompt(ops.ctypes.data,len(ops),n):
                raise RuntimeError("Vulkan prefill failed")
            if kind=="ple":
                if n>=16 and not verify:
                    emb = np.concatenate([r.result() for r in reads]) if reads else None
                    model.ple_batch(p,res,tokens,emb)
                    continue
                emb = reads[0].result() if reads else model._ple_embeddings(tokens,model.history)
                # The shared projection buffers fit 128 pairs of HC vectors.
                parts = [g.w.parallel(p,("ple_key","ple_value"),emb[i:i+128])
                         for i in range(0,n,128)]
                keys,values = (np.concatenate(pair) for pair in zip(*parts))
                for i,(key,value) in enumerate(zip(keys,values)):
                    res[i] = model.ple(p,res[i],key,value)
                    if verify and i+1<n:
                        self.ple_states.setdefault(p+"ple",[]).append(model.rings[p+"ple"].copy())
        self.verified_logits = None
        if verify and self.head is not None:
            # Prefix snapshots can outlive this mutable Vulkan allocation.
            self.verified_logits = np.concatenate([
                self.head_host[n*i:n*(i+size)].reshape(n,size)
                for i,size in self.head_tiles], axis=1)
        if not verify and hasattr(model,"draft_tail"):
            last = min(len(model.draft_tail),n)
            model.draft_tail[pos[-last:]%len(model.draft_tail)] = res[-last:]
        model.history.extend(tokens)
        return res
