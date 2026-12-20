"""Single-sequence MTP. Only the target may authorize a token."""
from bisect import bisect
from time import perf_counter
import numpy as np


class Speculator:
    def __init__(self, draft, model, streams):
        self.draft = draft
        self.model = model
        self.prompt = model.w.graph.prompt
        if not 0 < len(streams) <= min(len(model.history),draft.context_limit):
            raise ValueError("Draft initialization requires a prompt suffix")
        self.offset = len(model.history)-len(streams)
        self.hidden = streams[-1].copy()
        t = perf_counter()
        draft.seed(streams[:-1], model.history[self.offset+1:], 0)
        self.seed_s = perf_counter()-t
        self.draft_s = self.verify_s = self.commit_s = 0.
        self.tiles = [0]*9
        self.tried = self.matched = self.streak = 0
        self.wide = self.skipped = self.pairs = self.rebases = 0
        self.tested = 0
        self.attempts = self.pruned = 0
        self.policy = self.lookup = None
        self.copied = 0

    def renew(self, width, force=False):
        # The target keeps full history. Only the single-layer draft uses
        # a dense suffix, rebased before crossing its own QSA boundary.
        m, d = self.model, self.draft
        end = len(m.history)
        if not force and end-self.offset+width <= d.context_limit:
            return
        n = min(len(m.draft_tail),end,d.context_limit-width)
        if n<1:
            raise ValueError("Draft cache too small for verifier")
        self.offset = end-n
        streams = m.draft_tail[np.arange(self.offset,end)%len(m.draft_tail)]
        self.hidden = streams[-1].copy()
        t = perf_counter()
        d.seed(streams[:-1], m.history[self.offset+1:], 0)
        self.seed_s += perf_counter()-t
        self.rebases += 1

    def advance(self, pending, width=4, sample=None, threshold=0, probabilistic=False):
        begin = perf_counter()
        m, d = self.model, self.draft
        base = len(m.history)-self.offset
        if not 2 <= width <= min(8,self.prompt.limit,d.context_limit-base):
            raise ValueError("Invalid speculative batch")
        proposed = [pending]
        prev = self.hidden
        policy = self.policy
        reliable = True
        qs, observed = [], []
        reach, expected = 1., 1.
        # A long literal continuation can bypass all proposal projections.
        # The target verifies it with the same rollback as a neural proposal.
        copied = self.lookup.find(m.history,pending,width) if self.lookup else []
        if copied:
            proposed.extend(copied)
            width = len(proposed)
            probabilistic = False
        for i in range(0 if copied else width-1):
            # extend() is monotone in p. If even a certain next match
            # could not pay for a larger tile, skip the entire draft graph.
            if policy and i and not policy.extend(i+1,width,reach,expected,1.):
                self.pruned += 1
                width = i+1
                break
            self.attempts += 1
            prev, token = d.advance(prev, proposed[-1], base-1+i)
            if policy:
                bucket, p = policy.estimate(i,d.confidence)
                if not policy.extend(i+1,width,reach,expected,p):
                    width = i+1
                    if i:
                        break
                observed.append(bucket)
                reach *= p
                expected += reach
            if i==0 and (width==1 or (not policy and d.confidence<threshold)):
                # The draft KV for this pending token is already valid.
                self.streak = 0
                self.skipped += 1
                self.draft_s += perf_counter()-begin
                row = m.step(pending)
                g = m.w.graph
                host = g.host if len(m.history)<=g.short_limit else self.prompt.host[:10240]
                self.hidden = host.reshape(4,2560).copy()
                self.tokens = [int(row.argmax()) if sample is None else sample(row)]
                if policy and not probabilistic:
                    policy.update(observed, int(token==self.tokens[0]))
                return row[None,:]
            reliable = reliable and d.confidence>=0.85
            # Each decision retains all draws it has inspected. Otherwise a
            # length selected using future proposals could bias sampling.
            if probabilistic:
                token, q = sample.propose(d.logits,d.d2t)
                qs.append(q)
            proposed.append(token)
            if not policy and i==2 and width==8 and not reliable:
                width=4
                break

        start = perf_counter()
        self.draft_s += start-begin
        self.tiles[width] += 1
        m.w.graph.attach(m)
        res = self.prompt.prefill(m,proposed,verify=True)
        logits = getattr(self.prompt,"verified_logits",None)
        if logits is None:
            hidden,_ = m.mix_prompt("output_hc",res,False)
            logits = m.w.batch("output.weight",hidden)
        self.tokens = []
        for used,row in enumerate(logits,1):
            # Sample only along the verified branch. A mismatch emits the
            # target sample, consuming no RNG draws for rejected positions.
            if probabilistic and used<width:
                token = sample.verify(row,proposed[used],qs[used-1])
            else:
                token = int(row.argmax()) if sample is None else sample(row)
            self.tokens.append(token)
            if used==width or token!=proposed[used]:
                break
        checked = perf_counter()
        self.verify_s += checked-start
        self.prompt.commit(m,used)
        self.hidden = res[used-1].copy()
        if hasattr(m,"draft_tail"):
            pos = np.arange(base,base+used)+self.offset
            m.draft_tail[pos%len(m.draft_tail)] = res[:used]
        # Refresh the draft KV from accepted *target* states. All rejected
        # positions will be overwritten, including on an immediate miss.
        committed = perf_counter()
        self.commit_s += committed-checked
        if copied:
            # There was no draft step for pending. Include its KV too.
            states = np.concatenate((prev[None],res[:used-1]))
            d.seed(states, proposed[:used], base-1)
            self.copied += used-1
            self.lookup.feedback(used)
        else:
            d.seed(res[:used-1], proposed[1:used], base)
        self.seed_s += perf_counter()-committed
        self.streak = self.streak+1 if used==width else 0
        self.wide += width==8
        self.pairs += width==2
        # Only the first mismatch is evidence. The untested suffix still
        # counts as draft work in the public acceptance metric.
        tested = min(used,width-1)
        self.tested += tested
        if policy:
            policy.update(observed[:tested], used-1)
        self.tried += width-1
        self.matched += used-1
        return logits[:used]

    def timings(self):
        return dict(mtp_seed_ms=1000*self.seed_s, mtp_draft_ms=1000*self.draft_s,
                    mtp_verify_ms=1000*self.verify_s, mtp_commit_ms=1000*self.commit_s,
                    mtp_tested_n=self.tested, mtp_skipped_n=self.skipped,
                    mtp_attempts_n=self.attempts, mtp_pruned_n=self.pruned,
                    mtp_copied_n=self.copied, mtp_rebases=self.rebases,
                    **{f"mtp_batch_{k}_n":n for k,n in enumerate(self.tiles) if n})


class DraftPolicy:
    """Compare expected accepted tokens per unit cost at the tile boundaries."""
    def __init__(self, full, probabilistic=False):
        # Relative cycle costs, including draft and recurrent-state replay.
        # Full-vocabulary proposals read an extra 474 MiB per draft step.
        # Median verifier ms on 780M, including the output head and GDN
        # commit. Width 1 is a normal target step without speculative state.
        verify = (0,80,101,116,123,141,153,170,180)
        proposal = 12. if full else 5.4
        self.cost = tuple(v+max(0,k-1)*proposal for k,v in enumerate(verify))
        prior = (.52,.67,.80,.91,.98) if probabilistic else (.23,.53,.76,.92,.986)
        self.hits = [12*p for p in prior]*2
        self.total = [12]*len(self.hits)

    def estimate(self, index, confidence):
        bucket = 5*int(index>0)+bisect((.25,.5,.75,.93),confidence)
        return bucket, self.hits[bucket]/self.total[bucket]

    def extend(self, width, goal, reach, expected, p):
        # The next proposal has just been evaluated but not sampled. Compare
        # all remaining tile sizes: cheap jumps to 4/8 can amortize a slower
        # intermediate width. The prior for unseen positions is conservative.
        gain = 0.
        for k in range(width+1,goal+1):
            reach *= p
            gain += reach
            if (expected+gain)*self.cost[width] > expected*self.cost[k]:
                return True
            p = .74+.16*reach
        return False

    def update(self, buckets, matched):
        for i,k in enumerate(buckets):
            if self.total[k] >= 48:
                self.total[k] *= .5
                self.hits[k] *= .5
            self.hits[k] += i<matched
            self.total[k] += 1


class SuffixDraft:
    """Bounded, request-local prompt lookup. Never predict from rejected IDs."""
    def __init__(self):
        self.data = bytearray()
        self.cooldown = 0

    def find(self, history, pending, limit):
        if self.cooldown:
            self.cooldown -= 1
            return []
        if limit<4 or len(history)<11:
            return []
        n = len(self.data)//4
        self.data.extend(np.asarray(history[n:]+[pending],dtype="<u4").tobytes())
        # pending is always committed, even on immediate rejection. Repeated
        # patterns may overlap the search suffix, e.g. a periodic list.
        match = self.data.rfind(self.data[-48:],0,len(self.data)-4)
        if match<0 or match%4:
            return []
        i = match//4+12
        k = limit-1
        run = history[i:i+k]
        if len(run)<k:
            run = run+[pending]
        return (run*((k+len(run)-1)//len(run)))[:k]

    def feedback(self, used):
        if used<=2:
            self.cooldown = 8
