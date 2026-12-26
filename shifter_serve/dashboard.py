"""Metadata-only request history for /dashboard and /stats."""
import json
import logging
import threading
import time
from collections import Counter, deque
from pathlib import Path


GPU_BUSY_PATHS = sorted(Path('/sys/class/drm').glob('card[0-9]*/device/gpu_busy_percent'))
HWMON = next((p for path in GPU_BUSY_PATHS[:1]
              for p in path.parent.glob('hwmon/hwmon*')), None)


def sensor(path, scale=1):
    try:
        return round(int(path.read_text()) / scale, 1)
    except (OSError, ValueError):
        return None


def live_counters(run):
    # /slots also tracks prompt and generated text. Only project numeric fields.
    if run is None:
        return {'active': False}
    elapsed = max(0, time.time() - run['t0'])
    start = run.get('decode_start')
    done = run['prefilled']
    seconds = run.get('prefill_s', elapsed)
    return {'active': True, 'elapsed_s': round(elapsed, 1), 'decode_start': start,
            'out_tokens': run['decoded'], 'prefill_done': done,
            'prefill_total': run['prompt_tokens'] - (run['cached_tokens'] or 0),
            'prefill_tok_s': round(done / seconds, 1) if seconds > 0 else 0,
            'tok_s': round(max(0, run['decoded'] - 1) / max(1e-6, time.time() - start), 1) if start else 0}


class Stats:
    def __init__(self, name, capacity, log_path=''):
        self.name, self.capacity = name, capacity
        self.log_path = log_path
        self.started = time.time()
        self.lock = threading.Lock()
        self.recent = deque(maxlen=100)
        self.n = 0
        self.totals = dict.fromkeys(('prompt_tokens', 'completion_tokens', 'cached_tokens', 'prefilled',
                                     'prefill_s', 'decode_s', 'spec_rounds', 'spec_accepted', 'spec_drafted'), 0)
        self.cache_hits = Counter()
        self.finishes = Counter()

    def record(self, stats, finish, ephemeral=False):
        # Never serialize the raw generation stats: those include the user's text.
        rec = {key: stats.get(key, 0) for key in self.totals}
        rec.update(t=round(time.time(), 3), finish=finish, ephemeral=ephemeral,
                   ttft_s=stats.get('ttft_s'), cache=stats.get('cache', 'miss'),
                   prefill_tok_s=round(rec['prefilled'] / rec['prefill_s'], 1) if rec['prefill_s'] > 0 else 0,
                   tok_s=round(stats['tok_s'], 1))
        with self.lock:
            self.n += 1
            rec['n'] = self.n
            self.recent.append(rec)
            for k in self.totals:
                self.totals[k] += rec[k]
            self.cache_hits[rec['cache']] += 1
            self.finishes[finish] += 1
        if self.log_path:
            try:
                with open(self.log_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec) + '\n')
            except OSError as exc:
                logging.warning('Cannot append request stats: %s', exc)

    def snapshot(self, run=None):
        with self.lock:
            recent = list(self.recent)
            tot = dict(self.totals)
            hits = dict(self.cache_hits)
            fin = dict(self.finishes)
            count = self.n
        tot['prefill_tok_s'] = round(tot['prefilled'] / tot['prefill_s'], 1) if tot['prefill_s'] > 0 else 0
        tot['tok_s'] = round(tot['completion_tokens'] / tot['decode_s'], 1) if tot['decode_s'] > 0 else 0
        tot['spec_accept'] = round(tot['spec_accepted'] / tot['spec_drafted'], 3) if tot['spec_drafted'] else 0
        return {'model': self.name, 'capacity': self.capacity, 'uptime_s': round(time.time() - self.started, 1),
                'live': live_counters(run), 'gpu_busy_percent': sensor(GPU_BUSY_PATHS[0]) if GPU_BUSY_PATHS else None,
                'temperature_c': sensor(HWMON / 'temp1_input', 1e3) if HWMON else None,
                'power_w': sensor(HWMON / 'power1_average', 1e6) if HWMON else None,
                'requests': count, 'totals': tot, 'cache_hits': hits, 'finishes': fin, 'recent': recent}
