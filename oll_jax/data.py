"""Streaming English / math / code corpus for pretraining, straight from the Hugging Face hub (all human-written;
no synthetic or model-generated text). Each source is a list of shard files; background threads download shards in a
fixed shuffled order, turn the documents into bytes (UTF-8, documents separated by a blank line) and keep a large
rolling buffer per source. Batches are windows of T+1 bytes drawn from the buffers by mixture weight.
The first shard of every source is held out (validation); training never reads it."""
import gzip, io, json, os, threading, time, urllib.request
import numpy as np

HF = "https://huggingface.co/datasets"
UA = {"User-Agent": "oll-research/0.1"}


def _list(repo, prefix, suffix):
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}/tree/main/{prefix}", headers=UA)
    files = json.load(urllib.request.urlopen(req, timeout=120))
    return sorted(f"{HF}/{repo}/resolve/main/{x['path']}" for x in files if x.get("type") == "file" and x["path"].endswith(suffix))


SOURCES = {
    # name: (repo, folder, file suffix, text field, mixture weight)
    "web": ("HuggingFaceFW/fineweb-edu", "sample/10BT", ".parquet", "text", 0.40),
    "math": ("HuggingFaceTB/finemath", "finemath-4plus", ".parquet", "text", 0.15),
    "openmath": ("open-web-math/open-web-math", "data", ".parquet", "text", 0.05),
    "code": ("codeparrot/codeparrot-clean", "", ".json.gz", "content", 0.20),
    "wiki": ("wikimedia/wikipedia", "20231101.en", ".parquet", "text", 0.12),
    "books": ("emozilla/pg19", "data", ".parquet", "text", 0.08),
}


def documents(path, field):
    """yields the text of every document in a downloaded shard"""
    if path.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    yield json.loads(line)[field]
                except Exception:
                    continue
    else:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            for t in pf.read_row_group(rg, columns=[field]).column(field).to_pylist():
                if t:
                    yield t


# ---------------------------------------------------------------------------------------------- hygiene
# Every evaluation set that will be reported (test / validation splits): training documents sharing any normalised
# 50-byte span with them are dropped (decontamination), and exact duplicate documents are dropped across all sources.
EVAL_SETS = [  # (repo, config, split, fields)
    ("openai/gsm8k", "main", "test", ("question", "answer")),
    *[("EleutherAI/hendrycks_math", c, "test", ("problem", "solution")) for c in
      ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")],
    ("openai/openai_humaneval", "openai_humaneval", "test", ("prompt", "canonical_solution")),
    ("google-research-datasets/mbpp", "full", "test", ("text", "code")),
    ("allenai/ai2_arc", "ARC-Challenge", "test", ("question",)), ("allenai/ai2_arc", "ARC-Easy", "test", ("question",)),
    ("Rowan/hellaswag", "default", "validation", ("ctx",)), ("baber/piqa", "default", "validation", ("goal",)),
    ("allenai/winogrande", "winogrande_xl", "validation", ("sentence",)), ("EleutherAI/lambada_openai", "en", "test", ("text",)),
    ("cais/mmlu", "all", "test", ("question",)),
]
NGRAM = 50
_W = np.random.default_rng(1234).integers(1, 2 ** 63, NGRAM, dtype=np.uint64) | np.uint64(1)


def normalise(b):
    """lower-case, every run of whitespace -> one space"""
    a = np.frombuffer(b, dtype=np.uint8) if isinstance(b, (bytes, bytearray)) else b
    a = np.where((a >= 65) & (a <= 90), a + 32, a).astype(np.uint8)
    ws = (a == 32) | (a == 9) | (a == 10) | (a == 13)
    keep = ~(ws & np.concatenate([[False], ws[:-1]]))
    a = np.where(ws, 32, a).astype(np.uint8)
    return a[keep]


def span_hashes(a):
    """hash of every NGRAM-byte span (positions 0..len-NGRAM), uint64 arithmetic"""
    n = len(a) - NGRAM + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    a = a.astype(np.uint64)
    with np.errstate(over="ignore"):
        for k in range(NGRAM):
            h += a[k:k + n] * _W[k]
    return h


def eval_hashes(cache):
    path = os.path.join(cache, "eval_spans.npy")
    if os.path.exists(path):
        return np.load(path)
    import pyarrow.parquet as pq
    hs = []
    for repo, cfg, split, fields in EVAL_SETS:
        try:
            urls = json.load(urllib.request.urlopen(urllib.request.Request(
                f"https://huggingface.co/api/datasets/{repo}/parquet/{cfg}/{split}", headers=UA), timeout=120))
            for u in urls:
                t = pq.read_table(io.BytesIO(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300).read()))
                for f in fields:
                    for s in t.column(f).to_pylist():
                        if s:
                            hs.append(span_hashes(normalise(str(s).encode("utf-8", errors="replace"))))
        except Exception as e:
            print(f"evaluation set {repo}/{cfg}/{split} not loaded for decontamination: {e}", flush=True)
    H = np.unique(np.concatenate(hs)) if hs else np.zeros(0, dtype=np.uint64)
    np.save(path, H)
    print(f"decontamination: {len(H)} distinct {NGRAM}-byte spans from {len(EVAL_SETS)} evaluation sets", flush=True)
    return H


class Hygiene:
    def __init__(self, cache):
        self.E = eval_hashes(cache)
        self.seen = set()
        self.lock = threading.Lock()

    def keep(self, docs):
        """docs: list of bytes -> (kept docs, n contaminated, n duplicate)"""
        import hashlib
        out, nc, nd = [], 0, 0
        if len(self.E):
            norm = [normalise(d) for d in docs]
            off = np.cumsum([0] + [len(x) for x in norm])
            h = span_hashes(np.concatenate(norm)) if off[-1] else np.zeros(0, dtype=np.uint64)
            i = np.searchsorted(self.E, h).clip(max=len(self.E) - 1)
            hit = np.nonzero(self.E[i] == h)[0]
            bad = set(np.searchsorted(off, hit, side="right") - 1)       # (spans across a boundary flag the first doc)
        else:
            bad = set()
        for j, d in enumerate(docs):
            if j in bad:
                nc += 1; continue
            key = hashlib.blake2b(d, digest_size=8).digest()
            with self.lock:
                if key in self.seen:
                    nd += 1; continue
                self.seen.add(key)
            out.append(d)
        return out, nc, nd


def download(url, dst, tries=5):
    for k in range(tries):
        try:
            tmp = dst + ".part"
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            print(f"download failed ({k + 1}/{tries}) {url}: {e}", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"could not download {url}")


class Source:
    def __init__(self, name, repo, folder, suffix, field, cache, buf_bytes, seed=0, files=None, hygiene=None):
        self.name, self.field, self.cache, self.hyg = name, field, cache, hygiene
        self.dropped_contaminated = self.dropped_duplicates = 0
        self.files = files if files is not None else _list(repo, folder, suffix)
        rng = np.random.default_rng(seed)
        self.val_file, train = self.files[0], self.files[1:]
        self.order = list(rng.permutation(len(train))) if train else []
        self.train = train
        self.buf = np.zeros(buf_bytes, dtype=np.uint8)
        self.fill = 0          # bytes valid in buf
        self.head = 0          # next write position (ring)
        self.read_total = 0
        self.shards_done = 0
        self.lock = threading.Lock()
        self.stop = False

    def _append(self, b):
        n = len(b)
        if n >= len(self.buf):
            b = b[-len(self.buf):]; n = len(b)
        with self.lock:
            e = self.head + n
            if e <= len(self.buf):
                self.buf[self.head:e] = b
            else:
                k = len(self.buf) - self.head
                self.buf[self.head:] = b[:k]; self.buf[:n - k] = b[k:]
            self.head = e % len(self.buf)
            self.fill = min(len(self.buf), self.fill + n)
            self.read_total += n

    def run(self):
        i = 0
        while not self.stop and self.train:
            url = self.train[self.order[i % len(self.order)]]
            dst = os.path.join(self.cache, f"{self.name}_{i % len(self.order)}{'.json.gz' if url.endswith('.json.gz') else '.parquet'}")
            try:
                download(url, dst)
                chunk = []
                size = 0

                def flush(ch):
                    if self.hyg is not None:
                        ch, nc, nd = self.hyg.keep(ch)
                        self.dropped_contaminated += nc; self.dropped_duplicates += nd
                    if ch:
                        self._append(np.frombuffer(b"\n\n".join(ch) + b"\n\n", dtype=np.uint8))
                for t in documents(dst, self.field):
                    chunk.append(t.encode("utf-8", errors="replace"))
                    size += len(chunk[-1])
                    if size > 8 << 20:
                        flush(chunk); chunk, size = [], 0
                    if self.stop:
                        break
                if chunk:
                    flush(chunk)
                os.remove(dst)
                self.shards_done += 1
            except Exception as e:
                print(f"source {self.name}: shard skipped ({e})", flush=True)
            i += 1

    def window(self, rng, n):
        with self.lock:
            f, h = self.fill, self.head
            start = (h - f + int(rng.integers(0, f - n))) % len(self.buf)
            idx = (start + np.arange(n)) % len(self.buf)
            return self.buf[idx].copy()


class Corpus:
    def __init__(self, cache="/tmp/oll_data", buf_mb=1024, sources=None, weights=None, seed=0, min_fill_mb=64, hygiene=True):
        os.makedirs(cache, exist_ok=True)
        spec = sources or SOURCES
        self.hyg = Hygiene(cache) if hygiene else None
        self.src = {k: Source(k, *v[:4], cache=cache, buf_bytes=buf_mb << 20, seed=seed, hygiene=self.hyg) for k, v in spec.items()}
        w = weights or {k: v[4] for k, v in spec.items()}
        self.names = list(self.src); self.p = np.array([w[k] for k in self.names]) / sum(w[k] for k in self.names)
        self.rng = np.random.default_rng(seed)
        self.threads = [threading.Thread(target=s.run, daemon=True) for s in self.src.values()]
        for t in self.threads:
            t.start()
        while any(s.fill < max(min_fill_mb << 20, 1 << 20) for s in self.src.values()):
            time.sleep(5)
            print({k: f"{s.fill >> 20} MB" for k, s in self.src.items()}, flush=True)

    def batch(self, B, T):
        """(B, T+1) uint8 windows; rows drawn by mixture weight"""
        ks = self.rng.choice(len(self.names), size=B, p=self.p)
        return np.stack([self.src[self.names[k]].window(self.rng, T + 1) for k in ks]), [self.names[k] for k in ks]

    def stats(self):
        return {k: dict(read_MB=s.read_total >> 20, shards=s.shards_done, buffer_MB=s.fill >> 20,
                        dropped_contaminated=s.dropped_contaminated, dropped_duplicates=s.dropped_duplicates) for k, s in self.src.items()}

    def validation(self, cache, per_source_bytes=4 << 20):
        """the held-out first shard of every source, first per_source_bytes of it"""
        out = {}
        for k, s in self.src.items():
            dst = os.path.join(cache, f"val_{k}{'.json.gz' if s.val_file.endswith('.json.gz') else '.parquet'}")
            if not os.path.exists(dst):
                download(s.val_file, dst)
            b, size = [], 0
            for t in documents(dst, s.field):
                b.append(t.encode("utf-8", errors="replace") + b"\n\n"); size += len(b[-1])
                if size >= per_source_bytes:
                    break
            out[k] = np.frombuffer(b"".join(b)[:per_source_bytes], dtype=np.uint8)
        return out


class StreamRows:
    """rows that read long stretches of one source in order (for training with a carried state): every call returns
    the next window of each row and which rows started a new stretch (their state must be reset)"""

    def __init__(self, corpus, n, stretch, seed=0):
        self.c, self.n, self.stretch = corpus, n, stretch
        self.rng = np.random.default_rng(seed)
        self.src = [None] * n; self.pos = [0] * n
        self.age = list((np.arange(n) * stretch) // max(n, 1))             # staggered restarts

    def next(self, T):
        out, reset = [], np.zeros(self.n, bool)
        for i in range(self.n):
            if self.src[i] is None or self.age[i] % self.stretch == 0:
                k = self.c.names[int(self.rng.choice(len(self.c.names), p=self.c.p))]
                s = self.c.src[k]
                with s.lock:
                    f, h = s.fill, s.head
                self.src[i] = k
                self.pos[i] = (h - f + int(self.rng.integers(0, max(1, f - self.stretch * (T + 1))))) % len(s.buf)
                reset[i] = True
            s = self.c.src[self.src[i]]
            idx = (self.pos[i] + np.arange(T + 1)) % len(s.buf)
            with s.lock:
                out.append(s.buf[idx].copy())
            self.pos[i] = (self.pos[i] + T) % len(s.buf)
            self.age[i] += 1
        return np.stack(out), reset
