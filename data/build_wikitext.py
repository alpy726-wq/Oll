"""WikiText-103 (raw), the standard Wikipedia language-modelling corpus (~103M words of human-written Good and Featured
articles), as raw UTF-8 bytes. Splits are the official ones: train / validation / test (held out, never trained on).
Output: data/wt103/{train,val,test}.bin (uint8)."""
import io, os, sys, urllib.request
import pyarrow.parquet as pq

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wt103")
API = "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/"
UA = {"User-Agent": "oll-research/0.1"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read()


def build(split, name):
    path = os.path.join(OUT, name + ".bin")
    if os.path.exists(path):
        return
    import json
    urls = json.loads(get(API + split))
    with open(path + ".tmp", "wb") as f:
        for u in urls:
            for line in pq.read_table(io.BytesIO(get(u))).column("text").to_pylist():
                f.write(line.encode("utf-8"))
    os.replace(path + ".tmp", path)
    print(name, os.path.getsize(path), "bytes", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for split, name in (("validation", "val"), ("test", "test"), ("train", "train")):
        build(split, name)
    sys.exit(0)
