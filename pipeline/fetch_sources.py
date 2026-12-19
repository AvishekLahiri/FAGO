"""Download the LaTeX source of each paper in a list from arXiv into WORK_DIR/src/<arxiv_id>/.
Usage: fetch_sources.py WORK_DIR sample_NAME.csv     (the csv is in WORK_DIR and has a column arxiv_id)
Resumable; >= 3.1 s between arXiv requests. Sources are untrusted: unpacked with tarfile's 'data' filter."""
import csv, gzip, io, os, shutil, sys, tarfile, time, requests

out = sys.argv[1]
sample = list(csv.DictReader(open(os.path.join(out, sys.argv[2]))))
S = requests.Session(); S.headers["User-Agent"] = "figure-kg-research-harvester/0.1"
last = [0.0]


def get(url):
    for attempt in range(6):
        wait = 3.1 - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.time()
        try:
            r = S.get(url, timeout=180)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(10 * (attempt + 1))
    return None


status = []
for row in sample:
    aid = row["arxiv_id"]; d = os.path.join(out, "src", aid.replace("/", "_"))
    if os.path.exists(os.path.join(d, ".done")):
        status.append((aid, open(os.path.join(d, ".done")).read())); continue
    if shutil.disk_usage(out).free < 8 * 2**30:
        print("STOP: <8 GB free"); break
    r = get(f"https://export.arxiv.org/e-print/{aid}")
    os.makedirs(d, exist_ok=True)
    kind = "fail"
    if r is not None:
        b = r.content
        if b.startswith(b"%PDF"):
            kind = "pdf-only"
        else:
            raw = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
            try:
                with tarfile.open(fileobj=io.BytesIO(raw)) as t:
                    t.extractall(d, filter="data")
                kind = "tar"
            except tarfile.TarError:
                open(os.path.join(d, "main.tex"), "wb").write(raw)
                kind = "single-tex"
    open(os.path.join(d, ".done"), "w").write(kind)
    status.append((aid, kind)); print(aid, kind, flush=True)

print("done", {k: sum(1 for _, x in status if x == k) for k in set(x for _, x in status)})
