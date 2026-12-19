"""Download PDFs and OAI-PMH metadata (licence, categories, dates) for a list of arXiv ids.
Usage: arxiv_download.py selection.csv out_dir
Resumable: skips papers whose pdf and meta json both exist. Polite: >= 3 s between requests."""
import csv, json, os, shutil, sys, time, requests
import xml.etree.ElementTree as ET

sel, out = sys.argv[1], sys.argv[2]
pdf_dir, meta_dir = os.path.join(out, "pdf"), os.path.join(out, "arxiv_meta")
os.makedirs(pdf_dir, exist_ok=True); os.makedirs(meta_dir, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "figure-kg-research-harvester/0.1"
NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXiv/"}
last = [0.0]


def polite_get(url, **kw):
    for attempt in range(8):
        wait = 3.1 - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.time()
        try:
            r = S.get(url, timeout=120, **kw)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(10 * (attempt + 1))
    return None


def oai(aid):
    r = polite_get("https://export.arxiv.org/oai2", params={
        "verb": "GetRecord", "identifier": f"oai:arXiv.org:{aid}", "metadataPrefix": "arXiv"})
    if r is None:
        return None
    m = ET.fromstring(r.content).find(".//a:arXiv", NS)
    if m is None:
        return None
    t = lambda k: (m.findtext(f"a:{k}", default="", namespaces=NS) or "").strip()
    return {"arxiv_id": aid, "title": " ".join(t("title").split()), "categories": t("categories").split(),
            "license": t("license"),
            "created": t("created"), "updated": t("updated"), "doi": t("doi"),
            "journal_ref": t("journal-ref"), "comments": t("comments"),
            "authors": [" ".join(filter(None, [a.findtext("a:forenames", "", NS), a.findtext("a:keyname", "", NS)]))
                        for a in m.findall("a:authors/a:author", NS)]}


rows = list(csv.DictReader(open(sel)))
done = fail = 0
for i, row in enumerate(rows):
    aid = row["arxiv_id"]
    safe = aid.replace("/", "_")
    pdf, mj = os.path.join(pdf_dir, safe + ".pdf"), os.path.join(meta_dir, safe + ".json")
    if os.path.exists(pdf) and os.path.exists(mj):
        continue
    if shutil.disk_usage(out).free < 8 * 2**30:
        print("STOP: less than 8 GB free on disk", flush=True); break
    if not os.path.exists(mj):
        m = oai(aid)
        if m is None:
            fail += 1; print("META FAIL", aid, flush=True); continue
        m.update({k: row.get(k, "") for k in ("venue", "year", "s2_paper_id", "s2_venue")})
        json.dump(m, open(mj, "w"), indent=1)
    if not os.path.exists(pdf):
        r = polite_get(f"https://export.arxiv.org/pdf/{aid}")
        if r is None or not r.content.startswith(b"%PDF"):
            fail += 1; print("PDF FAIL", aid, flush=True); continue
        open(pdf + ".part", "wb").write(r.content); os.replace(pdf + ".part", pdf)
    done += 1
    if done % 50 == 0:
        print(f"{i+1}/{len(rows)} done={done} fail={fail}", flush=True)
print(f"finished done={done} fail={fail}", flush=True)
