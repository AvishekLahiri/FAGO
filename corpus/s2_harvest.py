"""Harvest all papers of selected CORE A*/A AI/ML venues (2024-2026) from Semantic Scholar,
keeping those with an arXiv version.  Output: meta/s2_<acronym>.jsonl (one paper per line)."""
import json, os, sys, time, requests

API = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "title,externalIds,venue,year,publicationVenue,publicationTypes,fieldsOfStudy,openAccessPdf"
YEARS = "2024-2026"
OUT = sys.argv[1]
VENUES = json.load(open(sys.argv[2]))          # {acronym: [S2 venue names]}
only = set(sys.argv[3:])
KEY = os.environ.get("S2_API_KEY")


def get(params):
    for attempt in range(60):
        try:
            r = requests.get(API, params=params, timeout=60,
                             headers={"x-api-key": KEY} if KEY else {})
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(min(5 + 3 * attempt, 60))
    raise RuntimeError(f"giving up on {params}")


for acr, names in VENUES.items():
    if only and acr not in only:
        continue
    path = os.path.join(OUT, f"s2_{acr}.jsonl")
    if os.path.exists(path):
        continue
    seen, rows = set(), []
    for name in names:
        token = None
        while True:
            p = {"venue": name, "year": YEARS, "fields": FIELDS}
            if token:
                p["token"] = token
            d = get(p)
            for x in d.get("data", []):
                if x["paperId"] not in seen:
                    seen.add(x["paperId"])
                    x["_query_venue"] = name
                    rows.append(x)
            token = d.get("token")
            time.sleep(1.5)
            if not token:
                break
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    os.replace(tmp, path)
    n_ax = sum(1 for x in rows if (x.get("externalIds") or {}).get("ArXiv"))
    print(f"{acr}: {len(rows)} papers, {n_ax} with arXiv", flush=True)
