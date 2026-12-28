"""
Step 1: Stream-download PrimeKG edges.csv (Harvard Dataverse doi:10.7910/DVN/IXA7BM)
and extract ONLY curated biomedical relations needed for TCM network medicine:
  - disease_protein (DisGeNET + MONDO/OMIM curated disease-gene associations)
  - pathway_protein (Reactome biological pathway-gene associations)
  - indication      (FDA/DrugBank drug-disease indications, for optional cross-domain check)

Streaming avoids storing the full 369 MB raw edges.csv on disk.
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import csv
import io
import os
import urllib.request
import pandas as pd

BASE_DIR = os.path.join(_REPO_ROOT, "/data/raw/primekg".lstrip("/"))
NODES_PATH = os.path.join(BASE_DIR, "nodes.tab")
EDGES_URL = "https://dataverse.harvard.edu/api/access/datafile/6180616"
KEEP_RELS = {"disease_protein", "pathway_protein", "indication"}


def main():
    os.makedirs(BASE_DIR, exist_ok=True)
    out_dp = os.path.join(BASE_DIR, "primekg_disease_protein.tsv")
    out_pp = os.path.join(BASE_DIR, "primekg_pathway_protein.tsv")
    out_ind = os.path.join(BASE_DIR, "primekg_drug_indication.tsv")

    if os.path.exists(out_dp) and os.path.getsize(out_dp) > 100_000:
        print("PrimeKG filtered TSVs already exist; skipping download.")
        return

    print("Loading PrimeKG nodes.tab...")
    nodes = pd.read_csv(NODES_PATH, sep="\t")
    idx_to_meta = {}
    for row in nodes.itertuples(index=False):
        idx_to_meta[int(row.node_index)] = (
            str(row.node_id),
            str(row.node_type),
            str(row.node_name),
            str(row.node_source),
        )

    print(f"Streaming PrimeKG edges.csv from {EDGES_URL} ...")
    req = urllib.request.Request(EDGES_URL, headers={"User-Agent": "Mozilla/5.0"})
    dp_seen, pp_seen, ind_seen = set(), set(), set()

    with urllib.request.urlopen(req, timeout=300) as resp:
        text_stream = io.TextIOWrapper(resp, encoding="utf-8", newline="")
        reader = csv.reader(text_stream)
        header = next(reader)
        print("edges.csv header:", header)
        rel_col = header.index("relation")
        x_col = header.index("x_index")
        y_col = header.index("y_index")

        n_lines = 0
        for row in reader:
            n_lines += 1
            if n_lines % 1_000_000 == 0:
                print(
                    f"  processed {n_lines:,} lines | dp={len(dp_seen):,}, "
                    f"pp={len(pp_seen):,}, ind={len(ind_seen):,}"
                )
            rel = row[rel_col]
            if rel not in KEEP_RELS:
                continue
            xi, yi = int(row[x_col]), int(row[y_col])
            xm = idx_to_meta.get(xi)
            ym = idx_to_meta.get(yi)
            if not xm or not ym:
                continue

            if rel == "disease_protein":
                if xm[1] == "disease" and ym[1] == "gene/protein":
                    dp_seen.add((xi, xm[0], xm[2], yi, ym[0], ym[2]))
                elif ym[1] == "disease" and xm[1] == "gene/protein":
                    dp_seen.add((yi, ym[0], ym[2], xi, xm[0], xm[2]))
            elif rel == "pathway_protein":
                if xm[1] == "pathway" and ym[1] == "gene/protein":
                    pp_seen.add((xi, xm[0], xm[2], yi, ym[0], ym[2]))
                elif ym[1] == "pathway" and xm[1] == "gene/protein":
                    pp_seen.add((yi, ym[0], ym[2], xi, xm[0], xm[2]))
            elif rel == "indication":
                if xm[1] == "drug" and ym[1] == "disease":
                    ind_seen.add((xi, xm[0], xm[2], yi, ym[0], ym[2]))
                elif ym[1] == "drug" and xm[1] == "disease":
                    ind_seen.add((yi, ym[0], ym[2], xi, xm[0], xm[2]))

    print(f"Done streaming {n_lines:,} lines.")
    pd.DataFrame(
        sorted(dp_seen),
        columns=["disease_idx", "mondo_id", "disease_name", "gene_idx", "entrez_id", "gene_symbol"],
    ).to_csv(out_dp, sep="\t", index=False)
    pd.DataFrame(
        sorted(pp_seen),
        columns=["pathway_idx", "reactome_id", "pathway_name", "gene_idx", "entrez_id", "gene_symbol"],
    ).to_csv(out_pp, sep="\t", index=False)
    pd.DataFrame(
        sorted(ind_seen),
        columns=["drug_idx", "drug_id", "drug_name", "disease_idx", "mondo_id", "disease_name"],
    ).to_csv(out_ind, sep="\t", index=False)

    print(
        f"Saved:\n  {out_dp} ({len(dp_seen):,} edges)\n"
        f"  {out_pp} ({len(pp_seen):,} edges)\n"
        f"  {out_ind} ({len(ind_seen):,} edges)"
    )


if __name__ == "__main__":
    main()
