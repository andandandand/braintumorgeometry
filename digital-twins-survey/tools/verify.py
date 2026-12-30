"""Offline release checks. Run after building the survey, with Python and Poppler."""
import csv
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        result = list(csv.DictReader(stream))
    assert result and all(None not in row and None not in row.values() for row in result), name
    return result


def unique(entries, field):
    values = {row[field] for row in entries}
    assert len(entries) == len(values) and "" not in values, field
    return values


def evidence():
    papers = rows("literature/evidence.csv")
    keys = unique(papers, "key")
    dois = {d.lower() for d in unique(papers, "doi")}
    meta = json.loads(read("literature/metadata.json"))
    assert len(papers) == len(dois) == 155 and dois == set(meta)
    for paper in papers:
        record = meta[paper["doi"].lower()]
        assert record["title"] == paper["title"] and record["doi"] == paper["doi"]
        assert paper["url"] == "https://doi.org/" + paper["doi"]
        assert paper["authors"] and int(paper["year"]) <= 2026
    assert Counter(p["role"] for p in papers) == {"core": 49, "enabling": 60, "contextual": 46}
    core = [p for p in papers if p["role"] == "core"]
    assert unique(rows("literature/core-methods.csv"), "key") == {p["key"] for p in core}
    assert Counter(p["design_code"] for p in core) == {"E1": 8, "E3": 29, "E4": 12}
    assert sum(p["molecular"] != "NA" for p in core) == 6
    assert sum(p["molecular"] == "M2" for p in core) == 2
    trials = rows("literature/trial-links.csv")
    assert len(trials) == 20 and {r["evidence_key"] for r in trials} <= keys
    assert len({r["nct_id"] for r in trials}) == 16
    assert {r["evidence_key"] for r in trials if r["nct_id"] == "NCT04771806"} == {
        "sAdaptive", "compAssim", "compMid", "compADC"}
    assert len(unique(rows("datasets/catalogue.csv"), "dataset")) == 12
    assert unique(rows("benchmarks/tasks.csv"), "task_id") == {"B"+str(i) for i in range(1,7)}
    print("Evidence: 155 DOI and title matches, 49 core methods, 20 report links to 16 trials.")
    return keys


def selection(keys):
    q = rows("literature/screening/queries.csv")
    raw = rows("literature/screening/retrieved.csv")
    log = rows("literature/screening/decisions.csv")
    assert len(q) == 10 and len(raw) == len(log) == 250
    for a, b in zip(raw, log):
        assert all(b[k] == v for k, v in a.items())
    for item in q:
        ranks = [int(x["rank"]) for x in raw if (x["group"], x["index"]) ==
                 (item["group"], item["index"])]
        assert ranks == list(range(1, int(item["sampled"])+1))
    assert Counter(x["index"] for x in raw) == {"PubMed": 166, "OpenAlex": 84}
    matches = {r["key"] for r in log if r["disposition"] == "Extracted"}
    assert len(matches) == 57 and len(keys - matches) == 98
    assert sum(x["disposition"].startswith("Repeat") for x in log) == 14
    for paper in rows("literature/evidence.csv"):
        locations = " ".join(x["row"] for x in log if x["key"] == paper["key"])
        assert (locations or "targeted") == paper["search_rows"]
    print("Discovery: 250 ranks, 236 distinct records, 57 selected plus 98 targeted additions.")


def manuscript(keys):
    main = read("manuscript/main.tex")
    body = "\n".join(read("manuscript/"+path+".tex") for path in
                     re.findall(r"\\input\{(sections/[^}]+)\}", main))
    cites = re.findall(r"\\cite[pt](?:\[[^\]]*\]){0,2}\{([^}]+)\}", body)
    cited = {k.strip() for group in cites for k in group.split(",")}
    bib = set(re.findall(r"^@\w+\{([^,]+),", read("manuscript/references.bib"), re.M))
    assert cited == keys == bib, (keys-cited, cited-keys, keys-bib)
    supplement = read("manuscript/supplementary.tex")
    assert all("{"+key+"}" in supplement for key in keys)
    abstract = main.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    assert len(abstract.split()) <= 250 and 1 <= main.count(r"\sep")+1 <= 7
    labels = set(re.findall(r"\{((?:fig|tab):[^}]+)\}", body))
    assert labels == set(re.findall(r"\\ref\{((?:fig|tab):[^}]+)\}", body))
    assert sum(label.startswith("tab:") for label in labels) == 5
    art = re.findall(r"\\art\{[^}]+\}\{([^}]+)\}", body)
    art += re.findall(r"\{\.\./figures/([^}]+)\.pdf\}", body)
    assert len(set(art)) == len(art) == 12
    for name in art + ["graphical-abstract"]:
        assert (ROOT/"figures"/(name+".pdf")).read_bytes().startswith(b"%PDF")
    bullets = read("submission/highlights.txt").strip().splitlines()
    assert 3 <= len(bullets) <= 5 and max(map(len,bullets)) <= 85
    assert re.findall(r"\\q\{(\d+)\}", read("submission/statement-of-significance.tex")) == [
        str(i) for i in range(1,19)]
    for name in ("manuscript/main", "manuscript/supplementary", "submission/statement-of-significance"):
        pdf = ROOT/(name+".pdf")
        text = subprocess.check_output(["pdftotext","-layout",str(pdf),"-"],encoding="utf-8")
        pages = [p for p in text.split("\f") if p.strip()]
        assert "??" not in text and "\ufffd" not in text and len(pages) >= 3, name
        print(f"{pdf.name}: {len(pages)} pages, no unresolved marks.")
        if (ROOT/(name+".log")).exists():
            warnings = re.findall(r"^.*(?:Overfull|undefined references|undefined citations|Missing character|^!).*$",
                                  read(name+".log"), re.M)
            assert not warnings, warnings
    if (ROOT/"manuscript/main.bbl").exists():
        assert read("manuscript/main.bbl").count(r"\bibitem") == len(keys)
    print(f"Manuscript: {len(cited)} cited works, {len(abstract.split())} abstract words, 12 figures, 5 tables.")


def numbers():
    coverage = rows("figures/source/coverage.csv")
    for item, expected in zip(coverage, [(1.57,2.03),(-.01,1.23)]):
        assert tuple(round(float(item[x])-float(item["expansion"]),2)
                     for x in ("gliodil","unet")) == expected
    assert len(coverage) == 2 and len(rows("experiments/threshold.csv")) == 99
    clock = rows("experiments/clock.csv")[-1]
    assert [float(clock[x]) for x in ("base_slow_ml","base_fast_ml","future_slow_ml",
                                       "future_fast_ml")] == [5.992,5.992,19.84,51.504]
    summary = rows("experiments/summary.csv")
    assert len(summary) == 28 and all(int(row["n"]) == 2048 for row in summary)
    error = {(r["config"],r["arm"]):float(r["volume"]) for r in summary}
    assert [round(error["reference",arm],2) for arm in "FG"] == [13.90,10.08]
    assert [round(error[c,"G"]-error[c,"F"],2) for c in ("reference","proxy_bias")] == [-3.82,.86]
    assert [round(float(r["volume_mape"]),2) for r in rows("experiments/support.csv")
            if r["arm"] == "A"] == [46.89,50.06]
    print("Results: matched-volume differences, time rescaling, assay contrasts and prior bounds agree.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so release checks remain enabled.")
    record_keys = evidence()
    selection(record_keys)
    manuscript(record_keys)
    numbers()
