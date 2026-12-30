#!/usr/bin/env python3
"""Offline verification of the NeuroAtlas knowledge files and survey crosswalk.

Run with Python 3.9+ from any directory. The default rewrites only the two reports.
Use --check to verify that both checked-in reports match the live source files.
"""
import argparse
import ast
import csv
import io
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SURVEY = ROOT.parent
KNOW = ROOT / "knowledge"
DOC = ROOT / "documentation"
PARTS = {"clinical": 180, "methods": 167, "extensions": 25}
LABS = set(range(1, 13))
SECTIONS = set(range(1, 17))
CITE = re.compile(r"\\cite[pt]\*?(?:\s*\[[^]]*\]){0,2}\s*\{([^}]+)\}")
LABELS = re.compile(r"\\section(\*?)\{([^}]+)\}")
# Reverse lookup. Each phrase must occur in the specified section and its
# destination must exist. The pairings are editorial, independent of aliases.
ANCHORS = {
    1: {"digital twin":"digital-twin", "infiltration":"infiltration", "radiogenomics":"radiogenomics"},
    2: {"diffuse gliomas":"diffuse-glioma", "midline glioma":"midline-glioma",
        "brain metastasis":"brain-metastasis", "confounding":"confounding"},
    3: {"patient-specific anatomy":"anatomical-twin", "updated twin":"updated-twin",
        "tested forecast":"validated-forecast", "treatment comparison":"policy-evaluation",
        "state on the patient":"state-space-model"},
    4: {"ADC":"adc", "RANO":"rano", "pseudoprogression":"pseudoprogression",
        "registration":"registration", "white matter":"white-matter",
        "threshold crossing":"isosurface"},
    5: {"reaction-diffusion":"reaction-diffusion","SIBIA":"registration","finite-volume":"finite-volume",
        "adjoint":"adjoint-method","DeepONet":"deeponet","MONAI":"monai","FEniCSx":"fenicsx",
        "PhysicsNeMo":"physicsnemo","TumorTwin":"tumortwin","Learn-Morph-Infer":"learned-inverse"},
    6: {"MGMT":"mgmt","IDH1":"idh","1p/19q":"codeletion","Ki-67":"ki67","EGFR":"egfr",
        "PDGFRA":"pdgfra","TERT":"tert","CDKN2A":"cdkn2a-b","2HG":"two-hg",
        "pseudotime":"pseudotime","RTOG 9402":"pcv","lineage tracing":"lineage-tracing",
        "astrocytomas":"astrocytoma","Ivy atlas":"ivy-gap"},
    7: {"structural ambiguity":"structural-identifiability","practical ambiguity":"practical-identifiability",
        "likelihood ridge":"likelihood-ridge","model discrepancy":"model-discrepancy",
        "frozen predictor":"double-counting","positive constant scalar coefficients":"invasion-length"},
    8: {"sequential Monte Carlo":"data-assimilation","ensemble Kalman":"ensemble-kalman-filter",
        "forecast horizon":"forecast-horizon"},
    9: {"PREDICT-GBM":"predict-gbm","UNITED":"adaptive-rt","SPECTRO GLIO":"dose-boost",
        "INDIGO":"vorasidenib","temozolomide":"temozolomide","days gained":"days-gained",
        "concordance correlation":"concordance-correlation","tumor-treating fields":"tumor-treating-fields",
        "U-Net":"convolutional-network"},
    10: {"BraTS":"brats","RHUH-GBM":"rhuh-gbm","UPenn-GBM":"upenn-gbm",
         "GLASS":"glass","LUMIERE":"lumiere","RTDOSE":"cfb-gbm",
         "pretraining provenance":"data-provenance","reserve at least one institution":"domain-generalization",
         "patient-level resampling":"cross-validation"},
    11: {"estimand":"estimand","continuous ranked probability score":"crps",
         "net benefit":"clinical-utility","parameter recovery":"parameter-recovery",
         "censoring":"censoring","new institution":"external-validation",
         "Hide a dated visit":"temporal-holdout","geometric expansion":"geometric-dilation",
         "reasons for returning":"selection-bias"},
    12: {"forward Euler":"forward-euler","Dice":"dice","negative control":"negative-control",
         "threshold":"threshold","bootstrap":"bootstrap","percentage error":"mape",
         "signed distance":"signed-distance","finite volumes":"finite-volume",
         "zero flux":"flux-conservation","harmonic means":"harmonic-mean",
         "coverage of central":"interval-coverage","Monte Carlo":"monte-carlo"},
    13: {"off-policy evaluation":"off-policy-evaluation","counterfactual":"counterfactual",
         "treatment consistency":"target-trial","sensitivity analysis":"sensitivity-analysis"},
    14: {"archive forecasts":"temporal-holdout","turnaround time":"silent-evaluation",
         "quality of life":"clinical-utility"},
    15: {"registration uncertainty":"registration","cohort reuse":"cohort-overlap",
         "assay":"tissue-assay"},
    16: {"growth speed":"front-speed","feasible policies":"policy-evaluation"},
}


class Invalid(ValueError):
    """JSON shape or cross-file contract violation."""


def require(test, message):
    if not test:
        raise Invalid(message)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def load(name):
    def no_duplicates(pairs):
        record = {}
        for key, value in pairs:
            require(key not in record, f"{name}.json has duplicate object key {key!r}")
            record[key] = value
        return record
    return json.loads(read(KNOW / (name + ".json")), object_pairs_hook=no_duplicates)


def table(name):
    with (SURVEY / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate(value, spec, path, schema):
    """Implement the small set of Draft 2020-12 keywords used in schema.json."""
    if "$ref" in spec:
        return validate(value, schema["$defs"][spec["$ref"].split("/")[-1]], path, schema)
    kinds = {"integer": int, "boolean": bool, "object": dict, "array": list, "string": str}
    require(type(value) is kinds[spec["type"]], f"{path} expected {spec['type']}")
    if "enum" in spec:
        require(value in spec["enum"], f"{path} unrecognized value {value!r}")
    if "const" in spec:
        require(value == spec["const"], f"{path} must equal {spec['const']}")
    if type(value) is int:
        require(spec["minimum"] <= value <= spec["maximum"], f"{path} out of range ({value})")
    if isinstance(value, str):
        require(re.search(spec["pattern"], value), f"{path} empty or invalid ({value!r})")
        require(value == value.strip(), f"{path} has surrounding whitespace")
    if isinstance(value, list):
        require(spec["minItems"] <= len(value) <= spec.get("maxItems", len(value)),
                f"{path} unexpected length {len(value)}")
        if spec.get("uniqueItems"):
            require(len({json.dumps(x, sort_keys=True) for x in value}) == len(value),
                    f"{path} has repeated items")
        for i, item in enumerate(value):
            validate(item, spec["items"], f"{path}[{i}]", schema)
    if isinstance(value, dict):
        required = set(spec.get("required", []))
        for trigger, needed in spec.get("dependentRequired", {}).items():
            if trigger in value:
                required.update(needed)
        require(required <= value.keys(), f"{path} missing {sorted(required - value.keys())}")
        for key, item in value.items():
            rule = spec.get("properties", {}).get(key, spec.get("additionalProperties", False))
            require(rule, f"{path} unsupported field {key!r}")
            validate(item, rule, f"{path}.{key}", schema)


def normalized(text):
    """Approximate the interface's spelling normalization, preserving symbols."""
    deaccented = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return re.sub(r"[-/\s–_]+", " ", deaccented.lower()).strip()


def wording(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def citation_keys(text):
    return {key.strip() for m in CITE.finditer(text) for key in m[1].split(",")}


def prose(text):
    """Keep displayed section text, table contents and captions, not LaTeX keys."""
    text = CITE.sub(" ", text)
    text = re.sub(r"\\(?:label|ref|eqref|pageref|url|input|includegraphics)(?:\[[^]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\href\{[^}]*\}|\\art\{[^}]*\}\{[^}]*\}|\{fig:[^}]*\}", " ", text)
    text = re.sub(r"\\begin\{(equation|align|gather)\*?\}.*?\\end\{\1\*?\}", " ", text, flags=re.S)
    text = re.sub(r"(?<!\\)\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]", " ", text, flags=re.S)
    text = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^]]*\])?", " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    return wording(text)


def manuscript():
    base = SURVEY / "manuscript"
    files = re.findall(r"\\input\{(sections/[^}]+)\}", read(base / "main.tex"))
    sections = {}
    for fname in files:
        text = re.sub(r"(?<!\\)%[^\n]*", "", read(base / (fname + ".tex")))
        labels = list(LABELS.finditer(text))
        for i, match in enumerate(labels):
            if match[1]:
                continue
            end = labels[i+1].start() if i+1 < len(labels) else len(text)
            raw = text[match.start():end]
            sections[len(sections)+1] = {
                "title":match[2], "path":fname + ".tex", "text":prose(raw),
                "citations":citation_keys(raw),
            }
    require(set(sections) == SECTIONS, "Expected 16 numbered survey sections in main.tex input order")
    return sections


def pattern(label):
    # Short capitalized abbreviations are case sensitive. This prevents NET
    # matching 'net' and ET matching 'et'. Single characters are too ambiguous.
    label = wording(label)
    if len(label.replace(" ", "")) < 2:
        return None
    strict = " " not in label and len(label) <= 4 and any(c.isupper() for c in label)
    return re.compile(r"(?<!\w)" + re.escape(label) + r"(?!\w)", 0 if strict else re.I)


def matching_sections(label, sections):
    regex = pattern(label)
    return {n for n, s in sections.items() if regex and regex.search(s["text"])}


def check_url(url):
    p = urlsplit(url)
    require(p.scheme == "https" and p.hostname and not p.username and not re.search(r"\s", url),
            f"Invalid HTTPS address {url!r}")


def unique(items, name):
    duplicates = sorted(k for k, count in Counter(items).items() if count > 1)
    require(not duplicates, f"Repeated {name} {duplicates}")


def evidence_checks(sections):
    evidence = table("literature/evidence.csv")
    papers = {p["key"]: p for p in evidence}
    require(len(papers) == len(evidence) == 155, "Expected 155 distinct survey keys")
    unique((p["doi"].lower() for p in evidence), "survey DOI")
    bib = read(SURVEY / "manuscript/references.bib")
    items = re.findall(r"^@\w+\{([^,]+),(.*?)(?=^@|\Z)", bib, re.M | re.S)
    require(len(items) == len(papers) and set(dict(items)) == set(papers),
            "BibTeX keys and evidence keys differ")
    for key, record in items:
        doi = re.search(r"\bdoi\s*=\s*\{([^}]+)\}", record, re.I)
        p = papers[key]
        require(doi and doi[1].lower().replace(r"\_", "_") == p["doi"].lower(),
                f"BibTeX and evidence DOI disagree for {key}")
        require(re.fullmatch(r"10\.\d{4,9}/\S+", p["doi"]), f"Invalid DOI format for {key}")
        check_url(p["url"])
        require(unquote(p["url"]).lower() == "https://doi.org/" + p["doi"].lower(),
                f"DOI URL mismatch for {key}")
        require(all(p[x].strip() for x in ("title", "first_author", "year", "endpoint", "limitation")),
                f"Missing evidence fields for {key}")
    cited = set.union(*(s["citations"] for s in sections.values()))
    require(cited == set(papers), f"Manuscript and evidence keys differ {sorted(cited ^ set(papers))}")
    trials, methods = table("literature/trial-links.csv"), table("literature/core-methods.csv")
    for r in trials:
        key = r["evidence_key"]
        require(key in papers and re.fullmatch("NCT[0-9]{8}", r["nct_id"]), f"Trial mapping {key}")
        require(r["registration_url"] == "https://clinicaltrials.gov/study/" + r["nct_id"],
                f"Registry URL mismatch for {key}")
        require(r["report_url"].lower() == papers[key]["url"].lower(), f"Trial DOI mismatch for {key}")
    core = {p["key"] for p in evidence if p["role"] == "core"}
    require({r["key"] for r in methods} == core and len(methods) == len(core), "Core methods key mismatch")
    tasks = table("benchmarks/tasks.csv")
    require([r["task_id"] for r in tasks] == [f"B{i}" for i in range(1, 7)], "Expected B1 through B6")
    for t in tasks:
        require(t["task_id"] in sections[11]["text"].split(), f"Missing {t['task_id']} in section 11")
    return papers, trials, methods


def knowledge_files():
    schema = load("schema")
    files = {}
    for part in PARTS:
        files[part] = load(part)
        validate(files[part], schema, part, schema)
        require(len(files[part]) == PARTS[part], f"Unexpected count in {part}.json")
        name = part + "-plates"
        files[name] = load(name)
        validate(files[name], schema["$defs"]["plates"], name, schema)
        keys = {x["id"] for x in files[part]}
        require(set(files[name]) == keys, f"Plate mismatch in {part} {set(files[name]) ^ keys}")
    for name in ("sources", "guides", "visual-questions", "teaching", "equations"):
        files[name] = load(name)
        rule = "visualQuestions" if name == "visual-questions" else name
        validate(files[name], schema["$defs"][rule], name, schema)
    return files


def constant(name, source):
    match = re.search(r"\bconst\s+" + name + r"\s*=\s*(\[[^;]+?\]|\{[^;]+?\})\s*;", source)
    require(match, f"Missing JS literal {name}")
    return ast.literal_eval(match[1])


def interface_checks(terms, eqs):
    base = read(ROOT / "source/base.js")
    visual = read(ROOT / "source/visuals.js")
    labels = constant("domains", base)
    local = constant("customLab", visual)
    domain_labs = constant("domainLabs", base)
    require(len(labels) == len(domain_labs) == 16 and len(constant("labNames", base)) == 12,
            "The domain and lab tables in base.js changed")
    lab_list = re.search(r"const labIds='([^']+)'", base)
    require(lab_list, "Missing labIds in base.js")
    primary = {k:i for i,k in enumerate(lab_list[1].split(), 1)}
    require(set(primary.values()) == LABS and set(primary) <= terms.keys(), "Unknown primary lab term")
    require(set(local) <= terms.keys() and set(local.values()) <= LABS, "Unknown custom lab route")
    require(set(domain_labs) <= LABS, "Unknown domain lab route")
    # Check static routes too. Dynamic routes are covered by the knowledge IDs.
    sources = " ".join(read(p) for p in (ROOT / "source").glob("*.js"))
    routes = set(re.findall(r"(?:\blink\(['\"]|(?:#|['\"])term/)([a-z0-9-]+)['\"]", sources))
    require(routes <= terms.keys(), f"Unknown literal term destinations {routes - terms.keys()}")
    lab_map = {k:primary.get(k, local.get(k, eqs.get(k, domain_labs[v["domain"]])))
               for k,v in terms.items()}
    require(set(lab_map.values()) == LABS, "Incomplete numerical lab map")
    return labels, lab_map, len(routes)


def hash_question(text):
    # The browser keys saved answers by this exact JavaScript hash.
    value = 71
    for ch in text:
        value = (value * 31 + ord(ch)) & 0xFFFFFFFF
    return value


def inspect(files, terms, sections, papers):
    ids = set(terms)
    require(set(t["domain"] for t in terms.values()) == set(range(16)), "Empty topic domain")
    require(set(t["tier"] for t in terms.values()) == {1,2,3}, "Empty difficulty tier")
    labels = defaultdict(list)
    inbound = Counter()
    questions = []
    plate_warnings = []
    unique((normalized(t["term"]) for t in terms.values()), "headword")
    unique((normalized(t["definition"]) for t in terms.values()), "definition")
    for key, t in terms.items():
        require(set(t["refs"]) <= papers.keys(), f"{key} unknown sources {set(t['refs']) - papers.keys()}")
        require(set(t["related"]) <= ids - {key}, f"{key} unknown or self-related term")
        require(t["section"] in sections, f"{key} unknown section")
        inbound.update(t["related"])
        for label in [t["term"], *t["aliases"]]:
            labels[normalized(label)].append(key)
        if "question" in t:
            questions.append((key, t["question"], t))
        else:
            pool = [v for k,v in terms.items() if v["domain"] == t["domain"]
                    and k != key and k not in t["related"]]
            require(len(pool) >= 2, f"{key} needs two independent distractors")
            questions.append((key, f"Which definition matches {t['term']}?", None))
    for part in PARTS:
        for key, plate in files[part + "-plates"].items():
            if any(len(s) > 25 or len(s.split()) > 4 for s in plate[:3]) or len(plate[3].split()) >= 20:
                plate_warnings.append(key)
    duplicates = {k:sorted(set(v)) for k,v in labels.items() if len(set(v)) > 1}
    within = {k:v[0] for k,v in labels.items() if len(v)>1 and len(set(v)) == 1}
    guides = files["guides"]
    require(len(guides["paths"]) == 8, "Unexpected learning path count")
    unique((g["title"] for g in guides["paths"]), "learning path title")
    guided, links = defaultdict(list), defaultdict(set)
    for i, guide in enumerate(guides["paths"], 1):
        require(set(guide["ids"]) <= ids, f"Path {i} has unknown term IDs")
        for key in guide["ids"]:
            guided[key].append(i)
    for field in ("cross","pairs"):
        seen = set()
        for row in guides[field]:
            a,b = row[0], row[2 if field=="cross" else 1]
            require({a,b} <= ids and a != b, f"Broken {field} link {a} to {b}")
            pair = tuple(sorted([a,b])) if field=="pairs" else tuple(row)
            require(pair not in seen, f"Duplicate {field} relationship {a} and {b}")
            seen.add(pair)
            links[a].add(b)
            links[b].add(a)
    for file in ("teaching","visual-questions","equations"):
        if file != "teaching":
            unique((q["id"] for q in files[file]), file + " target")
        for q in files[file]:
            key = q["id"]
            require(key in terms, f"{file} refers to missing term {key}")
            questions.append((key, q["exercise" if file=="equations" else "question"], q))
    for key, text, q in questions:
        if q:
            require(q["answer"].strip().casefold() != q["wrong"].strip().casefold(),
                    f"Indistinguishable correct and wrong answers at {key}")
    unique((normalized(q) for _,q,_ in questions), "question prompt")
    unique((hash_question(q) for _,q,_ in questions), "saved answer hash")
    require(Counter(q["lab"] for q in files["teaching"]) == Counter({i:3 for i in LABS}),
            "Each lab needs three prediction questions")
    eqs = {e["id"]:e["lab"] for e in files["equations"]}
    require(set(eqs.values()) == LABS, "Equation mappings omit a numerical lab")
    for e in files["equations"]:
        depth = 0
        for brace in re.findall(r"(?<!\\)[{}]", e["latex"]):
            depth += 1 if brace == "{" else -1
            require(depth >= 0, f"Unexpected closing brace in {e['id']}")
        require(depth == 0, f"Unbalanced braces in {e['id']}")
        unique((s[0] for s in e["symbols"]), "equation symbol in " + e["id"])
    supplemental = Counter()
    known_titles = {wording(p["title"]).casefold() for p in papers.values()}
    known_dois = {p["doi"].casefold() for p in papers.values()}
    unique((s["url"] for s in files["sources"]), "additional resource URL")
    unique((wording(s["title"]).casefold() for s in files["sources"]), "additional resource title")
    for s in files["sources"]:
        check_url(s["url"])
        require(set(s["topics"]) <= ids, f"Unknown source topic in {s['title']}")
        require(wording(s["title"]).casefold() not in known_titles, f"Repeated survey title {s['title']}")
        if urlsplit(s["url"]).hostname in {"doi.org", "dx.doi.org"}:
            doi = unquote(urlsplit(s["url"]).path.lstrip("/")).casefold()
            require(doi not in known_dois and re.fullmatch(r"10\.\d{4,9}/\S+", doi),
                    f"Invalid or duplicate supplemental DOI {doi}")
        supplemental.update(s["topics"])
    datasets = table("datasets/catalogue.csv")
    require(len(datasets) == 12, "Catalogue should contain 12 resources")
    dataset_links = {}
    for data in datasets:
        title = wording(data["dataset"]).casefold()
        linked = {k for k,t in terms.items() if t["domain"] == 15
                  and any((" "+title+" ").find(" "+wording(label).casefold()+" ") >= 0
                          for label in [t["term"], *t["aliases"]])}
        require(len(linked) == 1, f"Ambiguous or missing catalogue route {data['dataset']} {linked}")
        dataset_links[data["dataset"]] = linked.pop()
        for f in ("primary_source","additional_source","additional_source_2"):
            if data[f]:
                check_url(data[f])
    unique(dataset_links.values(), "catalogue link")
    for n, anchors in ANCHORS.items():
        for label, key in anchors.items():
            require(key in terms, f"Missing term for {label} ({key}) in section {n}")
            require(n in matching_sections(label, sections), f"Section {n} no longer contains {label!r}")
    for first, last, start, section in (("L",5,1,3),("M",4,0,6),("E",6,0,3)):
        for i in range(start,last+1):
            code = first+str(i)
            require(len(set(labels[normalized(code)])) == 1 and section in matching_sections(code, sections),
                    f"Unknown or ambiguous framework code {code}")
    domains, lab_map, static_links = interface_checks(terms, eqs)
    return dict(inbound=inbound, links=links, paths=guided, duplicates=duplicates, within=within,
                plate_warnings=plate_warnings, labs=lab_map, equations=eqs, domains=domains,
                dataset_links=dataset_links, extra=supplemental, static=static_links,
                question_count=len(questions), questions=sum("question" in x for x in terms.values()))


def join(items):
    return " ".join(str(x) for x in items)


def coverage(files, terms, sections, checks):
    """Classify literal wording separately from bibliographic or conceptual links."""
    rows = []
    matches = {}
    literal = {}
    for key, t in terms.items():
        labels = [t["term"], *t["aliases"]]
        matches[key] = [(label, matching_sections(label, sections)) for label in labels]
        literal[key] = set.union(*(found for _,found in matches[key]))
    anchors = defaultdict(list)
    for number, group in ANCHORS.items():
        for phrase, target in group.items():
            anchors[target].append((number, phrase))
    qlab = defaultdict(list)
    for q in files["teaching"]:
        qlab[q["id"]].append(q["lab"])
    vis = {q["id"] for q in files["visual-questions"]}
    for part in PARTS:
        for t in files[part]:
            key, section = t["id"], t["section"]
            source = {n:sorted(set(t["refs"]) & s["citations"]) for n,s in sections.items()}
            citation_sections = sorted(n for n, items in source.items() if items)
            direct = [label for label, found in matches[key] if section in found]
            elsewhere = [label for label, found in matches[key] if found]
            witness = (direct or elsewhere or [""])[0]
            witness_sections = sorted(next((ns for l,ns in matches[key] if l == witness), set()))
            contextual_neighbors = [k for k in t["related"] if section in literal[k]]
            if direct:
                route = "label in assigned section"
            elif elsewhere:
                route = "label in another section"
            elif any(n == section for n,_ in anchors[key]):
                route = "context via selected phrase in assigned section"
            elif source[section]:
                route = "context via citation in assigned section"
            elif contextual_neighbors:
                route = "context via related term in assigned section"
            elif anchors[key]:
                route = "context via selected phrase elsewhere"
            elif citation_sections:
                route = "context via citation elsewhere"
            else:
                raise Invalid(f"{key} lacks a named or contextual route to the manuscript")
            rows.append(dict(
                id=key, term=t["term"], collection=part, domain=t["domain"],
                domain_name=checks["domains"][t["domain"]], tier=t["tier"],
                section=section, section_title=sections[section]["title"],
                manuscript_source=sections[section]["path"], route=route,
                matched_as=("headword" if witness == t["term"] else "alias") if witness else "",
                matched_label=witness, matched_label_sections=join(witness_sections),
                all_label_sections=join(sorted(literal[key])),
                reverse_lookups=" | ".join(f"§{n} {p}" for n,p in anchors[key]),
                assigned_section_ref_keys=join(source[section]), all_ref_sections=join(citation_sections),
                ref_keys=join(t["refs"]), related_ids=join(t["related"]),
                related_labels_in_assigned_section=join(contextual_neighbors),
                incoming_term_links=checks["inbound"][key],
                guide_links=len(checks["links"][key]), learning_paths=join(checks["paths"][key]),
                supplemental_readings=checks["extra"][key], aliases=" | ".join(t["aliases"]),
                visual=t["visual"], plate=part + "-plates.json", lab=checks["labs"][key],
                inline_math=int("math" in t), equation_lab=checks["equations"].get(key, ""),
                assessment="authored" if "question" in t else "definition matching",
                visual_question=int(key in vis), prediction_questions_for_labs=join(qlab[key]),
            ))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return rows, stream.getvalue()


def report(files, terms, sections, checks, rows, papers, trials, methods):
    groups = Counter(r["route"] for r in rows)
    refs = {ref for t in terms.values() for ref in t["refs"]}
    missing_refs = sorted(set(papers) - refs)
    domains = checks["domains"]
    anchors = sum(len(a) for a in ANCHORS.values())
    intro = [
        "# NeuroAtlas evidence and terminology audit", "",
        f"The audit verified **{len(terms)} entries across {len(domains)} domains** against the 16 numbered sections "
        f"of the survey. The [entry-level crosswalk](coverage.csv) records the exact wording found or the contextual "
        "route used for every headword. Counts below describe the current local source files.", "",
        "## Where the terminology appears", "",
        "| Route into the survey | Entries |", "|---|---:|",
    ]
    for route in ("label in assigned section", "label in another section",
                  "context via selected phrase in assigned section", "context via citation in assigned section",
                  "context via related term in assigned section", "context via selected phrase elsewhere",
                  "context via citation elsewhere"):
        intro.append(f"| {route.capitalize()} | {groups[route]} |")
    intro += [
        "",
        "A label is the entry name or one of its listed aliases. The search keeps headings, table text and captions "
        "from the numbered LaTeX sections in manuscript order. It drops citation commands, link addresses, labels, "
        "displayed equations and inline mathematics. It compares contiguous whole words after normalizing Unicode, "
        "spacing and punctuation. Short capitalized abbreviations retain case. Single-character symbols are excluded. "
        "The search does not stem plurals or infer synonyms.",
        "",
        "The assigned section is an editorial reading destination. The `reverse_lookups` column lists the selected text and section mapped to each concept. A name match can refer to another sense of the "
        "same word. A contextual route means a selected phrase, cited study or related entry connects the concept to the article "
        "even when its precise name is absent. A shared citation establishes a navigable connection only. It does "
        "not establish that the paper defines the concept or supports every statement in an entry.",
        "",
        "## Domain coverage", "",
        "| Domain | Entries | Named anywhere | Context only | Authored quizzes | Equation cards |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, label in enumerate(domains):
        subset = [r for r in rows if r["domain"] == n]
        named = sum(bool(r["matched_label"]) for r in subset)
        authored = sum(r["assessment"] == "authored" for r in subset)
        equations = sum(bool(r["equation_lab"]) for r in subset)
        intro.append(f"| {label} | {len(subset)} | {named} | {len(subset)-named} | {authored} | {equations} |")
    intro += [
        "", "## Reading from the manuscript back to the glossary", "",
        f"The reverse check tests {anchors} selected phrases against the section text and checks that each destination "
        "exists. Study names sometimes lead to an explanatory concept, such as the adaptive radiotherapy entry for UNITED. "
        "The first count includes every headword with a matching label in that section, even when the glossary assigns "
        "the main explanation to a different section. An entry can therefore count in several rows.", "",
        "| Survey section | Labels found | Assigned entries | Selected text checked |",
        "|---|---:|---:|---|",
    ]
    for n, s in sections.items():
        mentioned = sum(str(n) in r["all_label_sections"].split() for r in rows)
        assigned = sum(r["section"] == n for r in rows)
        phrases = ", ".join(ANCHORS[n])
        intro.append(f"| {n}. {s['title']} | {mentioned} | {assigned} | {phrases} |")
    mismatches = sorted(k for k,n in checks["equations"].items() if checks["labs"][k] != n)
    guide = files["guides"]
    extra_ids = sorted(checks["extra"])
    intro += [
        "", "## Source and navigation checks", "",
        f"- The {len(papers)} distinct study keys in the extraction file, bibliography and main-text citations agree. "
        f"All {len(papers)} BibTeX DOI fields match the extraction file and the DOI links. "
        f"The {len(methods)} core method records and {len(trials)} trial links resolve to the evidence file. "
        f"Those links cover {len(set(t['nct_id'] for t in trials))} distinct registry numbers.",
        f"- The entries use {len(refs)} distinct survey keys in {sum(len(t['refs']) for t in terms.values())} "
        "reading links. " + ("Survey-only keys are " + ", ".join(missing_refs) + "." if missing_refs else
                             "Every survey record has at least one entry link."),
        f"- The {len(files['sources'])} additional readings link to {len(extra_ids)} distinct entries. "
        "Their normalized titles and explicit DOI links were compared with the survey records. "
        "A different URL or title can still point to the same publication.",
        f"- All {len(checks['dataset_links'])} catalogue names resolve to distinct resource entries. "
        "All six benchmark task identifiers and the 17 classification codes L1–L5, M0–M4 and E0–E6 "
        "were checked against their manuscript sections.",
        f"- {sum(checks['inbound'].values())} directed related-entry links, {len(guide['pairs'])} comparisons, "
        f"{len(guide['cross'])} named relations and {len(guide['paths'])} reading paths have valid destinations. "
        f"The tool also checks {checks['static']} term IDs in recognized literal interface routes.",
        f"- All {len(terms)} teaching plates have a matching entry and four nonempty fields. "
        f"The {len(checks['equations'])} equation cards contain symbol definitions, worked steps, a limitation and a "
        "question. The term and equation lab links " + ("differ for " + ", ".join(mismatches) + "." if mismatches
        else "agree for all equation cards."),
        f"- {checks['questions']} authored concept questions and {len(terms)-checks['questions']} definition-matching "
        f"prompts combine with {len(files['visual-questions'])} visual questions, {len(files['equations'])} equation "
        f"exercises and {len(files['teaching'])} lab predictions. All {checks['question_count']} prompts have unique "
        "progress keys. Each lab has three predictions. Each generated quiz has at least two eligible distractors.",
        "", "## Editorial review flags", "",
    ]
    duplicates, within = checks["duplicates"], checks["within"]
    if duplicates:
        intro.append("Multiple entries share the following normalized labels. Search can return more than one exact result.")
        intro.extend(f"- “{label}” appears in {', '.join(keys)}." for label, keys in sorted(duplicates.items()))
    else:
        intro.append("No normalized name or alias is shared by distinct entries.")
    if within:
        intro.extend(["", "Within-entry spelling variants reduce to the same search label for " +
                      ", ".join(sorted(set(within.values()))) + ". These variants lead to the same entry."])
    warnings = checks["plate_warnings"]
    if warnings:
        intro += ["", "The following plates exceed the editorial target of four words or 25 characters per label "
                  "or 19 words per caption. They remain structurally valid. " +
                  "Review " + ", ".join(sorted(warnings)) + "."]
    nonlocal_context = [r["id"] for r in rows if r["route"].endswith("citation elsewhere")]
    if nonlocal_context:
        intro += ["", "These entries rely on a reading cited outside their assigned section and have no local "
                  "name match for a directly related term. Review the section choice for " +
                  ", ".join(sorted(nonlocal_context)) + "."]
    intro += [
        "", "## Reproduction and limits", "",
        "Run `python3 tools/audit.py` from the encyclopedia directory to regenerate the two reports. "
        "Run `python3 tools/audit.py --check` to validate without writing and detect stale reports. "
        "The [knowledge schema](../knowledge/schema.json) describes term arrays and supporting record types. "
        "The standard-library audit enforces this schema’s keyword subset and checks links across files.",
        "",
        "This is an offline consistency check. It does not retrieve the linked articles, check current website "
        "availability, validate numerical or clinical conclusions, render equations, inspect the compiled HTML, "
        "or grade the scientific plausibility of distractors. Its selected reverse lookups cover key topics "
        "across the survey and cannot establish exhaustive coverage of every phrase or abbreviation. "
        "Independent scientific review remains necessary.",
    ]
    return "\n".join(intro) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale reports without writing them")
    args = parser.parse_args()
    sections = manuscript()
    papers, trials, methods = evidence_checks(sections)
    files = knowledge_files()
    terms = {t["id"]:t for part in PARTS for t in files[part]}
    require(len(terms) == sum(PARTS.values()), "Duplicate entry ID across or within collections")
    checks = inspect(files, terms, sections, papers)
    rows, csv_text = coverage(files, terms, sections, checks)
    summary = report(files, terms, sections, checks, rows, papers, trials, methods)
    outputs = {"coverage.csv":csv_text, "evidence-checks.md":summary}
    if args.check:
        stale = [p for p,t in outputs.items() if not (DOC/p).exists() or (DOC/p).read_bytes() != t.encode("utf-8")]
        require(not stale, "Stale documentation files " + ", ".join(stale) + ". Run tools/audit.py.")
    else:
        DOC.mkdir(exist_ok=True)
        for name, text in outputs.items():
            (DOC/name).write_bytes(text.encode("utf-8"))
    named = sum(bool(r["matched_label"]) for r in rows)
    print(f"Verified {len(terms)} entries, {len(papers)} survey records and {checks['question_count']} prompts. "
          f"{named} named matches and {len(rows)-named} contextual routes.")
    require(not checks["duplicates"], "Ambiguous search labels in documentation/evidence-checks.md")


if __name__ == "__main__":
    try:
        main()
    except (Invalid, OSError, json.JSONDecodeError, KeyError) as error:
        sys.exit(f"Audit failed — {error}")
