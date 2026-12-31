"""Render a private, standalone HTML comparison from two native_stats reports."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from .anatomy_stats import BRAINS, CUTS, DRAWS, LESIONS, _require

MODELS = {"local": "Local CA", "regional": "Regional match", "global": "Global match",
          "fk": "Fisher–Kolmogorov", "local_minus_regional": "Local CA − regional match"}
LABELS = {"expected": "Reversal", "opposite": "Opposite", "same": "Same sign", "tie": "Tie"}
CONDITIONS = {"primary": "Contralateral fill", "observed": "Observed T1"}
VOLUMES = ("native_ml", "synthetic_ml", "change_ml", "host_min_ml", "host_max_ml")


def _load(folder, method):
    """Match summaries to the complete case table. Only show known case codes."""
    doc = json.loads((folder / "summary.json").read_text())
    _require(doc["method"] == method, "Unexpected native tissue assumption")
    _require((doc["day"], doc["n_lesions"], doc["n_hosts"], doc["n_draws"]) ==
             (56, len(LESIONS), len(BRAINS), DRAWS) and doc["bootstrap"]["unit"] == "lesion",
             "Unexpected study design")
    endpoints = {(e["model"], e["cutoff"]): e for e in doc["endpoints"]}
    _require(len(endpoints) == len(doc["endpoints"]) and
             set(endpoints) == {(m, c) for m in MODELS for c in CUTS}, "Incomplete summary")
    cases = {r["case"]: r for r in doc["reversal"]["cases"]}
    _require(set(cases) == set(LESIONS) and len(cases) == len(doc["reversal"]["cases"]),
             "Unexpected lesion codes")
    groups = {key: {} for key in endpoints}
    with (folder / "paired.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            key, case = (r["model"], float(r["cutoff"])), r["case"]
            _require(key in groups and case in cases and case not in groups[key],
                     "Unknown or duplicate observation")
            native, host, change, lo, hi = values = tuple(float(r[k]) for k in VOLUMES)
            position = "below" if native < lo else "above" if native > hi else "within"
            _require(all(map(math.isfinite, values)) and lo-1e-9 <= host <= hi+1e-9
                     and abs(native-host-change) < 1e-9 and position == r["host_range_position"]
                     and cases[case]["native"] == r["native_reversal"]
                     and cases[case]["host_counts"]["expected"] == int(r["expected_hosts"]),
                     "Inconsistent paired data")
            groups[key][case] = (*values, position)
    for key, group in groups.items():
        e = endpoints[key]
        _require(set(group) == set(LESIONS) and all(
            abs(mean(row[i] for row in group.values()) - e[col]) < 1e-9
            for i, col in enumerate(VOLUMES[:3])), "Incomplete or mismatched paired data")
        for pos in ("below", "above"):
            _require(sum(row[-1] == pos for row in group.values()) == e[pos+"_hosts"],
                     "Host range count mismatch")
        _require(e["outside_hosts"] == e["below_hosts"] + e["above_hosts"],
                 "Outside count mismatch")
    return doc, endpoints, groups, cases


def _ml(x, signed=False):
    """Preserve the sign of very small contrasts when rounding."""
    _require(math.isfinite(x), "Invalid volume")
    if 0 < abs(x) < .0005:
        return format(x, "+.3g" if signed else ".3g").replace("-", "−")
    return format(x, "+.3f" if signed and x else ".3f").replace("-", "−")


def _interval(e):
    lo, hi = e["change_ci95_ml"]
    return f'{_ml(lo)} to {_ml(hi)}'


def _summary(primary, observed=None):
    rows = []
    for cut in (.2, .3):
        base = primary["local", cut]
        e = (observed or primary)["local", cut]
        if observed:
            extra = _ml(e["native_ml"] - base["native_ml"], True)
        else:
            extra = f'{int(e["outside_hosts"])}/{len(LESIONS)}'
        rows.append(f"""<tr><th scope="row">{cut:.2f}</th>
            <td>{_ml(e['native_ml'])}</td><td>{_ml(e['synthetic_ml'])}</td>
            <td><strong>{_ml(e['change_ml'], True)}</strong></td>
            <td>{_interval(e)}</td><td>{extra}</td></tr>""")
    title = "Observed T1" if observed else "Native"
    final = "Shift vs fill" if observed else "Outside range"
    return f"""<div class="scroll" tabindex="0" role="region" aria-label="{title} volume comparison">
    <table class="results"><thead><tr><th>Cutoff</th><th>{title}</th>
    <th>Host mean</th><th>Difference</th><th>95% interval</th><th>{final}</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>"""


def _plot(condition, key, e, group):
    """Plot each lesion relative to its own host mean, on a shared symmetric scale."""
    model, cut = key
    scale = max(max(abs(change), host-lo, hi-host) for _, host, change, lo, hi, _ in group.values())
    # Round up to two significant digits, including a nonzero span for exact equality.
    step = 10 ** (math.floor(math.log10(scale))-1) if scale else .001
    limit = max(.001, math.ceil(scale/step)*step)
    axis = f"{limit:.6f}".rstrip("0").rstrip(".")
    rows = []
    for case in LESIONS:
        native, host, change, lo, hi, pos = group[case]
        left, width, dot = 50+50*(lo-host)/limit, 50*(hi-lo)/limit, 50+50*change/limit
        rows.append(f"""<tr><th scope="row">{case}</th>
        <td class="plot" aria-hidden="true"><div class="track">
          <i class="range" style="left:{left:.4f}%;width:{width:.4f}%"></i>
          <i class="mean"></i><i class="dot" style="left:{dot:.4f}%"></i></div></td>
        <td>{_ml(native)}</td><td>{_ml(host)}</td><td><strong>{_ml(change, True)}</strong></td>
        <td class="bounds">{_ml(lo)} to {_ml(hi)}</td><td class="position">{pos}</td></tr>""")
    hidden = "" if (condition, model, cut) == ("primary", "local", .2) else "hidden"
    return f"""<figure id="{condition}-{model}-{cut:.2f}" {hidden}>
    <figcaption><b>{MODELS[model]} at {cut:.2f} · {CONDITIONS[condition]}</b>
    <span>Mean difference <strong>{_ml(e['change_ml'], True)} mL</strong>
    (95% interval {_interval(e)} mL)</span>
    <span>{int(e['below_hosts'])} below and {int(e['above_hosts'])} above the host range</span>
    </figcaption>
    <table class="pairs"><thead><tr><th>Lesion</th><th class="plot">
      <div class="axis"><span>−{axis}</span><span>0 mL</span><span>+{axis}</span></div></th>
    <th>Native</th><th>Host mean</th><th>Difference</th>
    <th class="bounds">Host min to max</th><th class="position">Native position</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></figure>"""


def _reversals(primary, observed, cases, sensitivity):
    n, h = len(LESIONS), len(BRAINS)
    rows = []
    for name, counts, total in (
        ("Native · fill", primary["native_counts"], n),
        ("Synthetic placements", primary["placement_counts"], n*h),
        ("Synthetic means", primary["synthetic_mean_counts"], n),
        ("Native · observed T1", observed["native_counts"], n),
    ):
        _require(sum(counts[k] for k in LABELS) == total, "Reversal count mismatch")
        cells = "".join(f"<td>{int(counts[k])}/{total}</td>" for k in LABELS)
        rows.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
    details = []
    for case in LESIONS:
        item = cases[case]
        details.append(f"""<tr><th scope="row">{case}</th><td>{LABELS[item['native']]}</td>
        <td>{LABELS[sensitivity[case]['native']]}</td><td>{LABELS[item['synthetic_mean']]}</td>
        <td>{int(item['host_counts']['expected'])}/{h}</td></tr>""")
    return f"""<div class="scroll" tabindex="0" role="region" aria-label="Reversal counts">
    <table class="counts"><thead><tr><th>Comparison</th>
    {''.join(f'<th>{v}</th>' for v in LABELS.values())}</tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <details><summary>Reversal by lesion</summary>
    <div class="scroll" tabindex="0" role="region" aria-label="Reversal by lesion">
    <table><thead><tr><th>Lesion</th><th>Native · fill</th><th>Observed T1</th>
    <th>Host mean</th><th>Hosts with reversal</th></tr></thead>
    <tbody>{''.join(details)}</tbody></table></div></details>"""


def _select(name, title, choices, default):
    options = "".join(f'<option value="{key}" {"selected" if key == default else ""}>{text}</option>'
                      for key, text in choices.items())
    return f'<label>{title}<select id="{name}">{options}</select></label>'


def _trajectory(doc):
    if "trajectory" not in doc:
        return ""
    series = [r for r in doc["trajectory"] if r["model"] == "local"]
    _require([r["day"] for r in series] == [0,7,14,28,56] and all(
        r["cutoff"] == .2 and abs(r["native_ml"]-r["synthetic_ml"]-r["change_ml"]) < 1e-9
        for r in series), "Inconsistent local time course")
    rows = "".join(f'<tr><th>{r["day"]}</th><td>{_ml(r["native_ml"])}</td>'
                   f'<td>{_ml(r["synthetic_ml"])}</td><td><strong>{_ml(r["change_ml"], True)}</strong></td></tr>'
                   for r in series)
    return f"""<section><h2>When do the volumes diverge?</h2>
    <p>Mean local CA volume in mL at a density cutoff of 0.20, using the primary tissue estimate.
    Differences use unrounded measurements. At day zero, the brain boundary can trim the
    low-density edge of the starting field.</p>
    <div class="scroll"><table><thead><tr><th>Day</th><th>Native</th>
    <th>Host mean</th><th>Difference</th></tr></thead><tbody>{rows}</tbody></table></div></section>"""


def render(report, sensitivity):
    doc, primary, pairs, cases = _load(report, "native")
    check, observed, alternate, raw_cases = _load(sensitivity, "observed")
    _require(doc["bootstrap"] == check["bootstrap"] and all(
        pairs[key][case][i] == alternate[key][case][i]
        for key in pairs for case in LESIONS for i in (1, 3, 4)),
        "Different synthetic reference or bootstrap")
    n, h = len(LESIONS), len(BRAINS)
    plots = "".join(_plot(condition, key, summary[key], group)
                    for condition, summary, groups in (("primary", primary, pairs),
                                                       ("observed", observed, alternate))
                    for key, group in groups.items())
    cuts = {f"{c:.2f}": f"{c:.2f}" for c in CUTS}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Native and synthetic brain anatomy · Day 56</title><style>{STYLE}</style></head>
<body><main>
<header><h1>Glioma growth in native and synthetic brains</h1>
<p>56-day simulations · {n} BraTS lesions in their original anatomy and {n*h} matched synthetic placements</p>
<small>Private research results · Keep this file local</small></header>
<section><h2>Local cellular automaton (CA) at day 56</h2>
<p>We estimated tissue under the lesion from the opposite side of the brain where possible.
The table gives mean simulated volumes in mL. Each difference is
<strong>native minus synthetic</strong>, averaged over {n} matched lesions.</p>
{_summary(primary)}
<p class="note">“Outside range” counts native results below the minimum or above the maximum
of the same lesion’s {h} synthetic hosts. The 95% interval applies to the mean difference.</p></section>
<section><h2>Matched lesions</h2>
<p>Each row centers on that lesion’s synthetic mean. The scale in mL updates with the selection.</p>
<div class="controls" id="controls" hidden>
{_select("model", "Model or contrast", MODELS, "local")}
{_select("cut", "Density cutoff", cuts, "0.20")}
{_select("condition", "Native tissue assumption", CONDITIONS, "primary")}
</div>
<noscript>Enable JavaScript to switch the model, density cutoff or tissue assumption.</noscript>
<div class="legend"><span><i class="dot"></i>Native</span>
<span><i class="mean"></i>Host mean</span><span><i class="range"></i>Host range</span></div>
<div id="plots" aria-live="polite" aria-atomic="false">{plots}</div></section>
{_trajectory(doc)}
<section class="reversals"><h2>Does the model ordering reverse?</h2>
<p>A reversal means that local CA minus regional match is <b>negative at 0.20</b> and
<b>positive at 0.30</b>. The opposite direction counts separately. Exact equality at
either cutoff counts as a tie. Classification uses unrounded draw means.</p>
{_reversals(doc['reversal'], check['reversal'], cases, raw_cases)}
<p class="note">The {n*h} placements count each lesion–host pair. Synthetic means classify each
lesion once after averaging across its {h} hosts. Placements share lesions and hosts.</p></section>
<section class="sensitivity"><h2>Sensitivity to the T1 signal</h2>
<p>For the same {n} native scans, the second run uses observed T1 signal under the whole
lesion to estimate diffusion. The primary run uses mirrored tissue where available and a
median fallback elsewhere. The table shows local CA volumes in mL. The last column subtracts
the filled native result from the observed T1 result.</p>
{_summary(primary, observed)}</section>
<footer><h2>How to interpret these results</h2>
<p>For each simulation, count tissue voxels at or above the cutoff and convert to mL.
Average {DRAWS} paired draws per placement, then average the synthetic placements for each
lesion. Fisher–Kolmogorov is deterministic. The global and regional controls shuffle CA
histories and match mean rates across the brain or within baseline regions.</p>
<p>The 95% percentile intervals use {int(doc['bootstrap']['replicates']):,} bootstrap samples of the
{n} matched lesions with replacement. They condition on these hosts and draws.</p>
<p>Lesion position, the alignment of the 4 mm CA lattice and the tissue support can vary
between native and synthetic anatomy. These differences prevent attributing a change to
anatomy alone. T1 brightness is a diffusion proxy. No follow-up scans were used, so this
comparison cannot establish clinical or predictive accuracy.</p></footer>
</main><script>{SCRIPT}</script></body></html>"""


SCRIPT = """
const controls = document.getElementById('controls');
const plots = document.querySelectorAll('#plots figure');
function update() {
  const id = ['condition', 'model', 'cut'].map(k => document.getElementById(k).value).join('-');
  for (const plot of plots) plot.hidden = plot.id !== id;
}
controls.addEventListener('change', update);
controls.hidden = false;
update();
"""


STYLE = """
:root{color-scheme:dark;--bg:#091421;--ink:#f0f6fa;--muted:#aac1d2;--line:#2b4255;
      --fill:#112538;--native:#56e0c8;--host:#c5a5ff;--gold:#ffc165}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;color:var(--ink);background:var(--bg);font:1rem/1.55 system-ui,sans-serif;
     font-variant-numeric:tabular-nums}
::selection{background:var(--native);color:var(--bg)}
main{max-width:76rem;margin:auto;padding:1.75rem 2rem 4rem}
header{display:grid;grid-template-columns:1fr auto;align-items:end;gap:.8rem 2rem;
       padding-bottom:1.25rem;border-bottom:2px solid var(--native)}
h1,h2{margin:0;line-height:1.16;letter-spacing:-.03em;text-wrap:balance;font-weight:625}
h1{grid-column:1/-1;font-size:2.65rem}
h2{font-size:1.65rem;margin-bottom:.6rem}
small{color:var(--gold);font-size:.875rem}
p{max-width:75ch;color:var(--muted);margin:0 0 1rem}
header p,.note{margin:0}
b{color:var(--ink);font-weight:600}
strong,.counts td:nth-child(2){color:var(--native);font-weight:650}
section,footer{margin-top:2rem}
footer{padding-top:2rem;border-top:1px solid var(--line)}
.note{margin-top:.7rem;font-size:.925rem;max-width:94ch}
.scroll{overflow:auto;scrollbar-color:var(--muted) var(--fill)}
table{font-size:.925rem;width:100%;border-collapse:collapse;white-space:nowrap;line-height:1.35}
th,td{text-align:right;padding:.65rem .6rem;border-bottom:1px solid var(--line)}
th{font-weight:600}
th:first-child{text-align:left}
thead{color:var(--muted);font-size:.84rem;background:var(--fill)}
tbody tr:hover{background:var(--fill)}
.results td,.results tbody th{font-size:1.1rem;padding-block:.85rem}
.results td:nth-child(2){font-weight:600}
.controls,.legend,figcaption{display:flex;flex-wrap:wrap;gap:.75rem 1.5rem}
.controls{margin:.75rem 0 1rem}
label,figcaption,.legend{color:var(--muted);font-size:.9rem}
select{display:block;color:var(--ink);background:var(--fill);font:inherit;
       border:1px solid #547186;border-radius:.35rem;padding:.5rem .85rem;
       margin-top:.3rem;min-height:2.75rem;min-width:9rem;cursor:pointer}
select:hover{border-color:var(--native)}
:focus-visible{outline:2px solid var(--gold);outline-offset:3px}
summary{cursor:pointer;color:var(--native);padding:.8rem .6rem;width:fit-content}
summary:hover{text-decoration:underline;text-underline-offset:.25em}
figure{margin:.65rem 0 0}
figcaption{padding-bottom:.8rem;gap:.25rem 1.25rem}
.legend span{display:inline-flex;align-items:center;gap:.5rem}
.legend i{display:inline-block}
.dot{width:12px;height:12px;background:var(--native);border-radius:50%;
     border:2px solid var(--bg)}
.mean{width:3px;height:19px;background:var(--host)}
.range{height:5px;width:2rem;background:#809cb5;min-width:1px}
.plot{width:36%;padding-inline:1rem}
.axis{display:flex;justify-content:space-between;font-size:.8rem}
.track{height:1.25rem;position:relative;background:linear-gradient(var(--line),var(--line))
       center/100% 1px no-repeat}
.track i{position:absolute;top:50%;transform:translateY(-50%)}
.track .mean{left:50%;transform:translate(-50%,-50%)}
.track .dot{transform:translate(-50%,-50%)}
.position{color:var(--muted)}
@media(max-width:62rem){
  header{grid-template-columns:1fr}
  main{padding:1.75rem 1.25rem 3rem}
  h1{font-size:2.1rem}
  .pairs,.pairs tbody,.pairs thead{display:block}
  .pairs tr{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;
            border-bottom:1px solid var(--line);align-items:center;padding:.3rem 0}
  .pairs :is(th,td){border:0;padding:.22rem}
  .pairs .plot{grid-area:2/1/3/5;width:auto;margin-inline:.6rem}
  .pairs tbody .bounds{grid-area:3/1/4/4;text-align:left;color:var(--muted)}
  .pairs tbody .bounds::before{content:'Host range  '}
  .pairs thead :is(.bounds,.position){display:none}
  .pairs tbody :is(.bounds,.position){font-size:.82rem}
}
@media(max-width:42rem){
  main{padding:1.5rem 1rem}
  h1{font-size:1.9rem}
  h2{font-size:1.4rem}
  section,footer{margin-top:2rem}
  .controls{display:grid;grid-template-columns:1fr auto;gap:.65rem}
  .controls label:first-child{grid-column:1/-1}
  .controls label:last-child{grid-area:2/1}
  select{width:100%;min-width:0;font-size:1rem;padding:.4rem}
  .legend{gap:.65rem;font-size:.8rem}
  .pairs{font-size:.84rem}
  .pairs thead{font-size:.76rem}
  .results,.results tbody,.results thead{display:block}
  .results tr{display:grid;grid-template-columns:repeat(4,1fr);align-items:center;
              border-bottom:1px solid var(--line);padding:.55rem .15rem;gap:.15rem}
  .results :is(th,td),.results tbody th{font-size:.86rem;padding:.1rem;border:0}
  .results thead :is(th,td){font-size:.75rem;white-space:normal}
  .results thead :nth-child(n+5){display:none}
  .results td:nth-child(n+5){grid-column:1/-1;color:var(--muted);text-align:left;font-size:.82rem}
  .results td:nth-child(5)::before{content:'95% interval  '}
  .results td:last-child::before{content:'Outside range  '}
  .sensitivity .results td:last-child::before{content:'Shift vs fill  '}
  .reversals :is(table,thead,tbody){display:block}
  .reversals tr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
  .reversals :is(th,td){padding:.35rem .1rem;text-align:center;font-size:.81rem;white-space:normal}
  .reversals thead th:first-child{display:none}
  .reversals tbody th{grid-column:1/-1;border:0;text-align:left;padding:.6rem .15rem 0}
}
@media print{
  :root{color-scheme:light;--bg:white;--ink:#162131;--line:#bdcdd5;--muted:#384e60;
        --fill:#eef3f6;--native:#006457;--host:#785189;--gold:#723c18}
  main{padding:0}
  body{print-color-adjust:exact}
  .controls,summary{display:none}
  table,tr,figcaption{break-inside:avoid}
  h2{break-after:avoid}
  .scroll{overflow:visible}
}
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "sensitivity", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    _require(args.out.suffix.lower() == ".html", "Expected an HTML destination")
    page = render(args.report, args.sensitivity)
    args.out.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=args.out.parent, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(page)
            stream.close()
            tmp.replace(args.out)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
