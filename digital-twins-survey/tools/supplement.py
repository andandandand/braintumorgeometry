"""Generate manuscript/supplementary.tex from the archived review, optionally compile with --pdf.

The section assignments and short data descriptions are editorial. Identifiers, citation
links, sample descriptions, study results, search strings and counts come from the CSVs.
The generated TeX is self-contained and can also be compiled directly with pdfLaTeX.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / 'manuscript'
LIT = ROOT / 'literature'
TEX = MS / 'supplementary.tex'

# One topic per page. Each key must appear once and agree with the extracted role.
TOPICS = [
    ('core', 'Anatomy, initial conditions and inverse estimation',
     'compClatz compMass compSparse compLMI compPINN sJoint sAtlas sBayes sRegular sNoise'),
    ('core', 'Kinetics, infiltration and cellular composition',
     'sReduce sIdent sBoundary sContour sBirth sClones molBaldock molIHC molMetz sFiber'),
    ('core', 'Longitudinal growth and patterns of progression',
     'compLGG compGeneration compRNL compField compRange rKon sTrack sHybrid sRobust compDays'),
    ('core', 'Radiation response and spatial targeting',
     'compAssim compMid compADC compRockne molHypoxia sRegrow compLipkova compGliODIL compPredict sAdaptive'),
    ('core', 'Treatment schedules, resection and planning',
     'compRibba compIMRT compAdjoint compInvasionSurg compChemo rHE molMazzocco sVirtual sResistance'),
    ('enabling', 'Cell movement, state transitions and resistance',
     'compSwanson compKansal compTektonidis compGevertz compSwitch compHypoxia sMicro sDormant molRepair molTransitions'),
    ('enabling', 'Numerical solvers, calibration and image synthesis',
     'compSibia compFEM compNeural compPrior compSoftware rMS rTumorFlow sLikelihood sSelect sPoro'),
    ('enabling', 'Geometry and localized tissue measurements',
     'compHistology rMen rSurface rBiopsy molGaw sTissue sTexture sMeso sVessel sSite'),
    ('enabling', 'Intratumoral heterogeneity and molecular maps',
     'molHuRegional molHuUQ molCurtin molSupra molGill molIvy molLayers molHuOmics molStates molDrivers'),
    ('enabling', 'Biomarkers and changes during treatment',
     'molIDH molKim molVarn molTrajectories molFlux molTelomerase molBelbadaoui molSpectra sCimple sBev'),
    ('enabling', 'Preclinical forecasts and treatment optimization',
     'compRisk compAkbari compLeder compQ sC6 sAdjoint sPET sVascular sFraction sLimits'),
    ('contextual', 'Clinical trials and therapeutic effects',
     'compDean compSpectro compUnited compStupp compDense compConcurrent molHegi molPCV molINDIGO molPD'),
    ('contextual', 'Disease definitions, populations and surveillance',
     'rWHO rClinical molCDKN molTERT compSurgery compMeningioma compDMG compMets sNesting sInterval'),
    ('contextual', 'Acquisition, response criteria and imaging collections',
     'rBRATS rPenn rUCSF rPost rLumi rRHUH rMU rBTIP rRANO'),
    ('contextual', 'Mathematical foundations and prior syntheses',
     'rSingh rNASEM sOverview sIntegrated expWave rRaue rKO rEvensen rDeep'),
    ('contextual', 'Evaluation, clinical decisions and reporting',
     'rScore rUtility rTarget rMetrics rTripod rDecide rClaim sFuture'),
]

# Compact descriptions preserve differing study and patient denominators.
DATA = {
 'BraTS 2021': ('2,040 segmentation cases', 'Preoperative MRI and compartment masks', 'Segmentation and MGMT inference', '1,251 segmentation and 585 MGMT training cases. Reconcile IDs across tasks and source archives.'),
 'UCSF-PDGM': ('495 people, 501 studies', 'Mostly preoperative MRI with pathology', 'Baseline phenotype and genotype', 'Six extra study IDs represent follow-up. Apply the archive correction before splitting.'),
 'UPenn-GBM': ('630 people, 41 paired', '611 baseline and 60 follow-up exams', 'Baseline biology and selected recurrence pairs', '19 follow-up cases lack baseline imaging. Molecular coverage varies. Check BraTS and FeTS overlap.'),
 'LUMIERE': ('91 people, 638 dates', 'Serial MRI with selected RANO ratings', 'Time-ordered response assessment', 'Unequal intervals and incomplete assays. PREDICT-GBM reuses 61 participants.'),
 'UCSF-ALPTDG': ('298 people, 596 exams', 'Two post-treatment visits with clinical histories', 'Change estimation and one-step prediction', 'After updating at visit two no independent third scan remains. Preserve the 248/50 split.'),
 'RHUH-GBM': ('40 people, three visits each', 'Preoperative, early postoperative and recurrence MRI', 'Location of recurrence after extensive resection', 'Follow-up is triggered by recurrence. All 40 participants enter PREDICT-GBM.'),
 'CFB-GBM v4': ('264 people, 194 dose files', 'Contrast T1 counts of 264, 163 and 118 at three visits', 'Response under recorded radiotherapy', 'Deceased off-trial patients only. Verify dose and scan intersections and version 4 folder IDs.'),
 'MU-Glioma-Post': ('203 people, 594 or 596 exams', 'One to six postoperative visits with treatment data', 'Irregularly sampled change and segmentation', 'The article reports 594 exams and the archive summary 596. Reconcile the manifest before use.'),
 'PREDICT-GBM': ('243 evaluated', '142 TUM, 40 RHUH and 61 LUMIERE participants', 'Matched-volume recurrence coverage', 'The repository card describes 253 derived cases. The paper evaluates 243. Targets are geometric.'),
 'GLASS, Varn et al. analysis': ('304 adults after quality control', '168 RNA pairs, 256 DNA pairs and 115 with both longitudinally', 'Molecular evolution at recurrence', 'Repeat surgery selects cases. Molecular counts cannot establish how many have matched serial MRI.'),
 'UCSD-PTGBM': ('178 people, 243 exams', 'Postoperative MRI, molecular and treatment fields', 'Recurrence versus treatment effect', 'Enriched for tissue confirmation. 42 people belong to the BraTS-GLI 2024 test component.'),
 'Ivy Glioblastoma Atlas Project': ('39 imaged, 41 in molecular atlas', '390 imaging studies and regional tissue assays', 'Anatomical compartment priors', 'Verify the person and tissue intersection. MRI and microscopic regions require spatial registration.'),
}


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def tex(text):
    """Escape literal editorial copy and data while preserving accents."""
    chars = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '$': r'\$',
             '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
             '^': r'\textasciicircum{}', '\\': r'\textbackslash{}',
             '−': '$-$', '‐': '-', '–': '--', '’': "'"}
    return ''.join(chars.get(c, c) for c in str(text))


def link(url, label):
    if not url.startswith('https://') or any(c in url for c in '{}\\%#'):
        raise ValueError(f'Check link encoding: {url}')
    return r'\href{' + url + '}{' + tex(label) + '}'


def command(name, *args):
    return '\\' + name + ''.join('{' + a + '}' for a in args)


PREAMBLE = r"""% Generated by tools/supplement.py from the saved evidence, catalogue and search records.
% Compile this standalone source twice with pdflatex.
\documentclass[10pt,a4paper,landscape]{article}
\usepackage[T1]{fontenc}
\usepackage[a4paper,landscape,left=16mm,right=16mm,top=18mm,bottom=16mm,headheight=12pt,headsep=6mm,footskip=9mm]{geometry}
\usepackage{newtxtext}
\usepackage{inconsolata}
\usepackage{xcolor,microtype,fancyhdr}
\definecolor{ink}{HTML}{12304A}
\definecolor{sea}{HTML}{006B70}
\definecolor{mute}{HTML}{475B69}
\definecolor{rulegray}{HTML}{B8C6CD}
\usepackage[colorlinks=true,urlcolor=sea,linkcolor=sea,bookmarksopen=true]{hyperref}
\hypersetup{pdftitle={@TITLE@},pdfsubject={Supplementary material. Search register, evidence tables and dataset catalogue.}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\sffamily\small\color{ink}Predictive digital twins of brain tumors\hspace{1em}\textbar\hspace{1em}Supplementary material}
\fancyhead[R]{\sffamily\small\color{sea}Medical Image Analysis\hspace{1em}/\hspace{1em}30 December 2026}
\fancyfoot[L]{\sffamily\small\color{mute}\hyperlink{search}{Search register}\quad/\quad\hyperlink{guide}{Evidence index}\quad/\quad\hyperlink{data}{Dataset catalogue}}
\fancyfoot[R]{\sffamily\small\color{ink}S\thepage\quad/\quad @PAGES@}
\renewcommand{\headrulewidth}{0.3pt}
\setlength{\emergencystretch}{1.2em}
\newcommand{\Page}[2]{\clearpage\pdfbookmark[1]{#2}{mark#1}\hypertarget{#1}{}}
\newcommand{\Kicker}[1]{{\sffamily\bfseries\color{sea}\fontsize{9.5}{11}\selectfont #1\par}\vspace{2.1mm}}
\newcommand{\Heading}[1]{{\bfseries\color{ink}\fontsize{19}{21}\selectfont #1\par}\vspace{2.6mm}}
\newcommand{\Note}[1]{{\color{mute}\fontsize{10.2}{12}\selectfont #1\par}}
\newcommand{\Column}[2]{\vtop{\hsize=#1\linewidth\relax\raggedright\strut#2\strut\par}}
\newcommand{\Five}[5]{\nointerlineskip\hbox to\linewidth{\Column{.158}{#1}\hfil\Column{.170}{#2}\hfil\Column{.170}{#3}\hfil\Column{.240}{#4}\hfil\Column{.212}{#5}}}
\newcommand{\Rule}{{\color{rulegray}\hrule height .35pt}}
\newcommand{\InkRule}{{\color{ink}\hrule height .65pt}}
\newcommand{\Head}[5]{\vspace{2mm}\InkRule\vskip 4pt{\sffamily\bfseries\color{ink}\Five{#1}{#2}{#3}{#4}{#5}}\vskip 3pt\InkRule}
\newcommand{\Row}[5]{\vskip 3pt plus 1fill\Five{#1}{#2}{#3}{#4}{#5}\vskip 3pt plus 1fill\Rule}
\newcommand{\Study}[3]{{\bfseries\color{ink}#1}\par{\sffamily\fontsize{9}{10.3}\selectfont #2\par\color{mute}#3}}
\newcommand{\Query}[4]{\vskip 2.8pt plus 1fill\nointerlineskip\hbox to\linewidth{\Column{.121}{\sffamily\bfseries\color{ink}#1}\hfil\Column{.746}{\ttfamily\fontsize{9.4}{10.5}\selectfont\hyphenpenalty=10000\exhyphenpenalty=10000 #2}\hfil\Column{.044}{#3}\hfil\Column{.055}{#4}}\vskip 2.8pt plus 1fill\Rule}
\newcommand{\Index}[3]{\noindent\hyperlink{#1}{{\sffamily\bfseries #2}\hspace{7pt}#3}\par\vspace{1.8mm}}
\newcommand{\Subhead}[1]{{\sffamily\bfseries\color{ink}\fontsize{11}{12}\selectfont #1\par}\vspace{1.3mm}}
\begin{document}
\color{ink}
"""


def generate():
    queries = read(LIT/'screening'/'queries.csv')
    retrieved = read(LIT/'screening'/'retrieved.csv')
    ledger = read(LIT/'screening'/'decisions.csv')
    evidence = read(LIT/'evidence.csv')
    catalogue = read(ROOT/'datasets'/'catalogue.csv')
    items = {r['key']: r for r in evidence}
    names = {r['dataset']:r for r in catalogue}
    keys = [k for _,_,text in TOPICS for k in text.split()]
    if Counter(keys) != Counter(r['key'] for r in evidence) or len(items) != len(evidence):
        raise ValueError('Update page groups to cover each current evidence key exactly once.')
    if set(DATA) != set(names) or len(DATA) != len(catalogue):
        raise ValueError('Reconcile compact entries with the current catalogue.')
    if len(ledger) != len(retrieved) or any(
        any(entry[k] != r[k] for k in r) for entry,r in zip(ledger,retrieved)
    ):
        raise ValueError('Screening ledger must preserve the order and contents of the search export.')
    counts = Counter('repeat' if a['disposition'].startswith('Repeat') else a['disposition'] for a in ledger)
    unique = len(ledger)-counts['repeat']
    matched = counts['Extracted']
    extra = sum(r['search_rows']=='targeted' for r in evidence)
    outside = counts['Outside selected modeling or observation tasks']
    adjacent = counts['Adjacent literature, not selected for focal synthesis']
    if matched + extra != len(evidence) or matched + outside + adjacent != unique:
        raise ValueError('Review the screening dispositions before regenerating S2.')
    for q in queries:
        ranks = [int(r['rank']) for r in retrieved if (r['index'],r['group']) == (q['index'],q['group'])]
        if sorted(ranks) != list(range(1,int(q['sampled'])+1)) or q['warnings']:
            raise ValueError('Check incomplete ranks or warnings for ' + q['group'])
    totals = Counter(r['index'] for r in retrieved)
    roles = Counter(r['role'] for r in evidence)
    title = re.search(r'\\title\{(.*)\}', (MS/'main.tex').read_text(encoding='utf-8'))[1]
    out = [PREAMBLE.replace('@TITLE@',tex(title)).replace('@PAGES@',str(len(TOPICS)+3))]
    emit = out.append
    emit(r'\Page{search}{Search register}')
    emit(r'\Kicker{S1\quad SEARCH REGISTER}')
    emit(command('Heading',tex(title).replace(': ',r':\\ ')))
    emit(command('Note',f"Search date, 30 December 2026. PubMed returned results by relevance with a cap of 30 per query. OpenAlex supplied up to 25 per request in returned order. "
                       f"The last two requests trace citations around {link(items['rSingh']['url'],'Singh et al.')} Counts are per request and can overlap."))
    emit(r'\vskip 3mm\InkRule\vskip 3pt{\sffamily\bfseries\nointerlineskip\hbox to\linewidth{\Column{.121}{Source and topic}\hfil\Column{.746}{Exact PubMed expression or OpenAlex request parameters}\hfil\Column{.044}{Hits}\hfil\Column{.055}{Retained}}}\vskip 3pt\InkRule')
    for q in queries:
        emit(command('Query',tex(q['index'])+r'\par\mdseries '+tex(q['group']),tex(q['query']),f"{int(q['hits']):,}",q['sampled']))
    emit(r'\vskip 2.5mm')
    emit(command('Note',r"OpenAlex requests also set \texttt{per\_page=25} and \texttt{select=id,doi,title}. "
                        f"The export preserves {totals['PubMed']} PubMed and {totals['OpenAlex']} OpenAlex rows. "
                        r"Result ranks and decisions are in \texttt{literature/screening/decisions.csv}."))
    emit(r'\Page{guide}{Evidence index and interpretation}')
    emit(r'\Kicker{S2\quad EVIDENCE INDEX}')
    emit(command('Heading',f"{len(items)} sources grouped by the question each addresses"))
    emit(command('Note',f"The {len(ledger)} sampled records included {counts['repeat']} repeats. Of {unique} distinct records, {matched} entered the synthesis, {outside} were outside the selected tasks and {adjacent} were adjacent to the questions. "
                        f"Targeted searches and citation tracing supplied {extra} additional sources."))
    emit(r'\vskip 4mm\InkRule\vskip 3.5mm')
    emit(r'\noindent\begin{minipage}[t]{.491\linewidth}\raggedright')
    previous = None
    for i,(role,theme,_) in enumerate(TOPICS,3):
        if role != previous:
            if previous:
                emit(r'\vspace{1.8mm}')
            emit(command('Subhead',f'{role.capitalize()} sources '+r'\enspace\textnormal{('+str(roles[role])+')}' ))
            previous = role
        emit(command('Index',f't{i}',f'S{i:02}',tex(theme)))
    emit(r'\end{minipage}\hfill\begin{minipage}[t]{.469\linewidth}\raggedright\fontsize{10.6}{13.5}\selectfont')
    emit(r"""\Subhead{Reading the study tables}
Each work appears once. Select the key below a name to open the source. The same key identifies the complete record in \texttt{literature/evidence.csv}, including study design, inputs, byline and links to the sampled records. Rows are ordered by year within each topic. An en dash marks a dimension that was inapplicable or could not be established.
\par\vspace{2.8mm}
\Subhead{Patient-specific capability \textnormal{(L)}}
L1 identifies personalized anatomy, L2 a personalized simulation, L3 a model updated from a later observation, L4 a test against an unseen future observation and L5 a clinically evaluated comparison of treatments informed by individual trajectories. A higher code for one task does not imply that every earlier task was tested.
\par\vspace{2.8mm}
\Subhead{Molecular role \textnormal{(M)}}
M0 denotes annotation, M1 stratification, M2 conditioning of model parameters, M3 regional molecular modeling and M4 change in molecular or cellular states. A biological study can inform a process without testing a corresponding imaging model.
\par\vspace{2.8mm}
\Subhead{Evaluation design \textnormal{(E)}}
E0 denotes theory, E1 simulation, E2 preclinical evaluation, E3 retrospective analysis, E4 temporal or external testing, E5 prospective observation and E6 an intervention. Prospective sampling can precede retrospective analysis. A trial can evaluate a common regimen without comparing individualized policies.
\par\vspace{2.8mm}
\Subhead{Limits of selection}
The search was bounded and purposive. Rankings and indexing can change. There was no registration or independent duplicate screening. Some extractions rely on abstracts. Counts describe selected works and cannot estimate prevalence, independent cohorts or pooled effects.
\end{minipage}
\vfill
\Rule\vskip 2mm
\Note{The final page links to the dataset sources. Separate counts of patients, exams and specimens preserve the unit of analysis reported by each study.}""")
    for i,(role,theme,group) in enumerate(TOPICS,3):
        entries = sorted((items[key] for key in group.split()),key=lambda r:(r['year'],r['first_author'].casefold(),r['key']))
        emit(command('Page',f't{i}',tex(theme)))
        emit(command('Kicker',rf'S{i}\quad {role.upper()} SOURCES\qquad {len(entries)} WORKS'))
        emit(command('Heading',tex(theme)))
        emit(r'\Head{Study and codes}{Sample or setting}{Endpoint or question}{Finding or contribution}{Limit on interpretation}')
        for r in entries:
            if r['role'] != role:
                raise ValueError('Check editorial grouping for ' + r['key'])
            author = r['first_author']
            if author.isupper():
                author = author.title()
            if r['key']=='rNASEM':
                author = 'National Academies'
            tags = [r['capability'], r['molecular'], r['design_code']]
            if tags[0] != 'NA':
                tags[0] = 'L' + tags[0]
            codes = r'\enspace/\enspace '.join('--' if s=='NA' else tex(s) for s in tags)
            key = link(r['url'],r['key'])
            if 'preprint' in r['venue'].lower():
                key+=r' \textit{(preprint)}'
            head = command('Study',tex(author)+' ('+r['year']+')',key,codes)
            fields = [tex(r[k][:1].upper()+r[k][1:]) for k in ('cohort','endpoint','finding','limitation')]
            emit(command('Row',head,*fields))
    emit(r'\Page{data}{Dataset catalogue}')
    emit(command('Kicker',rf'S{len(TOPICS)+3}\quad DATASET CATALOGUE'))
    emit(r'\Heading{What can be tested with linked observations?}')
    emit(r'\Note{Collection names link to the source records. Eligibility depends on the intersection of imaging, assay, intervention and outcome data at the required times. Counts describe the named release or analysis.}')
    emit(r'\renewcommand{\Five}[5]{\nointerlineskip\hbox to\linewidth{\Column{.130}{#1}\hfil\Column{.150}{#2}\hfil\Column{.174}{#3}\hfil\Column{.195}{#4}\hfil\Column{.301}{#5}}}')
    emit(r'\Head{Resource}{Scale}{Paired information}{Suitable task}{Selection or overlap caution}')
    emit(r'\fontsize{9.6}{10.9}\selectfont')
    for name,fields in DATA.items():
        label = 'GLASS (Varn et al.)' if name.startswith('GLASS') else name
        emit(command('Row',r'\bfseries '+link(names[name]['primary_source'],label),*(tex(t) for t in fields)))
    emit(r'\vskip 2.4mm\Note{Consult \texttt{datasets/catalogue.csv} for release links, modalities, timing, missingness and access conditions. Keep all records from one person in one partition, including records reused across collections.}')
    emit(r'\end{document}')
    TEX.write_text('\n'.join(out)+'\n',encoding='utf-8')
    print(f'{len(queries)} searches, {len(items)} works, {len(catalogue)} collections -> {TEX}')
    return len(TOPICS)+3


def compile_pdf(page_count):
    with TemporaryDirectory() as work:
        for _ in range(2):
            process = subprocess.run(
                ['pdflatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape',
                 '-output-directory='+work,TEX.name],cwd=MS,capture_output=True,text=True,errors='replace')
            if process.returncode:
                raise RuntimeError(process.stdout[-2500:])
        log = (Path(work)/'supplementary.log').read_text(errors='replace')
        if 'Overfull' in log or f'({page_count} pages,' not in log:
            raise RuntimeError('Review the page groups and table widths.\n' +
                               '\n'.join(x for x in log.splitlines() if 'Overfull' in x or 'pages,' in x))
        shutil.copyfile(Path(work)/'supplementary.pdf',TEX.with_suffix('.pdf'))
        print(f'{page_count} pages -> {TEX.with_suffix(".pdf")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',action='store_true',help='Compile twice with pdfLaTeX in a temporary directory.')
    args = parser.parse_args()
    pages = generate()
    if args.pdf:
        compile_pdf(pages)
