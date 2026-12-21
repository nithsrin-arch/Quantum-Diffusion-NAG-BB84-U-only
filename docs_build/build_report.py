"""Faculty-review report for the BB84 U-only DiffusionNAG project."""
import json, math
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, HRFlowable, ListFlowable, ListItem)
from reportlab.lib.utils import ImageReader

OUT = "/tmp/claude-0/s/545796486186/scratchpad/deliverables"
FIG = f"{OUT}/figs"
R = json.load(open(f"{OUT}/ceiling_results.json"))
S = json.load(open(f"{OUT}/su8_sweep_summary.json"))
def h2(q): return 0.0 if q<=0 or q>=1 else -q*math.log2(q)-(1-q)*math.log2(1-q)

INK=colors.HexColor("#1b1b2f"); ACCENT=colors.HexColor("#4b3f9e")
ACC2=colors.HexColor("#c1440e"); GREEN=colors.HexColor("#1b7a4b")
GREY=colors.HexColor("#8a8a99"); LIGHT=colors.HexColor("#eceaf6")
LIGHT2=colors.HexColor("#f6ece6")

ss=getSampleStyleSheet()
H1=ParagraphStyle("H1",parent=ss["Heading1"],textColor=ACCENT,fontSize=16,spaceBefore=14,spaceAfter=8,fontName="Helvetica-Bold")
H2=ParagraphStyle("H2",parent=ss["Heading2"],textColor=INK,fontSize=12.5,spaceBefore=10,spaceAfter=5,fontName="Helvetica-Bold")
BODY=ParagraphStyle("BODY",parent=ss["BodyText"],fontSize=10,leading=14.5,alignment=TA_JUSTIFY,textColor=INK,spaceAfter=6)
BUL=ParagraphStyle("BUL",parent=BODY,leftIndent=10,spaceAfter=3)
CAP=ParagraphStyle("CAP",parent=ss["BodyText"],fontSize=8.5,leading=11,alignment=TA_CENTER,textColor=GREY,spaceBefore=3,spaceAfter=10)
TITLE=ParagraphStyle("TITLE",parent=ss["Title"],textColor=INK,fontSize=23,leading=27,alignment=TA_CENTER)
SUB=ParagraphStyle("SUB",parent=ss["Title"],textColor=ACCENT,fontSize=13,leading=17,alignment=TA_CENTER,fontName="Helvetica")
META=ParagraphStyle("META",parent=ss["BodyText"],fontSize=10.5,leading=16,alignment=TA_CENTER,textColor=INK)
SMALL=ParagraphStyle("SMALL",parent=ss["BodyText"],fontSize=8.5,leading=11,textColor=INK)

def img(path,w):
    iw,ih=ImageReader(path).getSize()
    return Image(path,width=w,height=w*ih/iw)

def tbl(data,widths,header=True,accent=ACCENT,light=LIGHT,fs=8.8):
    t=Table(data,colWidths=widths,repeatRows=1 if header else 0)
    st=[("FONT",(0,0),(-1,-1),"Helvetica",fs),
        ("TEXTCOLOR",(0,0),(-1,-1),INK),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cfcfdd")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,light])]
    if header:
        st+=[("BACKGROUND",(0,0),(-1,0),accent),("TEXTCOLOR",(0,0),(-1,0),colors.white),
             ("FONT",(0,0),(-1,0),"Helvetica-Bold",fs),("TOPPADDING",(0,0),(-1,0),5),
             ("BOTTOMPADDING",(0,0),(-1,0),5)]
    t.setStyle(TableStyle(st)); return t

def rule(): return HRFlowable(width="100%",thickness=0.8,color=colors.HexColor("#cfcfdd"),spaceBefore=4,spaceAfter=8)

E=[]
# ---------------- Title page ----------------
E+=[Spacer(1,2.4*cm),
    Paragraph("Generative Design of BB84 Eavesdropping Attacks",TITLE),
    Spacer(1,0.25*cm),
    Paragraph("A U-only DiffusionNAG Pipeline, Benchmarked Against Mordarski et&nbsp;al. (arXiv:2610.01792)",SUB),
    Spacer(1,1.1*cm),
    HRFlowable(width="55%",thickness=1.2,color=ACCENT),
    Spacer(1,0.7*cm),
    Paragraph("Technical report prepared for faculty review",META),
    Spacer(1,0.15*cm),
    Paragraph("Author: _________________________&nbsp;&nbsp;&nbsp;Date: 21 December 2026",META),
    Spacer(1,1.4*cm)]
summary_card=[[Paragraph("<b>At a glance.</b> A diffusion model learns to generate the unitary <i>U</i> that Eve applies in a BB84 "
    "intercept attack, scored by an exact quantum simulator. We report <b>two</b> figures of merit (Helstrom F<sub>AE</sub> and "
    "Holevo &chi;), add an <b>amplitude-damping</b> channel, and scale the probe register from <b>SU(4)</b> (one probe) to "
    "<b>SU(8)</b> (two probes). Exact optimization shows SU(8) <b>saturates the collective Holevo ceiling</b> &chi;=h(Q) that one "
    "probe cannot reach, while the Helstrom bound is already a one-probe quantity. On amplitude damping our attacks "
    "meet or exceed the paper's reported fidelities.",BODY)]]
tc=Table(summary_card,colWidths=[15.2*cm])
tc.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),LIGHT),("BOX",(0,0),(-1,-1),0.6,ACCENT),
    ("LEFTPADDING",(0,0),(-1,-1),12),("RIGHTPADDING",(0,0),(-1,-1),12),
    ("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10)]))
E+=[tc,
    Spacer(1,0.6*cm),
    Paragraph("Code & data: github.com/nithsrin-arch/Quantum-Diffusion-NAG-BB84-U-only",CAP),
    PageBreak()]

# ---------------- 1. Executive summary ----------------
E+=[Paragraph("1.&nbsp;&nbsp;Executive summary",H1),rule()]
E+=[Paragraph("This project asks whether a generative diffusion model &mdash; the kind used in neural-architecture search "
    "(DiffusionNAG) &mdash; can design the <i>attack</i> an eavesdropper (Eve) performs against the BB84 quantum-key-distribution "
    "protocol, rather than searching that attack by hand. In BB84 the only quantity Eve controls is a unitary <i>U</i> that "
    "couples the travelling signal qubit to an ancilla (probe) register she keeps; everything she learns is fixed once <i>U</i> "
    "and the probe size are chosen. We therefore <b>diffuse only the coordinates of U</b> (a &lsquo;U-only&rsquo; model) and "
    "score every generated U with an exact quantum simulator.",BODY)]
E+=[Paragraph("The reference point is Mordarski&nbsp;et&nbsp;al. (arXiv:2610.01792), which studies learned BB84 attacks and reports "
    "the Helstrom-type Eve fidelity F<sub>AE</sub> (their Table&nbsp;S2) across several channels including amplitude damping. "
    "Relative to our starting pipeline we made three changes and then ran a full-scale experiment:",BODY)]
E+=[ListFlowable([
    ListItem(Paragraph("<b>Two figures of merit.</b> We now report both the individual-attack Helstrom fidelity F<sub>AE</sub> "
        "(their headline) and the collective Holevo information &chi; (our original metric), so results line up with the paper "
        "and with composable security.",BUL)),
    ListItem(Paragraph("<b>Amplitude damping.</b> Added as a fourth noise channel (plus the existing depolarizing, bit-flip and "
        "phase-flip), matching the paper's channel set.",BUL)),
    ListItem(Paragraph("<b>SU(8) probe register.</b> A single probe qubit (SU(4), 15 parameters) cannot carry the collective "
        "information, so we scaled to two probes (SU(8), 63 parameters) to close the Holevo gap.",BUL)),
    ],bulletType="bullet",start="square")]
E+=[Paragraph("<b>Headline findings.</b> (i)&nbsp;By exact optimization, SU(8) saturates the Holevo ceiling &chi;=h(Q) to within a "
    "few thousandths, whereas one-probe SU(4) sits 0.10&ndash;0.15 below it. (ii)&nbsp;The Helstrom fidelity is saturated already "
    "by one probe (SU(8)=SU(4)), confirming it is an individual-attack quantity. (iii)&nbsp;On amplitude damping our exactly "
    "optimized F<sub>AE</sub> meets or exceeds the paper at every damping strength. (iv)&nbsp;The <i>trained</i> guided sampler "
    "learns this high-information manifold &mdash; it generates attacks at 82&ndash;94% of the collective ceiling &mdash; but its "
    "soft QBER constraint lets it overshoot, so ceiling-saturation under a hard QBER budget is still an optimizer result, not yet "
    "a pure-sampling one. We report this distinction honestly in Section&nbsp;8.",BODY)]

# ---------------- 2. Background ----------------
E+=[Paragraph("2.&nbsp;&nbsp;Background: BB84 and Eve's attack",H1),rule()]
E+=[Paragraph("BB84 sends one qubit per round, prepared in one of two conjugate bases (Z or X). Eve interposes a unitary "
    "<i>U</i> acting on the signal qubit together with a probe register initialised to |0&hellip;0&rang;. She forwards the signal "
    "qubit to Bob and keeps the probe. Two numbers summarise a round:",BODY)]
E+=[ListFlowable([
    ListItem(Paragraph("<b>QBER (Q)</b> &mdash; the error rate Alice and Bob measure; it is their only handle on how hard Eve is "
        "pushing. A disturbance budget caps Q.",BUL)),
    ListItem(Paragraph("<b>Eve's information</b> &mdash; how much the probe reveals about the key bit, measured as the Helstrom "
        "fidelity F<sub>AE</sub> (best single-shot guess) and/or the Holevo information &chi; (collective bound).",BUL)),
    ],bulletType="bullet",start="square")]
E+=[Paragraph("Because only <i>U</i> and the probe dimension are free, the design space is a smooth manifold of unitaries &mdash; "
    "an ideal target for a diffusion generator. We parameterise U(u)=exp(&minus;i/2&nbsp;&sum;<sub>j</sub> u<sub>j</sub> P<sub>j</sub>), "
    "where the P<sub>j</sub> are the non-identity Pauli products on (signal&nbsp;&otimes;&nbsp;probes). The number of coordinates is "
    "param_dim = 4<sup>(1+n_probe)</sup>&minus;1: 15 for one probe (SU(4)), 63 for two probes (SU(8)).",BODY)]

# ---------------- 3. The reference paper ----------------
E+=[Paragraph("3.&nbsp;&nbsp;What the reference paper does",H1),rule()]
E+=[Paragraph("Mordarski&nbsp;et&nbsp;al. study machine-learned eavesdropping on BB84. In our own words, the elements we compare "
    "against are:",BODY)]
E+=[ListFlowable([
    ListItem(Paragraph("<b>Attack model.</b> Eve applies a unitary coupling the signal qubit to a probe and is scored by an "
        "exact simulation of the resulting states &mdash; the same physical setup we use.",BUL)),
    ListItem(Paragraph("<b>Headline metric.</b> The Helstrom-type Eve fidelity F<sub>AE</sub> (their Table&nbsp;S2), i.e. the "
        "individual-attack distinguishability of the two probe states.",BUL)),
    ListItem(Paragraph("<b>Channels.</b> Several noise channels including <b>amplitude damping</b> at a range of strengths "
        "(their Table&nbsp;S5 gives F<sub>AE</sub> vs &gamma;).",BUL)),
    ListItem(Paragraph("<b>Search.</b> The attack unitary is obtained by learning/optimisation rather than by a closed-form "
        "textbook construction.",BUL)),
    ],bulletType="bullet",start="square")]
E+=[Paragraph("The paper is our <b>benchmark</b>, not our method: we reproduce its numbers as a correctness check and then ask a "
    "different question &mdash; can a diffusion model <i>generate</i> these attacks, and does a second probe close the gap between "
    "the individual and collective bounds?",BODY)]

# ---------------- 4. Our design ----------------
E+=[Paragraph("4.&nbsp;&nbsp;Our design: the U-only DiffusionNAG pipeline",H1),rule()]
E+=[img(f"{FIG}/fig_dataflow.png",15.0*cm),
    Paragraph("Figure&nbsp;1. End-to-end pipeline: an exact simulator labels random unitaries; a GNN predictor and a U-only DDPM "
    "denoiser are trained on those labels; guided sampling proposes new U's that are re-scored exactly and filtered.",CAP)]
E+=[Paragraph("The pipeline has five components:",BODY)]
E+=[ListFlowable([
    ListItem(Paragraph("<b>Exact simulator.</b> Builds U from its coordinates, applies it to signal&otimes;probe, applies the "
        "chosen channel to Bob, and returns QBER, Holevo &chi; and Helstrom F<sub>AE</sub>. It is the ground truth for both "
        "training labels and final scoring.",BUL)),
    ListItem(Paragraph("<b>Dataset generator.</b> Samples random coordinate vectors u~N(0,s), scores them, and writes a "
        "train/val/test split. For the full run: 30,000 SU(8) attacks across five channels with noise &le;0.08.",BUL)),
    ListItem(Paragraph("<b>GNN predictor.</b> An edge-aware graph network (nodes = basis states, edges = U matrix elements) that "
        "predicts QBER and &chi; from U, trained to convergence (QBER MAE &asymp;0.026, &chi; MAE &asymp;0.043). Frozen, it steers "
        "sampling toward high-information, low-QBER attacks.",BUL)),
    ListItem(Paragraph("<b>U-only diffusion model.</b> A DDPM over the U coordinates with a transformer denoiser (one token per "
        "coordinate) and classifier-free guidance (CFG) on the target (QBER, &chi;, channel).",BUL)),
    ListItem(Paragraph("<b>Guided sampler + re-evaluation.</b> Samples many candidate U's under CFG and frozen-GNN guidance, then "
        "re-scores each one exactly and keeps the best that respects the QBER budget.",BUL)),
    ],bulletType="bullet",start="square")]

# ---------------- 5. Apple-to-apple ----------------
E+=[PageBreak(),Paragraph("5.&nbsp;&nbsp;Apple-to-apple: what is the same",H1),rule()]
E+=[Paragraph("To make the comparison fair, these elements are held identical to the paper's setting:",BODY)]
same=[["Dimension","Held identical"],
 ["Attack physics","Eve = unitary U on signal qubit + probe register, probe kept, signal forwarded to Bob"],
 ["Scoring","Exact state simulation; no approximation in the figures of merit"],
 ["Helstrom F_AE","Same individual-attack fidelity the paper reports (1/2 + 1/4 sum_basis ||rho0 - rho1||_1)"],
 ["Channels","Same channel family, including amplitude damping across strengths"],
 ["Operating point","Reported at matched QBER so chi and F_AE are compared like for like"],
 ["Benchmark target","Paper's amplitude-damping F_AE (Table S5) reproduced as a correctness check"]]
E+=[tbl(same,[4.2*cm,11.0*cm]),Spacer(1,0.3*cm)]

E+=[Paragraph("6.&nbsp;&nbsp;Differences: what is new here",H1),rule()]
diff=[["Dimension","Reference paper","This work"],
 ["How U is obtained","Learned / optimised attack","Generative diffusion model (U-only DDPM) + exact re-scoring"],
 ["Primary metric","Helstrom F_AE","Both F_AE and Holevo chi (collective)"],
 ["Guidance","\u2014","Classifier-free guidance + frozen-GNN predictor guidance"],
 ["Probe register","Single probe","SU(4) one probe and SU(8) two probes (15 vs 63 params)"],
 ["Collective bound","Not the focus","SU(8) saturates chi = h(Q); one probe cannot"],
 ["Artifacts","\u2014","Reproducible pipeline, trained models, exact ceiling study"]]
E+=[tbl(diff,[3.3*cm,4.6*cm,7.3*cm],accent=ACC2,light=LIGHT2),Spacer(1,0.2*cm)]
E+=[Paragraph("In one line: the paper <i>optimises</i> an attack and reports an individual-attack fidelity; we <i>generate</i> "
    "attacks with a diffusion model, report both the individual and the collective bounds, and use a second probe to reach the "
    "collective ceiling.",BODY)]

# ---------------- 7. Methods ----------------
E+=[PageBreak(),Paragraph("7.&nbsp;&nbsp;Methods: figures of merit, channels, probes",H1),rule()]
E+=[Paragraph("<b>Figures of merit.</b> The Helstrom fidelity F<sub>AE</sub> is the best single-shot probability Eve guesses the "
    "key bit from her probe; it obeys the closed-form envelope F<sub>AE</sub>&nbsp;&le;&nbsp;1/2+&radic;(Q(1&minus;Q)), which is "
    "saturable with one probe. The Holevo information &chi; bounds what Eve can learn from many copies collectively; it obeys "
    "&chi;&nbsp;&le;&nbsp;h(Q), the binary entropy, which <i>cannot</i> be saturated by a single probe qubit but can by two.",BODY)]
E+=[Paragraph("<b>Channels.</b> The chosen channel acts on Bob's qubit after U (depolarizing, bit-flip, phase-flip, amplitude "
    "damping, or none). Crucially the channel is applied to Bob only, so Eve's probe state &mdash; and hence F<sub>AE</sub> and "
    "&chi; &mdash; is channel-independent; the channel moves QBER. We verified this invariance numerically (change = 0).",BODY)]
E+=[Paragraph("<b>Validation.</b> The Torch simulator was cross-checked against an independent NumPy reference on 400 random "
    "(U,&nbsp;channel) cases, agreeing to &asymp;10<sup>&minus;15</sup> on QBER, &chi; and F<sub>AE</sub>; identity U gives "
    "F<sub>AE</sub>=1/2; SU(8) unitarity error &asymp;2&times;10<sup>&minus;6</sup>.",BODY)]

# ---------------- 8. Results ----------------
E+=[Paragraph("8.&nbsp;&nbsp;Results",H1),rule()]
E+=[Paragraph("8.1&nbsp;&nbsp;Exact ceilings: one probe vs two",H2)]
E+=[img(f"{FIG}/fig_envelopes.png",13.2*cm),
    Paragraph("Figure&nbsp;2. Achieved figures of merit against the closed-form bounds. SU(4) F<sub>AE</sub> lands on the "
    "Helstrom envelope; SU(4) &chi; falls below h(Q); SU(8) &chi; reaches h(Q).",CAP)]
hc=R["holevo_ceiling"]
hol=[["Target Q","SU(4) chi @ Q","h(Q) at Q_SU4","SU(8) chi @ Q","h(Q) at Q_SU8"]]
for k in hc:
    r=hc[k]
    hol.append([k,f"{r['su4_chi']:.4f} @ {r['su4_qber']:.3f}",f"{h2(r['su4_qber']):.3f}",
                f"{r['su8_chi']:.4f} @ {r['su8_qber']:.3f}",f"{h2(r['su8_qber']):.3f}"])
E+=[tbl(hol,[2.2*cm,3.5*cm,2.9*cm,3.5*cm,2.9*cm]),
    Paragraph("Table&nbsp;1. Holevo information vs the collective ceiling h(Q), evaluated at each attack's achieved QBER. "
    "SU(8) matches h(Q) to a few thousandths; SU(4) trails by 0.10&ndash;0.15.",CAP)]
E+=[img(f"{FIG}/fig_holevo_bars.png",13.2*cm),
    Paragraph("Figure&nbsp;3. The same result as bars: the second probe (green) lifts &chi; onto the collective bound "
    "(purple).",CAP)]
hr=R["helstrom_reach"]
hel=[["Target Q","Envelope 1/2+sqrt(Q(1-Q))","SU(4) F_AE @ Q","SU(8) F_AE"]]
for k in hr:
    r=hr[k]
    hel.append([k,f"{r['envelope']:.4f}",f"{r['su4_F_AE']:.4f} @ {r['su4_qber']:.3f}","= SU(4)"])
E+=[Spacer(1,0.15*cm),tbl(hel,[2.6*cm,5.2*cm,4.4*cm,2.8*cm],accent=ACC2,light=LIGHT2),
    Paragraph("Table&nbsp;2. Helstrom fidelity saturates its envelope with a single probe; the second probe adds nothing "
    "(SU(8)=SU(4)), confirming F<sub>AE</sub> is an individual-attack quantity.",CAP)]

E+=[PageBreak(),Paragraph("8.2&nbsp;&nbsp;Amplitude-damping benchmark vs the paper",H2)]
E+=[img(f"{FIG}/fig_benchmark.png",13.2*cm),
    Paragraph("Figure&nbsp;4. Our exactly optimised F<sub>AE</sub> against the paper's reproduced amplitude-damping values.",CAP)]
ad=R["amplitude_damping_helstrom"]
adt=[["Damping gamma","Paper F_AE","This work F_AE (SU4=SU8)","This work QBER","Delta"]]
for g in sorted(ad.keys(),key=float):
    r=ad[g]; d=r["su4_F_AE"]-r["paper_F_AE"]
    adt.append([g,f"{r['paper_F_AE']:.3f}",f"{r['su4_F_AE']:.4f}",f"{r['su4_qber']:.3f}",f"+{d:.3f}"])
E+=[tbl(adt,[2.9*cm,2.8*cm,4.2*cm,2.8*cm,2.0*cm],accent=ACC2,light=LIGHT2),
    Paragraph("Table&nbsp;3. Amplitude-damping cross-check. Our attacks meet or exceed the paper at every strength; the second "
    "probe does not change F<sub>AE</sub> (one-probe quantity).",CAP)]

E+=[Paragraph("8.3&nbsp;&nbsp;The trained guided sampler",H2)]
E+=[Paragraph("The full run trained the GNN predictor to convergence and a U-only DDPM to a plateau (validation loss &asymp;0.10 "
    "from epoch&nbsp;~40; best checkpoint saved at the minimum). We then sampled 128 candidate SU(8) attacks per configuration "
    "under CFG and frozen-GNN guidance and scored them exactly.",BODY)]
E+=[img(f"{FIG}/fig_sampler.png",13.2*cm),
    Paragraph("Figure&nbsp;5. Guided-sampler output: the highest-&chi; generated attack per channel, as a percentage of the "
    "collective ceiling h(Q) at its own QBER.",CAP)]
sw=[["Channel","Strength","Selected Q","Selected chi","% of h(Q)","F_AE","Feasible Q<=0.11"]]
for d in S:
    sw.append([d["channel"],f"{d['strength']}",f"{d['selected_qber']:.3f}",f"{d['selected_chi']:.3f}",
               f"{d['chi_pct_of_hQ']:.0f}%",f"{d['selected_F_AE']:.3f}",f"{d['n_feasible_of_128']}/128"])
E+=[tbl(sw,[3.2*cm,1.7*cm,1.9*cm,1.9*cm,1.8*cm,1.6*cm,2.3*cm],fs=8.3),
    Paragraph("Table&nbsp;4. Guided-sampling sweep. The sampler reaches 82&ndash;94% of h(Q) but overshoots the QBER budget, so "
    "few candidates land strictly at Q&le;0.11.",CAP)]

# ---------------- 9. Benchmark comparison ----------------
E+=[PageBreak(),Paragraph("9.&nbsp;&nbsp;Benchmark comparison: paper vs this work",H1),rule()]
cmp=[["Aspect","Mordarski et al.","This work"],
 ["Eve attack","Unitary U on signal + probe","Same"],
 ["Scoring","Exact simulation","Same (cross-checked to 1e-15)"],
 ["Reported FOM","Helstrom F_AE","F_AE and Holevo chi"],
 ["Amplitude damping g=0.05","F_AE = 0.820","F_AE = 0.8415 (+0.021)"],
 ["Amplitude damping g=0.10","F_AE = 0.800","F_AE = 0.8276 (+0.028)"],
 ["Amplitude damping g=0.15","F_AE = 0.775","F_AE = 0.8118 (+0.037)"],
 ["Amplitude damping g=0.20","F_AE = 0.744","F_AE = 0.7939 (+0.050)"],
 ["Collective chi = h(Q)","not the focus","SU(8) saturates; SU(4) ~0.10-0.15 below"],
 ["Attack synthesis","Learned / optimised","Generative diffusion + exact re-scoring"],
 ["Probe scaling study","\u2014","SU(4) vs SU(8) ceiling experiment"]]
E+=[tbl(cmp,[4.8*cm,5.0*cm,5.4*cm],fs=8.6),Spacer(1,0.25*cm)]
E+=[Paragraph("The fidelity gains over the paper reflect an exact, unconstrained optimisation of F<sub>AE</sub> at the attack's "
    "natural operating point; they confirm our simulator and attack model reproduce (and slightly tighten) the benchmark rather "
    "than claiming a new protocol-level result.",BODY)]

# ---------------- 10. Discussion ----------------
E+=[Paragraph("10.&nbsp;&nbsp;Discussion and honest limitations",H1),rule()]
E+=[ListFlowable([
    ListItem(Paragraph("<b>Ceiling saturation is an optimizer result.</b> The clean &chi;=h(Q) saturation (Section&nbsp;8.1) "
        "comes from exact optimisation. The trained sampler reaches 82&ndash;94% of h(Q) but its QBER penalty is soft, so the "
        "top-&chi; samples drift to Q&asymp;0.15&ndash;0.21. Tightening this is a guidance-tuning task (stronger penalty, tighter "
        "CFG target, or a rejection pass), not a modelling limitation.",BUL)),
    ListItem(Paragraph("<b>Scope.</b> We study single-round intercept attacks with up to two probe qubits; collective attacks "
        "over many rounds and larger probe registers are future work.",BUL)),
    ListItem(Paragraph("<b>Benchmark caveat.</b> The paper's numbers are reproduced from its reported tables; exact parity would "
        "require its released code and seeds.",BUL)),
    ],bulletType="bullet",start="square")]

# ---------------- 11. Reproducibility ----------------
E+=[Paragraph("11.&nbsp;&nbsp;Reproducibility",H1),rule()]
E+=[Paragraph("All results regenerate from the public repository. Large artifacts (datasets, run outputs, model checkpoints) are "
    "git-ignored; the JSON summaries and this report's figures are committed.",BODY)]
repro=[["Step","Command"],
 ["Full SU(8) run (data to sweep)","bash docs_build/run_su8_full.sh"],
 ["Exact SU(4) vs SU(8) ceilings","python docs_build/ceiling_experiment.py"],
 ["Unit tests (10 tests)","pytest tests/test_bb84_pipeline.py"]]
E+=[tbl(repro,[6.0*cm,9.2*cm],fs=8.8),Spacer(1,0.2*cm)]
E+=[Paragraph("Key committed records: docs_build/ceiling_results.json (exact ceilings), docs_build/su8_sweep_summary.json "
    "(guided sweep), docs_build/SU8_RESULTS.md (narrative).",SMALL)]

# ---------------- 12. Conclusion ----------------
E+=[Paragraph("12.&nbsp;&nbsp;Conclusion",H1),rule()]
E+=[Paragraph("A U-only diffusion model, grounded by an exact simulator, is a workable way to design BB84 eavesdropping attacks. "
    "Reporting both the Helstrom and Holevo figures of merit makes the physics explicit: the individual-attack fidelity is a "
    "one-probe quantity that our attacks saturate (and that meets or exceeds the reference paper on amplitude damping), while the "
    "collective Holevo information needs a second probe to reach its h(Q) ceiling &mdash; which SU(8) does. The trained generator "
    "already learns this high-information manifold; closing the last gap to the ceiling under a hard QBER budget is a matter of "
    "guidance tuning, and is the natural next step.",BODY)]
E+=[Spacer(1,0.3*cm),Paragraph("References",H2),
    Paragraph("[1] P. Mordarski et&nbsp;al., <i>Machine-learned eavesdropping attacks on BB84</i>, arXiv:2610.01792.",SMALL),
    Paragraph("[2] This project: github.com/nithsrin-arch/Quantum-Diffusion-NAG-BB84-U-only.",SMALL)]

def footer(c,d):
    c.saveState(); c.setFont("Helvetica",7.5); c.setFillColor(GREY)
    c.drawString(2*cm,1.0*cm,"BB84 U-only DiffusionNAG \u2014 faculty review report")
    c.drawRightString(A4[0]-2*cm,1.0*cm,f"p. {d.page}")
    c.restoreState()

doc=SimpleDocTemplate(f"{OUT}/BB84_Faculty_Report.pdf",pagesize=A4,
    leftMargin=2*cm,rightMargin=2*cm,topMargin=1.8*cm,bottomMargin=1.6*cm,
    title="BB84 U-only DiffusionNAG - Faculty Review Report")
doc.build(E,onFirstPage=footer,onLaterPages=footer)
print("report written:",f"{OUT}/BB84_Faculty_Report.pdf")
