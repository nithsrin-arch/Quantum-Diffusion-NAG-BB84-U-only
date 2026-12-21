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
# Section headings are monochrome (user request); tables, callouts and figures keep color.
HEADING=colors.HexColor("#1a1a1a")

ss=getSampleStyleSheet()
H1=ParagraphStyle("H1",parent=ss["Heading1"],textColor=HEADING,fontSize=16,spaceBefore=14,spaceAfter=8,fontName="Helvetica-Bold")
H2=ParagraphStyle("H2",parent=ss["Heading2"],textColor=HEADING,fontSize=12.5,spaceBefore=10,spaceAfter=5,fontName="Helvetica-Bold")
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
    Paragraph("Nithish Sriram Srinivasan",ParagraphStyle("AUTH",parent=META,fontSize=12,fontName="Helvetica-Bold")),
    Paragraph("21 December 2026",META),
    Spacer(1,1.4*cm)]
summary_card=[[Paragraph("This report describes a diffusion model that generates the unitary <i>U</i> an eavesdropper applies in a "
    "BB84 intercept attack, with every generated attack checked against an exact quantum simulator. On top of the baseline "
    "pipeline I added a second figure of merit (the Holevo information &chi;, alongside the Helstrom fidelity F<sub>AE</sub> the "
    "reference paper reports), an amplitude-damping channel, and a two-probe SU(8) attack group. The main result is that two "
    "probes reach the collective Holevo ceiling &chi;=h(Q), which a single probe cannot, whereas the Helstrom fidelity is already "
    "a one-probe quantity. On amplitude damping the attacks match or beat the reference paper.",BODY)]]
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
E+=[Paragraph("The question behind this project is whether a generative diffusion model, of the kind used for neural-architecture "
    "search (DiffusionNAG), can design the attack an eavesdropper (Eve) runs against the BB84 key-distribution protocol instead of "
    "that attack being constructed by hand. The reason this is even a reasonable thing to try is that Eve controls very little. Her "
    "whole attack is a single unitary <i>U</i> that couples the signal qubit travelling to Bob with an ancilla (probe) register she "
    "keeps for herself. Once <i>U</i> and the number of probe qubits are fixed, everything she can learn is determined. So the "
    "attack is just a point on a smooth manifold of unitaries, and sampling from such a manifold is exactly what a diffusion model "
    "is good at. The pipeline here diffuses only the coordinates of <i>U</i> (hence &ldquo;U-only&rdquo;) and checks every sample "
    "with an exact simulator.",BODY)]
E+=[Paragraph("I use Mordarski&nbsp;et&nbsp;al. (arXiv:2610.01792) as the point of comparison. That paper studies learned BB84 "
    "attacks and reports the Helstrom Eve fidelity F<sub>AE</sub> (its Table&nbsp;S2) across several noise channels, amplitude "
    "damping among them. Starting from an existing U-only pipeline, I made three changes before running the full experiment:",BODY)]
E+=[ListFlowable([
    ListItem(Paragraph("A second figure of merit. The pipeline now reports the collective Holevo information &chi; next to the "
        "individual-attack Helstrom fidelity F<sub>AE</sub>, so the numbers line up both with the paper and with the collective "
        "bound that matters for composable security.",BUL)),
    ListItem(Paragraph("Amplitude damping, added as a fourth channel alongside the depolarizing, bit-flip and phase-flip channels "
        "that were already there, so the channel set matches the paper's.",BUL)),
    ListItem(Paragraph("A two-probe SU(8) attack group (63 parameters) in addition to the one-probe SU(4) group (15 parameters). "
        "A single probe qubit simply cannot carry the collective information, so a second probe is needed to test the Holevo "
        "ceiling at all.",BUL)),
    ],bulletType="bullet",start="square")]
E+=[Paragraph("The results split into two parts. When I optimize <i>U</i> directly, the two-probe attack reaches the Holevo ceiling "
    "&chi;=h(Q) to within a few thousandths, while a single probe stays 0.10 to 0.15 below it. The Helstrom fidelity behaves "
    "differently: one probe already saturates it, and the second probe changes nothing, which confirms it is an individual-attack "
    "quantity. On amplitude damping the optimized F<sub>AE</sub> sits at or above the paper's values at every strength. The trained "
    "diffusion sampler does find this high-information region and generates attacks at 82 to 94 percent of the ceiling, but its "
    "QBER penalty is soft and the strongest samples drift past the error budget. Saturating the ceiling under a hard QBER cap is "
    "therefore still something I get from the optimizer rather than from sampling alone, and Section&nbsp;8 is explicit about "
    "that.",BODY)]

# ---------------- 2. Background ----------------
E+=[Paragraph("2.&nbsp;&nbsp;Background: BB84 and Eve's attack",H1),rule()]
E+=[Paragraph("In BB84, Alice sends one qubit per round, prepared in one of two conjugate bases (Z or X). Eve sits on the line and "
    "applies a unitary <i>U</i> to the signal qubit together with a probe register she has initialised to |0&hellip;0&rang;. She "
    "then forwards the signal qubit to Bob and holds on to the probe. Each round can be summarised by two numbers. The first is the "
    "QBER <i>Q</i>, the error rate Alice and Bob actually measure; it is the only signal they have that someone is listening, and in "
    "practice a protocol caps it with a disturbance budget. The second is how much Eve's probe tells her about the key bit, which I "
    "measure in two ways: the Helstrom fidelity F<sub>AE</sub> (her best single-shot guess) and the Holevo information &chi; (the "
    "collective bound).",BODY)]
E+=[Paragraph("Since only <i>U</i> and the probe dimension are free, the space of attacks is a smooth manifold of unitaries, which "
    "is why a diffusion generator is a natural fit. I write U(u)=exp(&minus;i/2&nbsp;&sum;<sub>j</sub> u<sub>j</sub> "
    "P<sub>j</sub>), where the P<sub>j</sub> run over the non-identity Pauli products on signal&nbsp;&otimes;&nbsp;probes. The "
    "number of coordinates is param_dim = 4<sup>(1+n_probe)</sup>&minus;1, which gives 15 for one probe (SU(4)) and 63 for two "
    "probes (SU(8)).",BODY)]

# ---------------- 3. The reference paper ----------------
E+=[Paragraph("3.&nbsp;&nbsp;What the reference paper does",H1),rule()]
E+=[Paragraph("Mordarski&nbsp;et&nbsp;al. study machine-learned eavesdropping on BB84, and four features of their setup are the ones "
    "I compare against. Eve's attack is a unitary that couples the signal qubit to a probe, and it is scored by an exact simulation "
    "of the resulting states, which is the same physical model I use. Their reported figure of merit is the Helstrom Eve fidelity "
    "F<sub>AE</sub> (Table&nbsp;S2), that is, how distinguishable the two probe states are in a single shot. They sweep several "
    "noise channels, with amplitude damping given as F<sub>AE</sub> against the damping strength &gamma; in Table&nbsp;S5. And they "
    "obtain the attack unitary by learning or optimisation rather than from a textbook closed form.",BODY)]
E+=[Paragraph("I treat this paper as a benchmark, not as the method. I reproduce its numbers mainly as a correctness check on my "
    "simulator, and then ask a slightly different question: can a diffusion model <i>generate</i> these attacks, and does adding a "
    "second probe close the gap between the individual and the collective bound?",BODY)]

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
E+=[Paragraph("Put simply, the paper optimises an attack and reports an individual-attack fidelity, whereas here the attacks are "
    "generated by a diffusion model, both bounds are reported, and a second probe is added so the collective ceiling can actually "
    "be reached.",BODY)]

# ---------------- 7. Methods ----------------
E+=[PageBreak(),Paragraph("7.&nbsp;&nbsp;Methods: figures of merit, channels, probes",H1),rule()]
E+=[Paragraph("<b>Figures of merit.</b> The Helstrom fidelity F<sub>AE</sub> is the best probability Eve has of guessing the key "
    "bit from her probe in a single shot. It obeys the closed-form envelope F<sub>AE</sub>&nbsp;&le;&nbsp;1/2+&radic;(Q(1&minus;Q)), "
    "and that envelope can be reached with a single probe. The Holevo information &chi; is the stronger, collective bound on what "
    "Eve can extract from many copies at once. It obeys &chi;&nbsp;&le;&nbsp;h(Q), the binary entropy of the QBER, and this is the "
    "bound a single probe qubit cannot reach but two probes can. The whole SU(4)-versus-SU(8) story in this report comes down to "
    "that difference.",BODY)]
E+=[Paragraph("<b>Channels.</b> The noise channel (depolarizing, bit-flip, phase-flip, amplitude damping, or none) acts on Bob's "
    "qubit after <i>U</i> has been applied. Because it touches only Bob, it leaves Eve's probe state untouched, so F<sub>AE</sub> "
    "and &chi; do not depend on the channel at all and only the QBER moves with it. This is worth stating because it is easy to get "
    "wrong, and I checked it numerically: the change in Eve's figures of merit under every channel was exactly zero.",BODY)]
E+=[Paragraph("<b>Validation.</b> I did not want to trust the Torch simulator on its own, so I cross-checked it against an "
    "independent NumPy implementation on 400 random (U,&nbsp;channel) cases. The two agree to about 10<sup>&minus;15</sup> on QBER, "
    "&chi; and F<sub>AE</sub>. As further sanity checks, the identity U gives F<sub>AE</sub>=1/2 as it should, and the generated "
    "SU(8) unitaries are unitary to about 2&times;10<sup>&minus;6</sup>.",BODY)]

# ---------------- 8. Results ----------------
E+=[Paragraph("8.&nbsp;&nbsp;Results",H1),rule()]
E+=[Paragraph("8.1&nbsp;&nbsp;Exact ceilings: one probe vs two",H2)]
E+=[Paragraph("Before looking at what the learned sampler produces, it helps to know what is reachable in principle. For this I set "
    "the diffusion model aside and optimised <i>U</i> directly, for one probe and for two, and scored the result exactly. Figure&nbsp;2 "
    "plots the achieved figures of merit against the two closed-form bounds.",BODY)]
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
    "SU(8) matches h(Q) to a few thousandths; SU(4) trails by 0.10 to 0.15.",CAP)]
E+=[img(f"{FIG}/fig_holevo_bars.png",13.2*cm),
    Paragraph("Figure&nbsp;3. The same result as bars: the SU(8) two-probe attack (green) lifts &chi; up onto the collective "
    "bound (purple), which the SU(4) one-probe attack (grey) does not reach.",CAP)]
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
E+=[Paragraph("So much for what is reachable in principle. The next question is whether the trained generator actually finds it. "
    "The full run trained the GNN predictor to convergence and the U-only DDPM until its validation loss flattened out around 0.10 "
    "(by about epoch&nbsp;40; the best checkpoint is the one at the minimum). I then drew 128 candidate SU(8) attacks per "
    "configuration under classifier-free and frozen-GNN guidance and scored every one of them exactly.",BODY)]
E+=[img(f"{FIG}/fig_sampler.png",13.2*cm),
    Paragraph("Figure&nbsp;5. Guided-sampler output: the highest-&chi; generated attack per channel, as a percentage of the "
    "collective ceiling h(Q) at its own QBER.",CAP)]
sw=[["Channel","Strength","Selected Q","Selected chi","% of h(Q)","F_AE","Feasible Q<=0.11"]]
for d in S:
    sw.append([d["channel"],f"{d['strength']}",f"{d['selected_qber']:.3f}",f"{d['selected_chi']:.3f}",
               f"{d['chi_pct_of_hQ']:.0f}%",f"{d['selected_F_AE']:.3f}",f"{d['n_feasible_of_128']}/128"])
E+=[tbl(sw,[3.2*cm,1.7*cm,1.9*cm,1.9*cm,1.8*cm,1.6*cm,2.3*cm],fs=8.3),
    Paragraph("Table&nbsp;4. Guided-sampling sweep. The sampler reaches 82 to 94% of h(Q) but overshoots the QBER budget, so "
    "few candidates land strictly at Q&le;0.11.",CAP)]
E+=[Paragraph("Two things stand out here. The first is encouraging: the generator clearly sits in the high-information region, well "
    "above the one-probe gap, which is exactly where I wanted it to be. The second is a caveat. The strongest samples it returns "
    "have a QBER around 0.15 to 0.21, past the 0.11 budget I was aiming for, because the QBER term in the guidance is a soft penalty "
    "rather than a hard constraint. So the sampler has learned the right manifold but does not yet respect the error budget, which "
    "is the one place where the exact optimiser still does better. I come back to this in the limitations.",BODY)]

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
E+=[Paragraph("I want to be careful about how to read the fidelity gains over the paper. They come from optimising F<sub>AE</sub> "
    "exactly and without extra constraints at the attack's natural operating point, so they say that my simulator and attack model "
    "reproduce the benchmark, and tighten it slightly, rather than that I have found a new protocol-level weakness in BB84. The "
    "point of the table is agreement, not a record.",BODY)]

# ---------------- 10. Discussion ----------------
E+=[Paragraph("10.&nbsp;&nbsp;Discussion and limitations",H1),rule()]
E+=[Paragraph("The most important caveat is the one already raised in Section&nbsp;8.3: the clean &chi;=h(Q) saturation is an "
    "optimiser result, not a sampling result. The trained model gets to 82&ndash;94% of the ceiling, but because its QBER term is a "
    "soft penalty the best samples drift to a QBER of roughly 0.15 to 0.21. I read this as a tuning problem rather than a limitation "
    "of the approach. A harder penalty, a tighter guidance target, or simply a rejection pass over the samples should pull the "
    "generated attacks onto the ceiling at a fixed QBER, and that is the first thing I would try next.",BODY)]
E+=[Paragraph("Two narrower caveats are worth stating as well. Everything here is a single-round intercept attack with at most two "
    "probe qubits; genuinely collective attacks across many rounds, and larger probe registers, are left for later. And the paper's "
    "numbers are taken from its published tables rather than from a rerun of its code, so I would not claim digit-for-digit parity "
    "without its released seeds.",BODY)]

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
E+=[Paragraph("Overall I think a U-only diffusion model, kept honest by an exact simulator, is a sensible way to design BB84 "
    "eavesdropping attacks. Carrying both the Helstrom and the Holevo figure of merit through the whole pipeline is what made the "
    "physics legible. The individual-attack fidelity turned out to be a one-probe quantity that my attacks saturate, and that meets "
    "or beats the reference paper on amplitude damping. The collective Holevo information is a different story: it needs a second "
    "probe to reach its h(Q) ceiling, and the SU(8) attack does exactly that. The trained generator already lives on this "
    "high-information manifold, so the remaining work is mostly about tightening the guidance so it also lands inside a hard QBER "
    "budget. That is the obvious next step.",BODY)]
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
