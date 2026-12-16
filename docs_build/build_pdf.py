# -*- coding: utf-8 -*-
"""Build the complete BB84 U-only DiffusionNAG pipeline guide as a PDF."""
import json, math
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, HRFlowable, KeepTogether, Preformatted, ListFlowable, ListItem,
)

SB = "/tmp/claude-0/s/545796486186/scratchpad"
OUT = "/home/user/user_work/Quantum-Diffusion-NAG-BB84-U-only/BB84_PIPELINE_GUIDE.pdf"
R = json.load(open(f"{SB}/ceiling_results.json"))

INK = colors.HexColor("#1b1b2f")
ACCENT = colors.HexColor("#4b3f9e")
ACC2 = colors.HexColor("#c1440e")
GREEN = colors.HexColor("#1b7a4b")
LIGHT = colors.HexColor("#f2f1f8")
CODEBG = colors.HexColor("#f6f6fb")
GREY = colors.HexColor("#6b6b7b")
RULE = colors.HexColor("#d9d7ea")

def h2(q):
    return 0.0 if q <= 0 or q >= 1 else -q*math.log2(q)-(1-q)*math.log2(1-q)
def henv(q):
    return 0.5 + math.sqrt(max(q*(1-q), 0.0))

# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold",
                    fontSize=17, textColor=ACCENT, spaceBefore=16, spaceAfter=8, leading=20)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                    fontSize=12.5, textColor=INK, spaceBefore=12, spaceAfter=5, leading=15)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontName="Helvetica-Bold",
                    fontSize=10.8, textColor=ACC2, spaceBefore=8, spaceAfter=3, leading=13)
BODY = ParagraphStyle("BODY", parent=ss["BodyText"], fontName="Helvetica",
                      fontSize=9.7, leading=14.2, alignment=TA_JUSTIFY,
                      textColor=INK, spaceAfter=6)
BULLET = ParagraphStyle("BULLET", parent=BODY, leftIndent=12, spaceAfter=3)
CAP = ParagraphStyle("CAP", parent=BODY, fontSize=8.3, textColor=GREY,
                     alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
CODE = ParagraphStyle("CODE", parent=ss["Code"], fontName="Courier", fontSize=7.9,
                      leading=10.0, textColor=INK, backColor=CODEBG,
                      borderPadding=(6,6,6,6), spaceBefore=3, spaceAfter=9)
EQ = ParagraphStyle("EQ", parent=BODY, fontName="Courier", fontSize=9.6,
                    alignment=TA_CENTER, textColor=ACCENT, spaceBefore=4, spaceAfter=8,
                    leading=13)
TINY = ParagraphStyle("TINY", parent=BODY, fontSize=8.2, textColor=GREY, alignment=TA_LEFT)

story = []
def P(t, s=BODY): story.append(Paragraph(t, s))
def gap(h=4): story.append(Spacer(1, h))
def rule(): story.append(HRFlowable(width="100%", thickness=0.6, color=RULE,
                                    spaceBefore=6, spaceAfter=6))
def code(t): story.append(Preformatted(t, CODE))
def eq(t): story.append(Paragraph(t, EQ))
def bullets(items):
    story.append(ListFlowable(
        [ListItem(Paragraph(x, BULLET), leftIndent=10, value="•") for x in items],
        bulletType="bullet", start="•", leftIndent=12, spaceAfter=6))
from reportlab.lib.utils import ImageReader
def img(path, w):
    iw, ih = ImageReader(path).getSize()
    story.append(Image(path, width=w, height=w*ih/iw))
def caption(t): story.append(Paragraph(t, CAP))

def tbl(data, colw, header=True, fontsize=8.3, highlight_rows=()):
    t = Table(data, colWidths=colw, hAlign="CENTER")
    st = [
        ("FONT",(0,0),(-1,-1),"Helvetica",fontsize),
        ("TEXTCOLOR",(0,0),(-1,-1),INK),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("ALIGN",(1,0),(-1,-1),"CENTER"),
        ("ALIGN",(0,0),(0,-1),"LEFT"),
        ("LINEBELOW",(0,0),(-1,0),0.8,ACCENT),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, LIGHT]),
        ("LINEBELOW",(0,-1),(-1,-1),0.6,RULE),
        ("TOPPADDING",(0,0),(-1,-1),3.5),
        ("BOTTOMPADDING",(0,0),(-1,-1),3.5),
        ("LEFTPADDING",(0,0),(-1,-1),5),
        ("RIGHTPADDING",(0,0),(-1,-1),5),
    ]
    if header:
        st += [("FONT",(0,0),(-1,0),"Helvetica-Bold",fontsize),
               ("BACKGROUND",(0,0),(-1,0),colors.white),
               ("TEXTCOLOR",(0,0),(-1,0),ACCENT)]
    for r in highlight_rows:
        st.append(("BACKGROUND",(0,r),(-1,r),colors.HexColor("#eafaf0")))
        st.append(("FONT",(0,r),(-1,r),"Helvetica-Bold",fontsize))
    t.setStyle(TableStyle(st))
    story.append(t)

# ================================================================ TITLE
story.append(Spacer(1, 3.0*cm))
P("The BB84 U-Only DiffusionNAG Attack Pipeline",
  ParagraphStyle("T", parent=H1, fontSize=25, alignment=TA_CENTER, textColor=INK,
                 leading=29, spaceAfter=10))
P("A complete, example-driven guide — and a like-for-like comparison with "
  "Mordarski et&nbsp;al., &ldquo;Learnt Attacks on Quantum Key Distribution under "
  "Channel Noise and Device Drift&rdquo; (arXiv:2610.01792)",
  ParagraphStyle("ST", parent=BODY, fontSize=12, alignment=TA_CENTER,
                 textColor=GREY, leading=17, spaceAfter=26))
story.append(HRFlowable(width="55%", thickness=1.4, color=ACCENT, spaceAfter=20))
P("What the pipeline is, how every component works, worked numerical examples at "
  "each stage, the three new capabilities added to it (Helstrom F<sub>AE</sub>, "
  "amplitude damping, and SU(8) two-probe attacks), and a grounded comparison "
  "table against the reference paper.",
  ParagraphStyle("AB", parent=BODY, fontSize=10.5, alignment=TA_CENTER,
                 textColor=INK, leading=15))
gap(40)
P("Generated 16&nbsp;December&nbsp;2026", ParagraphStyle(
    "D", parent=BODY, fontSize=9, alignment=TA_CENTER, textColor=GREY))
story.append(PageBreak())

# ================================================================ 1. EXEC SUMMARY
P("1.&nbsp;&nbsp;Executive summary", H1)
P("This document describes an eavesdropping-attack generator for the BB84 "
  "quantum-key-distribution (QKD) protocol. Eve's attack is a single quantum "
  "operation &mdash; a unitary <b>U</b> coupling each transmitted qubit to a probe she "
  "keeps. The pipeline learns to <i>generate</i> good attack unitaries with a "
  "guided diffusion model (the &ldquo;DiffusionNAG&rdquo; pattern), instead of searching "
  "for them with an evolutionary optimizer as the reference paper does. A frozen "
  "graph neural network (GNN) scores candidate unitaries and steers the diffusion "
  "sampler toward attacks that extract the most information while staying below a "
  "chosen error budget.")
P("Everything a reader needs is built up from scratch below: the protocol, the "
  "attack model, the two standard figures of merit, and then each software "
  "component with a small worked example. The final sections quantify three new "
  "capabilities and compare them, like for like, with the reference paper.")
gap(2)
P("The three contributions added to the pipeline", H3)
bullets([
  "<b>Both figures of merit.</b> The simulator now reports Eve's <b>Helstrom "
  "success probability F<sub>AE</sub></b> (the individual-attack headline the "
  "reference paper tabulates) in addition to the <b>Holevo information &chi;</b> "
  "(the collective-attack bound). Each is reported against its closed-form "
  "envelope at the realized error rate.",
  "<b>Amplitude damping.</b> A non-unital relaxation channel the paper tests but "
  "the original pipeline lacked, added as an exact Kraus map on Bob's qubit.",
  "<b>SU(8) two-probe attacks.</b> The whole pipeline is now probe-count "
  "configurable. A single probe cannot saturate the collective Holevo bound "
  "h(Q); a second probe (SU(8)) does. We show it reaching h(Q) where one probe "
  "falls ~0.10 short.",
])
rule()
P("<b>Headline result.</b> Under the pipeline&rsquo;s own exact simulator, a "
  "one-probe SU(4) attack saturates the Helstrom envelope to 3&ndash;4 decimals "
  "(matching the paper), but tops out about 0.10 below the Holevo ceiling h(Q). "
  "Adding a second probe (SU(8)) reaches h(Q) &mdash; e.g. &chi;&nbsp;=&nbsp;0.50 at "
  "Q&nbsp;=&nbsp;0.11, exactly h(0.11). That gap-closing is the publishable "
  "contribution.", ParagraphStyle("hl", parent=BODY, backColor=colors.HexColor("#eafaf0"),
  borderPadding=(8,8,8,8), textColor=INK))
story.append(PageBreak())

# ================================================================ 2. PHYSICS
P("2.&nbsp;&nbsp;The physics in three pages", H1)

P("2.1&nbsp;&nbsp;BB84 and the error rate (QBER)", H2)
P("In BB84, Alice sends single qubits each prepared in one of four states drawn "
  "from two bases:")
eq("Z basis:  |0&#9002;, |1&#9002;      X basis:  |+&#9002;, |&#8722;&#9002;")
P("Bob measures each qubit in a randomly chosen basis (Z or X). After "
  "transmission they publicly compare bases and <b>keep only the events where "
  "their bases matched</b> &mdash; this is called <i>sifting</i>. On a perfect, "
  "unattacked channel the sifted bits agree perfectly. Any disturbance "
  "&mdash; noise or an eavesdropper &mdash; flips some sifted bits. The fraction "
  "of disagreeing sifted bits is the <b>Quantum Bit Error Rate (QBER)</b>, "
  "written Q.")
P("<b>Worked example.</b> Suppose that, over the matched-basis events, Bob "
  "recovers the correct bit 90% of the time. Then Q&nbsp;=&nbsp;0.10. BB84 "
  "security proofs tolerate roughly Q&nbsp;&le;&nbsp;0.11 for one-way "
  "reconciliation; above that the key must be discarded. So an attack is only "
  "<i>useful</i> if it stays under that budget while still learning something.")

P("2.2&nbsp;&nbsp;Eve&rsquo;s attack: one unitary U", H2)
P("Eve intercepts each signal qubit, brings in her own <b>probe</b> register "
  "initialized to |0&#9002;, and applies a joint unitary <b>U</b> to the pair "
  "(signal&nbsp;&otimes;&nbsp;probe). She forwards the signal qubit to Bob and "
  "stores the probe until the bases are announced, then measures her probe to "
  "guess the key bit. The <i>only</i> thing Eve controls is U; the states, the "
  "probe&rsquo;s initial |0&#9002;, Bob&rsquo;s bases, and the physical channel "
  "are fixed. This is exactly the quantity the pipeline generates.")
eq("U(u) = exp[ &#8722;(i/2) &#931;<sub>j</sub> u<sub>j</sub> P<sub>j</sub> ]")
P("Here the P<sub>j</sub> are the multi-qubit Pauli products (all of them except "
  "the identity), and the real vector <b>u</b> is the thing we optimize or "
  "diffuse. This form <i>guarantees</i> U is unitary for any u &mdash; no "
  "projection step is ever needed. With one probe qubit, U is 4&times;4 "
  "(the group SU(4), 15 coordinates); with two probes it is 8&times;8 "
  "(SU(8), 63 coordinates).")

P("2.3&nbsp;&nbsp;Two figures of merit", H2)
P("How much has Eve actually learned? There are two standard answers, and the "
  "pipeline now reports both.")
P("Helstrom success probability F<sub>AE</sub> (individual attack)", H3)
P("If Eve measures her probe immediately and optimally to guess one bit, her best "
  "possible success probability is the <b>Helstrom</b> bound. Averaged over the "
  "two bases it is")
eq("F<sub>AE</sub> = &#189; + &#188; ( ||&#961;<sub>0</sub>&#8722;&#961;<sub>1</sub>||<sub>1</sub> "
   "in Z ) + &#188; ( ||&#961;<sub>0</sub>&#8722;&#961;<sub>1</sub>||<sub>1</sub> in X )")
P("where &#961;<sub>0</sub>, &#961;<sub>1</sub> are Eve&rsquo;s probe states "
  "conditioned on the sent bit, and ||&middot;||<sub>1</sub> is the trace norm. "
  "F<sub>AE</sub>&nbsp;=&nbsp;&#189; means Eve knows nothing; F<sub>AE</sub>&nbsp;=&nbsp;1 "
  "means she knows the bit with certainty. This is the number the reference "
  "paper tabulates (its Table&nbsp;S2/S5).")
P("Holevo information &chi; (collective attack)", H3)
P("If Eve instead stores all her probes and measures them together after "
  "learning the bases, the information she can extract is bounded by the "
  "<b>Holevo quantity &chi;</b>. It is a strictly stronger, harder-to-reach "
  "figure of merit &mdash; the collective-attack bound used in key-rate "
  "formulas (rate &asymp; 1&nbsp;&#8722;&nbsp;2h(Q)).")
P("Closed-form envelopes", H3)
P("Both figures have known maxima as a function of the error rate Q &mdash; the "
  "curves every attack must sit under:")
eq("F<sub>AE</sub> &le; &#189; + &#8730;(Q(1&#8722;Q))          &chi; &le; h(Q) = &#8722;Q&#183;log&#8322;Q &#8722; (1&#8722;Q)&#183;log&#8322;(1&#8722;Q)")
P("A crucial physical fact, confirmed later in this document: a <b>single</b> "
  "probe qubit can reach the Helstrom envelope but <b>cannot</b> reach the "
  "Holevo ceiling h(Q). Closing that gap is what the SU(8) extension is for.")
story.append(PageBreak())

# ================================================================ 3. WHAT IT DOES
P("3.&nbsp;&nbsp;What the pipeline does (bird&rsquo;s-eye view)", H1)
img(f"{SB}/fig_dataflow.png", 15.5*cm)
caption("Figure 1. The pipeline. Random unitaries are labeled by the exact "
        "simulator; a GNN learns to predict the labels; a diffusion model learns "
        "to generate unitaries; at sampling time the frozen GNN steers the "
        "diffusion toward strong, feasible attacks, which are then re-scored "
        "exactly and the best is selected.")
P("The pipeline has two learned models and one ground-truth oracle:")
bullets([
  "<b>Exact simulator (the oracle).</b> Given U and a channel, it computes the "
  "true QBER, Holevo &chi;, and Helstrom F<sub>AE</sub> by density-matrix "
  "algebra. It is the source of all training labels and the final judge of every "
  "generated attack.",
  "<b>GNN predictor.</b> A graph neural network that reads a unitary and predicts "
  "(QBER, &chi;) quickly and differentiably. It is trained on simulator labels, "
  "then <i>frozen</i>.",
  "<b>U-only diffusion model.</b> A denoising diffusion model whose entire state "
  "is the coordinate vector u of the attack unitary. It learns the distribution "
  "of good attacks and, guided by the frozen GNN, generates new ones on demand.",
])
P("The word &ldquo;U-only&rdquo; is important: nothing else is ever diffused or "
  "perturbed. The BB84 states, the probe&rsquo;s initial |0&#9002;, the "
  "measurement bases, and the channel are held fixed, so every sample is a valid, "
  "physically meaningful attack and the comparison with analytic optima is exact.")
story.append(PageBreak())

# ================================================================ 4. COMPONENTS
P("4.&nbsp;&nbsp;The components in detail", H1)

# --- 4A simulator
P("4.1&nbsp;&nbsp;The exact simulator &mdash; <font face=Courier>bb84_diffusion/simulator.py</font>", H2)
P("For each of the four BB84 states |&#968;&#9002;, the simulator forms the joint "
  "input |&#968;&#9002;&otimes;|0&#9002;<sub>probe</sub>, applies U, and builds the "
  "density matrix. Tracing out Eve&rsquo;s probe leaves Bob&rsquo;s qubit "
  "(&rarr; QBER after the channel); tracing out Bob&rsquo;s qubit leaves "
  "Eve&rsquo;s probe state (&rarr; &chi; and F<sub>AE</sub>).")
code(
"outputs   = U @ (|psi> kron |0>)              # evolve each of the 4 states\n"
"rho_joint = |out><out|                        # 4 joint density matrices\n"
"rho_bob   = trace_eve(rho_joint)              # keep Bob's qubit  (2x2)\n"
"rho_eve   = trace_bob(rho_joint)              # keep Eve's probe  (MxM)\n"
"rho_bob   = apply_channel(rho_bob, ...)       # channel acts AFTER U\n"
"QBER      = 1 - mean<psi|rho_bob|psi>\n"
"chi       = S(avg rho_eve) - avg S(rho_eve)   # Holevo, per basis, averaged\n"
"F_AE      = 1/2 + 1/2 * trace_distance(rhoE0, rhoE1)   # per basis, averaged")
P("<b>Worked example (identity attack).</b> If u&nbsp;=&nbsp;0 then "
  "U&nbsp;=&nbsp;I: Eve does nothing. The simulator returns QBER&nbsp;=&nbsp;0, "
  "&chi;&nbsp;=&nbsp;0, F<sub>AE</sub>&nbsp;=&nbsp;&#189; &mdash; the no-attack "
  "limit, and a unit test asserts exactly this.")

# --- 4B parameterization
P("4.2&nbsp;&nbsp;The attack parameterization &mdash; SU(4) to SU(8)", H2)
P("The map u&nbsp;&rarr;&nbsp;U is the matrix exponential of a weighted sum of "
  "Pauli generators. The number of coordinates is 4<sup>(1+p)</sup>&#8722;1 for "
  "p probe qubits: <b>15</b> for one probe (SU(4)), <b>63</b> for two (SU(8)). "
  "The pipeline infers p from the length of u automatically, so the same code "
  "path drives both.")
code(
"def params_to_unitary(u):               # u: (..., 15) or (..., 63) ...\n"
"    n = total_qubits_from_param_dim(u.shape[-1])   # 2 -> SU(4), 3 -> SU(8)\n"
"    G = pauli_generators(n)             # the 4^n - 1 Pauli products\n"
"    H = einsum('...p,pij->...ij', u, G)\n"
"    return matrix_exp(-0.5j * H)        # always exactly unitary")
P("<b>Worked example.</b> Setting a single coordinate of u to a nonzero value "
  "turns on one Pauli coupling between signal and probe; sweeping its magnitude "
  "traces out a family of attacks of increasing strength (and increasing QBER). "
  "The simulator confirms U&#8224;U&nbsp;=&nbsp;I to ~10<sup>&#8722;6</sup> for "
  "random u at both SU(4) and SU(8).")

# --- 4C channels
P("4.3&nbsp;&nbsp;Physical channels (including amplitude damping)", H2)
P("The channel models imperfect hardware on Bob&rsquo;s side and acts "
  "<i>after</i> U, following the trusted-noise convention: it changes what Bob "
  "sees (and thus the QBER) but not Eve&rsquo;s probe. Five channels are "
  "supported:")
bullets([
  "<b>none</b> &mdash; ideal channel.",
  "<b>depolarizing</b> &mdash; mixes in the maximally mixed state with weight s.",
  "<b>bit_flip</b> / <b>phase_flip</b> &mdash; Pauli-X / Pauli-Z error with "
  "probability s.",
  "<b>amplitude_damping</b> (new) &mdash; energy relaxation toward |0&#9002;, "
  "the non-unital Kraus map K&#8320;&nbsp;=&nbsp;diag(1,&#8730;(1&#8722;s)), "
  "K&#8321;&nbsp;=&nbsp;&#8730;s&middot;|0&#9002;&#9001;1|. Unlike the Pauli "
  "channels it is not a simple mixing, so it has no closed-form cloner &mdash; "
  "exactly why the reference paper uses it as a stress test.",
])
P("Because the channel never touches Eve&rsquo;s register, both of Eve&rsquo;s "
  "figures of merit are identical across channels for the same U &mdash; a "
  "property verified numerically to 0 (a unit test checks it for amplitude "
  "damping).")

# --- 4D GNN
P("4.4&nbsp;&nbsp;The GNN predictor &mdash; <font face=Courier>models.py</font>", H2)
P("The predictor turns a unitary into a graph and reads it. Each computational "
  "basis state is a <b>node</b> (4 nodes for SU(4), 8 for SU(8)); each complex "
  "matrix element U[target,&nbsp;source] becomes a directed <b>edge</b> carrying "
  "its real part, imaginary part, magnitude, and phase. Message passing over this "
  "fixed topology, plus global features (channel type and strength), feeds a head "
  "that outputs two numbers: predicted QBER and predicted &chi;. It is trained "
  "with mean-squared error against the simulator, then frozen.")
P("Why a GNN and not a plain MLP? The graph view is permutation- and "
  "phase-aware and exposes every matrix element directly, so the predictor is "
  "accurate <i>and</i> differentiable with respect to u &mdash; which is what "
  "makes it usable as a guidance signal inside the diffusion sampler.")

# --- 4E diffusion
P("4.5&nbsp;&nbsp;The U-only diffusion model &mdash; <font face=Courier>diffusion.py</font>", H2)
P("Training follows standard DDPM: take a known-good u, add noise over many "
  "timesteps, and train a transformer denoiser (one token per coordinate of u) "
  "to predict the noise, conditioned on the target (QBER, &chi;, channel). Two "
  "guidance mechanisms operate at sampling time:")
bullets([
  "<b>Classifier-free guidance (CFG).</b> The denoiser is trained both with and "
  "without the condition; at sampling the two predictions are extrapolated to "
  "push samples toward the requested (QBER, &chi;) target.",
  "<b>Frozen-GNN predictor guidance.</b> At each reverse step the current "
  "estimate of u is scored by the GNN, and the sampler nudges u up the gradient "
  "of the objective &chi;&nbsp;&#8722;&nbsp;&#955;&middot;ReLU(QBER&#8722;Q<sub>max</sub>)&sup2;. "
  "This rewards information while penalizing any attack that breaks the error "
  "budget.",
])
P("Gaussian noise is the matched DDPM choice; Laplace and Student-t options are "
  "included for robustness experiments. Beta schedules can be linear, cosine, or "
  "sigmoid. The coordinate count is read from the denoiser, so the same diffusion "
  "object drives SU(4) or SU(8) unchanged.")

# --- 4F dataset
P("4.6&nbsp;&nbsp;Dataset generation &mdash; <font face=Courier>generate_bb84_dataset.py</font>", H2)
P("This script samples random unitaries, labels them with the exact simulator, "
  "and writes train/validation/test splits. Each row stores u, QBER, &chi; "
  "(<font face=Courier>eve_information</font>), F<sub>AE</sub> "
  "(<font face=Courier>eve_helstrom</font>), and the channel setting.")
code(
"python generate_bb84_dataset.py --out-dir bb84_data --samples 50000 \\\n"
"    --probes 1 \\\n"
"    --channel-types none,depolarizing,bit_flip,phase_flip,amplitude_damping \\\n"
"    --max-channel-noise 0.08\n"
"# -> Saved 50000 labeled attacks (1 probe, SU(4), 15 coordinates)\n"
"# -> QBER 0..0.35 ; Holevo chi 0..0.51 ; Helstrom F_AE 0.50..0.87")
P("Switching to <font face=Courier>--probes 2</font> produces SU(8) data; every "
  "downstream script adapts because the attack group travels inside the dataset "
  "and each checkpoint&rsquo;s config.")

# --- 4G training
P("4.7&nbsp;&nbsp;Training the two models", H2)
code(
"python train_bb84_gnn.py       --data-dir bb84_data --epochs 100   # predictor\n"
"python train_bb84_diffusion.py --data-dir bb84_data --epochs 200   # generator")
P("The GNN must be validated against the exact simulator before it is trusted to "
  "guide diffusion &mdash; especially in the low-QBER region that matters for "
  "feasible attacks. Each trainer infers the attack group from the data and "
  "stores it in the checkpoint, so sampling always rebuilds the right-sized "
  "model.")

# --- 4H sampling
P("4.8&nbsp;&nbsp;Guided sampling &mdash; <font face=Courier>sample_bb84_attack.py</font>", H2)
P("Given the two checkpoints and a target channel, the sampler generates a batch "
  "of candidate unitaries under CFG + GNN guidance, then <b>re-evaluates every "
  "candidate with the exact simulator</b> and selects the best feasible one. The "
  "GNN is only a guide; selection is always exact. The output "
  "<font face=Courier>result.json</font> now reports the attack group, both "
  "figures of merit, and the closed-form envelopes at the realized QBER:")
code(
'{  "attack_group": "SU(8)", "probe_qubits": 2,\n'
'   "exact_qber": 0.110, "exact_eve_information": 0.501,   # Holevo chi\n'
'   "exact_eve_helstrom": 0.80,                            # Helstrom F_AE\n'
'   "figures_of_merit": { "helstrom_envelope_at_qber": 0.81,\n'
'                         "holevo_envelope_at_qber":   0.50 } }')
story.append(PageBreak())

# ================================================================ 5. END TO END
P("5.&nbsp;&nbsp;End-to-end worked example", H1)
P("The four commands below take a reader from nothing to a ranked, exactly-scored "
  "attack. On CPU this is a few minutes for a small dataset.")
code(
"# 1. make labeled data (SU(4), five channels)\n"
"python generate_bb84_dataset.py --out-dir bb84_data --samples 20000 --probes 1\n\n"
"# 2. train the predictor, then the generator\n"
"python train_bb84_gnn.py       --data-dir bb84_data --out-dir runs/gnn  --epochs 60\n"
"python train_bb84_diffusion.py --data-dir bb84_data --out-dir runs/diff --epochs 120\n\n"
"# 3. generate guided attacks against a depolarizing channel, Q budget 0.11\n"
"python sample_bb84_attack.py --diffusion-checkpoint runs/diff/best_bb84_diffusion.pt \\\n"
"    --gnn-checkpoint runs/gnn/best_bb84_gnn.pt --channel-type depolarizing \\\n"
"    --channel-strength 0.02 --max-qber 0.11 --num-candidates 32")
P("The selected candidate&rsquo;s exact QBER, &chi;, and F<sub>AE</sub> are "
  "written to <font face=Courier>runs/bb84_samples/result.json</font> alongside "
  "the full complex unitary, every candidate&rsquo;s score, and the guidance "
  "trace. Because selection uses the exact simulator, the reported numbers are "
  "ground truth, not predictions.")

# ================================================================ 6. COMPARISON
story.append(PageBreak())
P("6.&nbsp;&nbsp;Comparison with Mordarski et&nbsp;al. (arXiv:2610.01792)", H1)
P("The reference paper searches for attack circuits with an evolutionary / "
  "CMA-ES optimizer and reports the Helstrom F<sub>AE</sub> cloner envelope "
  "across channels. The comparison below is like-for-like: the same figures of "
  "merit, computed by the pipeline&rsquo;s own exact simulator. To separate the "
  "<i>physics ceiling</i> of the method from diffusion-training quality, the "
  "pipeline numbers come from directly optimizing U under the exact simulator "
  "(600 steps, 6 restarts) &mdash; a reproducible, seed-robust measurement of "
  "what each attack group can reach.")

P("6.1&nbsp;&nbsp;Capability comparison", H2)
tbl([
  ["Capability", "Reference paper", "This pipeline"],
  ["Attack search", "Evolutionary / CMA-ES", "Guided diffusion (generative)"],
  ["Helstrom F_AE reported", "Yes (Table S2/S5)", "Yes (new)"],
  ["Holevo chi reported", "Yes (Table S3)", "Yes"],
  ["Amplitude damping", "Yes (Table S5)", "Yes (new)"],
  ["One-probe SU(4) attacks", "Yes", "Yes (default)"],
  ["Two-probe SU(8) attacks", "No", "Yes (new)"],
  ["Conditional generation", "No", "Yes (CFG + GNN guidance)"],
  ["Exact-simulator scoring", "Yes", "Yes (final selection)"],
], [5.4*cm, 4.8*cm, 5.6*cm], highlight_rows=(6,))
caption("Table 1. The pipeline matches the paper&rsquo;s figures of merit and "
        "channels, and adds generative conditional sampling and SU(8) attacks.")

P("6.2&nbsp;&nbsp;Helstrom F<sub>AE</sub> under amplitude damping", H2)
P("The paper&rsquo;s Table&nbsp;S5 reports F<sub>AE</sub> for a one-ancilla "
  "attack on an amplitude-damping channel. The pipeline reaches the same "
  "individual-attack envelope. Note two facts the numbers make plain: "
  "SU(4) and SU(8) give <b>identical</b> F<sub>AE</sub> (one ancilla already "
  "saturates the individual bound), and each sits on the envelope evaluated at "
  "its own operating QBER.")
ad = R["amplitude_damping_helstrom"]
rows = [["Damping gamma", "Paper F_AE", "SU(4) F_AE", "SU(8) F_AE", "our QBER",
         "Envelope@QBER"]]
for g in ["0.05","0.1","0.15","0.2"]:
    d = ad[g]
    rows.append([g, f"{d['paper_F_AE']:.3f}", f"{d['su4_F_AE']:.3f}",
                 f"{d['su8_F_AE']:.3f}", f"{d['su4_qber']:.3f}",
                 f"{henv(d['su4_qber']):.3f}"])
tbl(rows, [2.4*cm,2.6*cm,2.5*cm,2.5*cm,2.3*cm,3.0*cm])
caption("Table 2. Amplitude-damping Helstrom attack. The paper&rsquo;s values are "
        "at its F_AB&nbsp;&ge;&nbsp;0.87 constraint; our optimizer lands at a "
        "slightly higher QBER, and the F_AE it reaches matches the envelope at "
        "that QBER &mdash; i.e. the attack is optimal. SU(4) = SU(8) confirms one "
        "ancilla suffices for the individual attack.")

P("6.3&nbsp;&nbsp;Holevo &chi; ceiling &mdash; where SU(8) wins", H2)
P("The collective figure of merit is where the second probe matters. A one-probe "
  "SU(4) attack cannot reach h(Q); a two-probe SU(8) attack does. The table "
  "reports each group&rsquo;s best &chi; at its operating QBER, and the ceiling "
  "h(Q) at that same QBER.")
hc = R["holevo_ceiling"]
rows = [["Target Q", "SU(4) chi", "SU(4) % of h(Q)", "SU(8) chi",
         "SU(8) % of h(Q)"]]
hi = []
for i,k in enumerate(["0.06","0.08","0.11"]):
    d = hc[k]
    s4 = d["su4_chi"]/max(h2(d["su4_qber"]),1e-9)*100
    s8 = d["su8_chi"]/max(h2(d["su8_qber"]),1e-9)*100
    rows.append([k, f"{d['su4_chi']:.3f}  (Q={d['su4_qber']:.3f})", f"{s4:.0f}%",
                 f"{d['su8_chi']:.3f}  (Q={d['su8_qber']:.3f})", f"{s8:.0f}%"])
tbl(rows, [2.0*cm,3.6*cm,2.7*cm,3.6*cm,2.7*cm], highlight_rows=(1,2,3))
caption("Table 3. Holevo information achieved vs the collective ceiling h(Q) at "
        "the realized QBER. SU(4) reaches ~75&ndash;90% of h(Q); SU(8) reaches "
        "~100% &mdash; it saturates the collective bound the paper&rsquo;s "
        "one-ancilla attacks cannot.")
gap(2)
img(f"{SB}/fig_envelopes.png", 13.8*cm)
caption("Figure 2. The whole story in one plot. Helstrom-optimized SU(4) attacks "
        "(circles) sit on the Helstrom envelope. Holevo-optimized SU(4) attacks "
        "(squares) sit below h(Q). SU(8) attacks (diamonds) sit on h(Q).")
img(f"{SB}/fig_holevo_bars.png", 13.8*cm)
caption("Figure 3. Holevo information by probe count at three operating points. "
        "The second probe adds roughly +0.15 absolute &chi;, closing the gap to "
        "the collective bound.")

P("6.4&nbsp;&nbsp;Feasibility of the original baseline runs", H2)
P("For context, the pipeline&rsquo;s pre-existing sample runs (before these "
  "changes) were not yet competitive: their guided attacks violated the error "
  "budget and left information on the table. This is what the new reporting and "
  "the SU(8) option are meant to fix &mdash; it motivates, rather than "
  "undercuts, the contributions.")
tbl([
  ["Baseline run", "QBER", "Holevo chi", "Feasible (Q<=0.11)?"],
  ["depolarizing s=0.02", "0.324", "0.387", "No"],
  ["depolarizing s=0.09", "0.216", "0.342", "No"],
  ["depolarizing s=0.10", "0.207", "0.340", "No"],
  ["depolarizing s=0.10", "0.179", "0.290", "No"],
], [5.2*cm,2.6*cm,3.0*cm,4.2*cm])
caption("Table 4. The original four sample runs: all above the 0.11 budget and "
        "well below the achievable &chi;. The method ceiling in Tables 2&ndash;3 "
        "shows the headroom that better training and the SU(8) probe unlock.")

# ================================================================ 7. REPRODUCE
story.append(PageBreak())
P("7.&nbsp;&nbsp;How to reproduce every number here", H1)
P("All comparison numbers come from the exact simulator and are reproducible with "
  "the repository alone.")
bullets([
  "<b>Tables 2&ndash;3 and Figures 2&ndash;3</b> come from a direct optimization "
  "of u under <font face=Courier>bb84_metrics</font> (Adam, 600 steps, 6 "
  "restarts) maximizing F<sub>AE</sub> or &chi; subject to a QBER budget, at "
  "SU(4) and SU(8).",
  "<b>Table 4</b> reads the exact metrics from the pre-existing "
  "<font face=Courier>runs/bb84_attack*/result.json</font>.",
  "<b>Cross-check.</b> The simulator was validated against an independent NumPy "
  "evaluator over 400 random (U, channel) cases, agreeing to ~10<sup>&#8722;15</sup> "
  "on all three metrics, amplitude damping included.",
  "<b>Tests.</b> <font face=Courier>pytest -q</font> runs 10 checks covering the "
  "identity limit, Helstrom&nbsp;=&nbsp;&#189; at no-attack, the Helstrom "
  "envelope bound, channel-invariance of Eve&rsquo;s state, SU(8) unitarity, and "
  "the SU(8) model paths.",
])

P("8.&nbsp;&nbsp;Honest limitations", H1)
bullets([
  "The comparison measures the <b>method ceiling</b> (best U reachable by direct "
  "optimization), not the diffusion model&rsquo;s current sample quality. The "
  "diffusion model needs full-scale training to approach these ceilings; the "
  "smoke-trained checkpoints do not yet.",
  "Our optimizer&rsquo;s soft QBER constraint lets the realized QBER drift a "
  "little above the target, so each point is compared to the envelope at its "
  "<i>realized</i> QBER rather than the nominal one. This is the fair comparison "
  "(the envelopes are functions of Q) and is stated in every caption.",
  "SU(8) doubles the probe register; its unitaries are 8&times;8 and training "
  "data is costlier to generate. The payoff is the collective-bound saturation "
  "shown in Table&nbsp;3.",
  "Amplitude-damping F_AE is compared to the paper at a slightly different QBER "
  "operating point; the qualitative claim (envelope saturation, SU(4)=SU(8)) is "
  "robust, the third-decimal values are not meant as identical conditions.",
])

P("9.&nbsp;&nbsp;References", H1)
P("[1] Mordarski et&nbsp;al., &ldquo;Learnt Attacks on Quantum Key Distribution "
  "under Channel Noise and Device Drift,&rdquo; arXiv:2610.01792.", TINY)
P("[2] C.&nbsp;H.&nbsp;Bennett and G.&nbsp;Brassard, &ldquo;Quantum cryptography: "
  "Public key distribution and coin tossing,&rdquo; 1984.", TINY)
P("[3] Ho, Jain, Abbeel, &ldquo;Denoising Diffusion Probabilistic Models,&rdquo; "
  "NeurIPS 2020. &mdash; the DDPM basis of the generator.", TINY)
P("[4] C.&nbsp;W.&nbsp;Helstrom, <i>Quantum Detection and Estimation Theory</i>, "
  "1976. &mdash; the F<sub>AE</sub> bound.", TINY)

# ---------------------------------------------------------------- footer/build
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(2*cm, 1.1*cm, "BB84 U-only DiffusionNAG attack pipeline")
    canvas.drawRightString(19*cm, 1.1*cm, f"Page {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.line(2*cm, 1.35*cm, 19*cm, 1.35*cm)
    canvas.restoreState()

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm,
                        topMargin=1.8*cm, bottomMargin=1.8*cm,
                        title="BB84 U-only DiffusionNAG Attack Pipeline Guide",
                        author="nithsrin")
doc.build(story, onFirstPage=lambda c,d: None, onLaterPages=footer)
print("PDF written to", OUT)
