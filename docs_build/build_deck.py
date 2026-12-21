"""Editable faculty presentation (PPTX) for the BB84 U-only DiffusionNAG project."""
import json, math
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image as PILImage

OUT = "/tmp/claude-0/s/545796486186/scratchpad/deliverables"
FIG = f"{OUT}/figs"
R = json.load(open(f"{OUT}/ceiling_results.json"))
S = json.load(open(f"{OUT}/su8_sweep_summary.json"))
def h2(q): return 0.0 if q<=0 or q>=1 else -q*math.log2(q)-(1-q)*math.log2(1-q)

INK=RGBColor(0x1b,0x1b,0x2f); ACCENT=RGBColor(0x4b,0x3f,0x9e)
ACC2=RGBColor(0xc1,0x44,0x0e); GREEN=RGBColor(0x1b,0x7a,0x4b)
GREY=RGBColor(0x8a,0x8a,0x99); LIGHT=RGBColor(0xec,0xea,0xf6)
LIGHT2=RGBColor(0xf6,0xec,0xe6); WHITE=RGBColor(0xff,0xff,0xff); DARKBG=RGBColor(0x14,0x14,0x24)

prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
BLANK=prs.slide_layouts[6]
SW,SH=prs.slide_width,prs.slide_height

def slide(): return prs.slides.add_slide(BLANK)
def rect(s,l,t,w,h,fill,line=None):
    sp=s.shapes.add_shape(1,l,t,w,h); sp.fill.solid(); sp.fill.fore_color.rgb=fill
    if line is None: sp.line.fill.background()
    else: sp.line.color.rgb=line; sp.line.width=Pt(0.75)
    sp.shadow.inherit=False; return sp
def txt(s,l,t,w,h,runs,align=PP_ALIGN.LEFT,anchor=MSO_ANCHOR.TOP,sp_after=4,line_sp=1.06):
    tb=s.shapes.add_textbox(l,t,w,h); tf=tb.text_frame; tf.word_wrap=True
    tf.vertical_anchor=anchor
    if isinstance(runs,str): runs=[[(runs,{})]]
    for i,para in enumerate(runs):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align; p.space_after=Pt(sp_after); p.line_spacing=line_sp
        if isinstance(para,tuple): para=[para]
        for seg,opt in para:
            r=p.add_run(); r.text=seg; f=r.font
            f.size=Pt(opt.get("size",18)); f.name="Calibri"
            f.color.rgb=opt.get("color",INK); f.bold=opt.get("bold",False); f.italic=opt.get("italic",False)
        if para and isinstance(para[0],tuple):
            bl=para[0][1].get("bullet")
            if bl: p.text=""  # unused
    return tb
def bullets(s,l,t,w,h,items,size=17,color=INK,gap=7):
    tb=s.shapes.add_textbox(l,t,w,h); tf=tb.text_frame; tf.word_wrap=True
    for i,it in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.space_after=Pt(gap); p.line_spacing=1.05
        lvl=0
        if isinstance(it,tuple): it,lvl=it
        p.level=lvl
        segs=it if isinstance(it,list) else [(it,{})]
        first=True
        for seg,opt in segs:
            r=p.add_run()
            r.text=("\u2022  " if (first and lvl==0) else ("\u2013  " if first and lvl==1 else ""))+seg
            first=False
            f=r.font; f.size=Pt(opt.get("size",size)); f.name="Calibri"
            f.color.rgb=opt.get("color",color); f.bold=opt.get("bold",False); f.italic=opt.get("italic",False)
    return tb
def pic(s,path,l,t,w):
    iw,ih=PILImage.open(path).size
    return s.shapes.add_picture(path,l,t,width=w,height=Emu(int(w*ih/iw)))
def pic_h(s,path,l,t,h):
    iw,ih=PILImage.open(path).size
    return s.shapes.add_picture(path,l,t,height=h,width=Emu(int(h*iw/ih)))

def header(s,n,title):
    rect(s,0,0,SW,Inches(1.05),ACCENT)
    rect(s,0,Inches(1.05),SW,Pt(3),ACC2)
    txt(s,Inches(0.5),Inches(0.12),Inches(11.5),Inches(0.8),
        [[(title,{"size":27,"bold":True,"color":WHITE})]],anchor=MSO_ANCHOR.MIDDLE)
    txt(s,Inches(12.3),Inches(0.12),Inches(0.8),Inches(0.8),
        [[(str(n),{"size":15,"bold":True,"color":LIGHT})]],align=PP_ALIGN.RIGHT,anchor=MSO_ANCHOR.MIDDLE)
def foot(s):
    txt(s,Inches(0.5),Inches(7.05),Inches(9),Inches(0.4),
        [[("BB84 U-only DiffusionNAG  \u2014  benchmarked against Mordarski et al. (arXiv:2610.01792)",
           {"size":9,"color":GREY})]])

def tableflow(s,data,l,t,w,colw,accent=ACCENT,light=LIGHT,fs=12,hfs=12,rh=0.34):
    rows=len(data); cols=len(data[0])
    gt=s.shapes.add_table(rows,cols,l,t,w,Inches(rh*rows)).table
    for j,cw in enumerate(colw): gt.columns[j].width=Inches(cw)
    # disable default styling banding by setting fills manually
    gt.first_row=True; gt.horz_banding=False
    for i in range(rows):
        gt.rows[i].height=Inches(rh)
        for j in range(cols):
            c=gt.cell(i,j); c.margin_left=Inches(0.07); c.margin_right=Inches(0.05)
            c.margin_top=Inches(0.02); c.margin_bottom=Inches(0.02); c.vertical_anchor=MSO_ANCHOR.MIDDLE
            if i==0: c.fill.solid(); c.fill.fore_color.rgb=accent
            else: c.fill.solid(); c.fill.fore_color.rgb=(WHITE if i%2 else light)
            tf=c.text_frame; tf.word_wrap=True; p=tf.paragraphs[0]; p.alignment=PP_ALIGN.LEFT
            r=p.add_run(); r.text=str(data[i][j]); f=r.font; f.name="Calibri"
            f.size=Pt(hfs if i==0 else fs)
            f.bold=(i==0); f.color.rgb=(WHITE if i==0 else INK)
    return gt

# ============================================================ 1. TITLE
s=slide(); rect(s,0,0,SW,SH,DARKBG)
rect(s,0,Inches(2.78),SW,Pt(3),ACC2)
txt(s,Inches(0.9),Inches(1.05),Inches(11.5),Inches(1.6),
    [[("Generative Design of BB84",{"size":44,"bold":True,"color":WHITE})],
     [("Eavesdropping Attacks",{"size":44,"bold":True,"color":WHITE})]])
txt(s,Inches(0.9),Inches(2.92),Inches(11.5),Inches(0.9),
    [[("A U-only DiffusionNAG pipeline, benchmarked against Mordarski et al. (arXiv:2610.01792)",
       {"size":20,"color":LIGHT,"italic":True})]])
txt(s,Inches(0.9),Inches(4.1),Inches(11.5),Inches(2.2),
    [[("What we built:  ",{"size":18,"bold":True,"color":WHITE}),
      ("a diffusion model that generates Eve's attack unitary U, scored by an exact quantum simulator.",{"size":18,"color":LIGHT})],
     [("Three upgrades:  ",{"size":18,"bold":True,"color":WHITE}),
      ("two figures of merit (Helstrom F_AE + Holevo chi), amplitude damping, and SU(8) two-probe scaling.",{"size":18,"color":LIGHT})],
     [("Key result:  ",{"size":18,"bold":True,"color":GREEN if False else RGBColor(0x6f,0xcf,0x97)}),
      ("SU(8) saturates the collective Holevo ceiling that one probe cannot reach.",{"size":18,"color":LIGHT})]],sp_after=10)
txt(s,Inches(0.9),Inches(6.45),Inches(11.5),Inches(0.7),
    [[("Nithish Sriram Srinivasan",{"size":15,"bold":True,"color":LIGHT})],
     [("Technical report prepared for faculty review  \u00b7  21 December 2026",{"size":12,"color":GREY})]],sp_after=2)

# ============================================================ 2. PROBLEM
s=slide(); header(s,2,"The problem: BB84 and Eve's attack"); foot(s)
bullets(s,Inches(0.5),Inches(1.4),Inches(7.0),Inches(5.3),[
    [("BB84",{"bold":True}),(" sends one qubit per round in one of two conjugate bases (Z or X).",{})],
    [("Eve",{"bold":True}),(" interposes a unitary ",{}),("U",{"italic":True}),
     (" coupling the signal qubit to a probe register |0...0>.",{})],
    "She forwards the signal to Bob and keeps the probe to extract key information.",
    [("Only U and the probe size are free \u2014 so the attack lives on a smooth manifold of unitaries.",{"bold":True,"color":ACCENT})],
    [("Two numbers summarise a round:",{"bold":True})],
    ([("QBER (Q): the disturbance Alice & Bob can measure \u2014 the budget Eve must respect.",{})],1),
    ([("Eve's information: how much the probe reveals about the key bit.",{})],1),
],size=17,gap=9)
box=rect(s,Inches(7.9),Inches(1.6),Inches(4.9),Inches(4.4),LIGHT); box.line.color.rgb=ACCENT; box.line.width=Pt(1)
txt(s,Inches(8.1),Inches(1.8),Inches(4.5),Inches(4.1),[
    [("Why diffusion fits",{"size":19,"bold":True,"color":ACCENT})],
    [("U(u) = exp(-i/2 \u03a3 u_j P_j)",{"size":15,"bold":True})],
    [("P_j = Pauli products on (signal \u2297 probes)",{"size":13,"color":INK})],
    [(" ",{"size":6})],
    [("param_dim = 4^(1+n_probe) \u2212 1",{"size":15,"bold":True})],
    [("\u2022  1 probe \u2192 SU(4), 15 coordinates",{"size":14})],
    [("\u2022  2 probes \u2192 SU(8), 63 coordinates",{"size":14})],
    [(" ",{"size":6})],
    [("A generative model can learn to sample good U's directly.",{"size":14,"italic":True,"color":INK})],
],sp_after=7)

# ============================================================ 3. PAPER
s=slide(); header(s,3,"What the reference paper does (our benchmark)"); foot(s)
bullets(s,Inches(0.5),Inches(1.4),Inches(12.3),Inches(3.0),[
    [("Mordarski et al. (arXiv:2610.01792)",{"bold":True}),
     (" study machine-learned eavesdropping on BB84.",{})],
    [("Attack model:",{"bold":True}),(" Eve applies a unitary coupling signal + probe, scored by exact simulation \u2014 the same physics we use.",{})],
    [("Headline metric:",{"bold":True}),(" the Helstrom-type Eve fidelity F_AE (their Table S2).",{})],
    [("Channels:",{"bold":True}),(" several noise channels incl. amplitude damping vs strength \u03b3 (Table S5).",{})],
    [("Synthesis:",{"bold":True}),(" the attack unitary is learned/optimised, not a textbook closed form.",{})],
],size=17,gap=10)
box=rect(s,Inches(0.5),Inches(4.9),Inches(12.3),Inches(1.7),LIGHT2); box.line.color.rgb=ACC2; box.line.width=Pt(1)
txt(s,Inches(0.8),Inches(5.05),Inches(11.7),Inches(1.4),[
    [("The paper is our benchmark, not our method.",{"size":19,"bold":True,"color":ACC2})],
    [("We reproduce its numbers as a correctness check, then ask a new question: can a diffusion model generate "
      "these attacks, and does a second probe close the gap between the individual and collective bounds?",{"size":16,"color":INK})],
],sp_after=6)

# ============================================================ 4. OUR IDEA / PIPELINE
s=slide(); header(s,4,"Our design: the U-only DiffusionNAG pipeline"); foot(s)
pic(s,f"{FIG}/fig_dataflow.png",Inches(0.6),Inches(1.35),Inches(7.4))
bullets(s,Inches(8.2),Inches(1.5),Inches(4.9),Inches(5.0),[
    [("Exact simulator",{"bold":True,"color":ACCENT}),(" \u2014 ground truth for QBER, chi, F_AE.",{})],
    [("Dataset generator",{"bold":True,"color":ACCENT}),(" \u2014 30k labeled SU(8) attacks, 5 channels.",{})],
    [("GNN predictor",{"bold":True,"color":GREEN}),(" \u2014 edge-aware graph net; QBER MAE ~0.026.",{})],
    [("U-only DDPM",{"bold":True,"color":ACC2}),(" \u2014 transformer denoiser, 1 token/coordinate, CFG.",{})],
    [("Guided sampler",{"bold":True,"color":ACCENT}),(" \u2014 CFG + frozen-GNN guidance, then exact re-scoring.",{})],
],size=15,gap=11)

# ============================================================ 5. APPLE TO APPLE
s=slide(); header(s,5,"Apple-to-apple: what is held identical"); foot(s)
tableflow(s,[
    ["Dimension","Held identical to the paper"],
    ["Attack physics","Eve = unitary U on signal qubit + probe; probe kept, signal to Bob"],
    ["Scoring","Exact state simulation; no approximation in the figures of merit"],
    ["Helstrom F_AE","Same individual-attack fidelity the paper reports"],
    ["Channels","Same channel family, including amplitude damping across strengths"],
    ["Operating point","Reported at matched QBER so chi and F_AE compare like-for-like"],
    ["Benchmark target","Paper's amplitude-damping F_AE (Table S5) reproduced as a check"],
],Inches(0.5),Inches(1.5),Inches(12.3),[3.6,8.7],fs=15,hfs=15,rh=0.62)

# ============================================================ 6. DIFFERENCES
s=slide(); header(s,6,"Differences: what is new here"); foot(s)
tableflow(s,[
    ["Dimension","Reference paper","This work"],
    ["How U is obtained","Learned / optimised attack","Generative diffusion (U-only DDPM) + exact re-scoring"],
    ["Primary metric","Helstrom F_AE","Both F_AE and Holevo chi (collective)"],
    ["Guidance","\u2014","Classifier-free + frozen-GNN predictor guidance"],
    ["Probe register","Single probe","SU(4) one probe and SU(8) two probes (15 vs 63 params)"],
    ["Collective bound","Not the focus","SU(8) saturates chi = h(Q); one probe cannot"],
    ["Artifacts","\u2014","Reproducible pipeline, trained models, ceiling study"],
],Inches(0.5),Inches(1.5),Inches(12.3),[2.9,4.0,5.4],accent=ACC2,light=LIGHT2,fs=14,hfs=14,rh=0.6)
txt(s,Inches(0.5),Inches(6.3),Inches(12.3),Inches(0.8),[
    [("In one line:  ",{"size":16,"bold":True,"color":ACC2}),
     ("the paper optimises an attack and reports the individual bound; we generate attacks, report both bounds, "
      "and use a second probe to reach the collective ceiling.",{"size":16,"color":INK})]])

# ============================================================ 7. TWO FOM / PHYSICS
s=slide(); header(s,7,"Two figures of merit \u2014 and why SU(8)"); foot(s)
c1=rect(s,Inches(0.5),Inches(1.4),Inches(6.0),Inches(5.3),LIGHT2); c1.line.color.rgb=ACC2; c1.line.width=Pt(1)
txt(s,Inches(0.75),Inches(1.6),Inches(5.55),Inches(5.0),[
    [("Helstrom F_AE  (individual)",{"size":20,"bold":True,"color":ACC2})],
    [("Best single-shot guess of the key bit from the probe.",{"size":15})],
    [("Envelope:  F_AE \u2264 1/2 + \u221a(Q(1\u2212Q))",{"size":16,"bold":True})],
    [("Saturable with ONE probe.",{"size":15,"italic":True})],
    [(" ",{"size":8})],
    [("\u2192 F_AE is an individual-attack quantity; the second probe adds nothing.",{"size":15,"color":INK})],
],sp_after=9)
c2=rect(s,Inches(6.8),Inches(1.4),Inches(6.0),Inches(5.3),LIGHT); c2.line.color.rgb=ACCENT; c2.line.width=Pt(1)
txt(s,Inches(7.05),Inches(1.6),Inches(5.55),Inches(5.0),[
    [("Holevo chi  (collective)",{"size":20,"bold":True,"color":ACCENT})],
    [("Bounds what Eve learns from many copies collectively.",{"size":15})],
    [("Ceiling:  chi \u2264 h(Q)  (binary entropy)",{"size":16,"bold":True})],
    [("A single probe qubit CANNOT saturate it.",{"size":15,"italic":True})],
    [(" ",{"size":8})],
    [("\u2192 needs a second probe (SU(8)) to carry the collective information and reach h(Q).",{"size":15,"color":INK})],
],sp_after=9)

# ============================================================ 8. RESULT envelopes
s=slide(); header(s,8,"Result: exact ceilings \u2014 one probe vs two"); foot(s)
pic_h(s,f"{FIG}/fig_envelopes.png",Inches(0.6),Inches(1.3),Inches(5.6))
bullets(s,Inches(7.6),Inches(1.7),Inches(5.4),Inches(4.8),[
    [("SU(4) F_AE",{"bold":True,"color":ACC2}),(" lands exactly on the Helstrom envelope.",{})],
    [("SU(4) chi",{"bold":True,"color":GREY}),(" falls 0.10\u20130.15 BELOW the h(Q) ceiling.",{})],
    [("SU(8) chi",{"bold":True,"color":GREEN}),(" reaches h(Q) to a few thousandths.",{})],
    [(" ",{"size":8})],
    [("By exact optimisation, the second probe is exactly what closes the collective gap.",{"italic":True,"color":INK})],
],size=16,gap=11)

# ============================================================ 9. RESULT holevo bars + table
s=slide(); header(s,9,"Result: the SU(8) probe closes the Holevo gap"); foot(s)
pic(s,f"{FIG}/fig_holevo_bars.png",Inches(0.5),Inches(1.35),Inches(7.3))
hc=R["holevo_ceiling"]
data=[["Q","SU(4) chi","SU(8) chi","h(Q)"]]
for k in hc:
    r=hc[k]; data.append([k,f"{r['su4_chi']:.3f}",f"{r['su8_chi']:.3f}",f"{h2(r['su8_qber']):.3f}"])
tableflow(s,data,Inches(8.1),Inches(1.7),Inches(4.8),[1.2,1.3,1.3,1.0],accent=GREEN,fs=14,hfs=14,rh=0.5)
txt(s,Inches(8.1),Inches(4.2),Inches(4.8),Inches(2.3),[
    [("SU(8) chi \u2248 h(Q)",{"size":18,"bold":True,"color":GREEN})],
    [("at the attack's own operating point, while SU(4) trails.",{"size":15})],
    [("Chi compared to h(Q) at achieved QBER (apples-to-apples).",{"size":13,"italic":True,"color":GREY})],
],sp_after=8)

# ============================================================ 10. BENCHMARK vs paper
s=slide(); header(s,10,"Benchmark vs the paper: amplitude damping"); foot(s)
pic(s,f"{FIG}/fig_benchmark.png",Inches(0.5),Inches(1.4),Inches(7.2))
ad=R["amplitude_damping_helstrom"]
data=[["\u03b3","Paper","Ours","\u0394"]]
for g in sorted(ad.keys(),key=float):
    r=ad[g]; data.append([g,f"{r['paper_F_AE']:.3f}",f"{r['su4_F_AE']:.3f}",f"+{r['su4_F_AE']-r['paper_F_AE']:.3f}"])
tableflow(s,data,Inches(8.1),Inches(1.7),Inches(4.8),[1.2,1.2,1.2,1.2],accent=ACC2,light=LIGHT2,fs=14,hfs=14,rh=0.5)
txt(s,Inches(8.1),Inches(4.6),Inches(4.8),Inches(2.0),[
    [("Our exactly optimised F_AE meets or exceeds the paper at every damping strength.",{"size":15,"color":INK})],
    [("F_AE unchanged SU(4)=SU(8) \u2014 a one-probe quantity.",{"size":13,"italic":True,"color":GREY})],
],sp_after=8)

# ============================================================ 11. SAMPLER
s=slide(); header(s,11,"The trained guided sampler"); foot(s)
pic(s,f"{FIG}/fig_sampler.png",Inches(0.5),Inches(1.35),Inches(7.4))
bullets(s,Inches(8.1),Inches(1.6),Inches(4.9),Inches(5.0),[
    [("The DDPM + GNN guidance learns the high-information manifold.",{})],
    [("Generated SU(8) attacks reach ",{}),("82\u201394% of h(Q)",{"bold":True,"color":GREEN}),
     (" \u2014 well past the one-probe gap.",{})],
    [("But the QBER constraint is soft:",{"bold":True,"color":ACC2})],
    ([("top-chi samples drift to Q\u22480.15\u20130.21.",{})],1),
    [("So ceiling-saturation under a hard Q\u22640.11 budget is still an optimiser result, not pure sampling (yet).",{"italic":True})],
],size=15,gap=10)

# ============================================================ 12. LIMITATIONS
s=slide(); header(s,12,"Honest limitations"); foot(s)
bullets(s,Inches(0.5),Inches(1.5),Inches(12.3),Inches(5.0),[
    [("Ceiling saturation is an optimiser result.",{"bold":True,"color":ACC2}),
     (" The clean chi=h(Q) comes from exact optimisation; the sampler reaches 82\u201394% but overshoots QBER. "
      "Closing it is guidance tuning (stronger penalty / tighter CFG / rejection pass), not a modelling limit.",{})],
    [("Scope.",{"bold":True}),(" Single-round intercept attacks with up to two probe qubits; many-round collective "
      "attacks and larger registers are future work.",{})],
    [("Benchmark caveat.",{"bold":True}),(" Paper numbers are reproduced from its reported tables; exact parity would "
      "need its released code and seeds.",{})],
],size=18,gap=16)

# ============================================================ 13. CONCLUSION
s=slide(); rect(s,0,0,SW,SH,DARKBG); rect(s,0,Inches(1.62),SW,Pt(3),ACC2)
txt(s,Inches(0.9),Inches(0.55),Inches(11.5),Inches(1.0),
    [[("Takeaways",{"size":40,"bold":True,"color":WHITE})]])
bullets(s,Inches(0.9),Inches(1.9),Inches(11.6),Inches(4.4),[
    [("A U-only diffusion model, grounded by an exact simulator, is a workable way to design BB84 attacks.",{"color":LIGHT})],
    [("Reporting both FOMs makes the physics explicit:",{"color":LIGHT,"bold":True})],
    ([("Helstrom F_AE is a one-probe quantity \u2014 our attacks saturate it and beat the paper on amplitude damping.",{"color":LIGHT})],1),
    ([("Holevo chi needs a second probe \u2014 SU(8) reaches the h(Q) ceiling that SU(4) cannot.",{"color":LIGHT})],1),
    [("The trained generator already learns the high-information manifold; tightening it to the ceiling under a hard "
      "QBER budget is the natural next step.",{"color":LIGHT})],
],size=19,gap=14)
txt(s,Inches(0.9),Inches(6.6),Inches(11.6),Inches(0.6),
    [[("Code & data:  github.com/nithsrin-arch/Quantum-Diffusion-NAG-BB84-U-only",{"size":14,"color":GREY})]])

prs.save(f"{OUT}/BB84_Presentation.pptx")
print("deck written:",f"{OUT}/BB84_Presentation.pptx","slides:",len(prs.slides._sldIdLst))
