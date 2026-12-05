"""Build HW4_Report.pdf (ReportLab, same style as the HW 2-3 reports).

    pip install reportlab; python docs/lm_from_scratch_part4/build_report.py docs/lm_from_scratch_part4
"""
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

D = Path(sys.argv[1])
FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVI", FD + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DVBI", FD + "DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFont(TTFont("DVM", FD + "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVBI")

ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=8.6, leading=11.2, spaceAfter=3)
SM = ParagraphStyle("sm", parent=B, fontSize=7.4, leading=9.2)
CAP = ParagraphStyle("cap", parent=B, fontSize=7.4, leading=9, alignment=TA_CENTER, textColor=colors.HexColor("#333333"),
                     spaceAfter=6)
H1 = ParagraphStyle("h1", parent=B, fontName="DVB", fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=3)
H2 = ParagraphStyle("h2", parent=B, fontName="DVB", fontSize=9.4, leading=12, spaceBefore=4, spaceAfter=2)
T = ParagraphStyle("t", parent=B, fontName="DVB", fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=2)
ST = ParagraphStyle("st", parent=B, fontSize=8, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
TC = ParagraphStyle("tc", parent=B, fontSize=7.3, leading=8.8, spaceAfter=0)
TCB = ParagraphStyle("tcb", parent=TC, fontName="DVB")

W = letter[0] - 1.3 * inch


def p(t, s=B):
    return Paragraph(t, s)


def bullets(items):
    return ListFlowable([ListItem(p(t), leftIndent=10, value="•") for t in items], bulletType="bullet",
                        leftIndent=10, bulletFontName="DV", bulletFontSize=7, start="•")


def table(rows, widths=None, cap=None, hl=(), split=False):
    data = [[Paragraph(str(c), TCB if i == 0 else TC) for c in r] for i, r in enumerate(rows)]
    if widths:
        widths = [w * W for w in widths]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for r in hl:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e8eef7")))
    t.setStyle(TableStyle(st))
    out = [t]
    if cap:
        out += [Spacer(1, 2), p(cap, CAP)]
    return out if split else KeepTogether(out)


def fig(name, width, cap):
    from reportlab.lib.utils import ImageReader
    path = str(D / "figures" / name)
    iw, ih = ImageReader(path).getSize()
    w = width * W
    return KeepTogether([Image(path, width=w, height=w * ih / iw), p(cap, CAP)])


def footer(c, doc):
    c.saveState()
    c.setFont("DV", 7.5)
    c.drawCentredString(letter[0] / 2, 0.45 * inch, f"Page {doc.page}")
    c.restoreState()


S = []
S += [p("HW 4 — Parameter Golf on a Laptop: Ablation, Leave-One-Out and Bytes (Parts 4–5)", T),
      p('Code, configs and figures: <link href="https://github.com/hassaanmuzammil/DeepDataMiningLearning/tree/lm-from-scratch-part4" '
        'color="blue">github.com/hassaanmuzammil/DeepDataMiningLearning</link> (branch lm-from-scratch-part4, '
        'docs/lm_from_scratch_part4)', ST), Spacer(1, 6)]

# ------------------------------------------------------------------ 1
S += [p("1. Question, hypotheses and setup", H1),
      p("<b>Challenge.</b> Lowest validation bits-per-byte (bpb) with a compressed artifact of at most <b>6.5 MB</b>, "
        "trained on no more than the <font name='DVM'>laptop/L5_golf_mini.yaml</font> budget (41M tokens), evaluated on the "
        "first 2,097,152 validation tokens; sliding-window evaluation allowed, no training on validation data. "
        "<b>Questions:</b> (1) which techniques help <i>alone</i> at this budget, including two ideas that are not in the "
        "tutorial; (2) do their effects add up when stacked (leave-one-out); (3) how small can the final model be stored, "
        "and at what cost in bpb. <b>Hypotheses</b> (fixed before running): sliding-window evaluation is the largest lever; "
        "the tutorial's laptop wins (LeakyReLU², depth recurrence, value residual) reproduce; lab-scale optimizer tricks "
        "do not help at 41M tokens; int6 frees enough bytes for 2 more layers, and the larger model wins; the effects are "
        "super-additive, as in the tutorial (stack −0.033 vs. Σ parts −0.014)."),
      table([["item", "value"],
             ["Model / data", "L5 baseline: GPT, 6 layers × 384, 6.60M params (6.21M non-embedding), Muon + WSD, int8 + lzma. "
              "FineWeb 10B, SentencePiece BPE 1,024 tokens (2.405 bytes/token on val). Context 512."],
             ["Budget", "2,500 steps × 16,384 = 40.96M tokens in every run (checked). FLOPs ≈ 6ND: baseline 1.5e15, "
              "final stack 2.0e15 (≈ 2.4e15 with recurrence)."],
             ["Hardware / software", "RTX 5080 (16 GB), bf16, uncompiled; Python 3.12, PyTorch 2.14.1 (CUDA 13.0); base commit "
              "0e93a19 + the new code below (runs record dirty: true). One run at a time."],
             ["Runs / time", "66 training runs (42 single-technique + 24 leave-one-out) + 6 compression evaluations; "
              "2.30 GPU-hours of training, ≈ 2.9 h wall-clock. Baseline run 1.5 min, final stack 2.8 min."],
             ["Statistics", "Seeds 1337, 42, 7 for every configuration; differences are paired per seed. Noise floor = median "
              "within-configuration seed std (0.0024). <b>Resolved</b> = same sign on all 3 seeds and |mean| > 2× noise "
              "(0.0048); same sign but smaller = <i>consistent</i>. Paired t-test p (2 d.o.f.) reported, not decisive."],
             ["Metrics", "Ablations: val_bpb (non-overlapping windows, before quantization). Final: quant_val_bpb = bpb after the "
              "int-N + lzma round trip, with sliding-window stride 64."]],
            [0.17, 0.83]),
      Spacer(1, 4),
      p("<b>Code I added.</b> Two new config keys in <font name='DVM'>models/gpt.py</font>: "
        "<b>multi-token prediction</b> (<font name='DVM'>mtp_heads, mtp_weight</font>; after DeepSeek-V3): head k maps the last "
        "hidden state at t through a small residual MLP and the tied unembedding to predict token t+1+k; the loss is "
        "CE + w·mean<sub>k</sub> CE<sub>k</sub>; the heads are dropped before evaluation and export, so they cost 0 artifact bytes. "
        "<b>Canon layer</b> (<font name='DVM'>canon_kernel</font>; after Allen-Zhu, <i>Physics of LMs 4.1</i>): a zero-initialized "
        "causal depthwise convolution over the last k tokens on each block's attention input (D·k = 1,536 params per block). "
        "Tests: both keys added to <font name='DVM'>test_causality</font>, plus 3 MTP tests (causal in training mode; head k scored "
        "against t+1+k; dropping the heads changes no next-token logit and removes them from checkpoint and artifact): "
        "<b>44 passed</b>. Also two sweeps, the final config, and <font name='DVM'>golf_study.py</font> (additivity, stride and "
        "bytes tables and figures).")]

# ------------------------------------------------------------------ 2
S += [p("2. Baseline and single-technique ablation", H1),
      p("<b>Baseline.</b> L5 in bf16: <b>1.6351 ± 0.0026</b> (1.6380 / 1.6342 / 1.6329), 0.0013 above the tutorial's fp32 "
        "reference (1.6338). An fp32 control gives 1.6367 ± 0.0032: +0.0016, same sign on all seeds but below 2× noise, so "
        "not resolved. bf16 is 1.5× faster and is used everywhere else. Every technique below is then switched on <i>alone</i> on "
        "top of L5, 3 seeds each."),
      table([["technique", "config change", "val bpb", "Δ vs. baseline", "per seed (1337 / 42 / 7)", "p", "verdict"],
             ["8 layers + int6", "n_layers 8, quant_bits 6", "1.6239 ± 0.0031", "<b>−0.0112</b>", "−0.0120 / −0.0139 / −0.0076", "0.027", "<b>helps</b>"],
             ["XSA, last 3 layers", "xsa_last_n 3", "1.6278 ± 0.0005", "<b>−0.0073</b>", "−0.0097 / −0.0068 / −0.0055", "0.028", "<b>helps</b>"],
             ["LeakyReLU²", "mlp leaky_relu2", "1.6296 ± 0.0022", "<b>−0.0055</b>", "−0.0063 / −0.0045 / −0.0057", "0.009", "<b>helps</b>"],
             ["value residual", "value_residual", "1.6306 ± 0.0019", "−0.0045", "−0.0060 / −0.0030 / −0.0045", "0.035", "consistent"],
             ["Canon k = 4 (new)", "canon_kernel 4", "1.6309 ± 0.0031", "−0.0042", "−0.0035 / −0.0054 / −0.0036", "0.022", "consistent"],
             ["depth recurrence", "recur [2, 3] from 35%", "1.6310 ± 0.0013", "−0.0041", "−0.0055 / −0.0043 / −0.0024", "0.047", "consistent"],
             ["MTP w = 0.1 (new)", "mtp_heads 1, w 0.1", "1.6311 ± 0.0019", "−0.0040", "−0.0078 / −0.0010 / −0.0032", "0.19", "consistent"],
             ["MTP w = 0.3 (new)", "mtp_heads 1, w 0.3", "1.6327 ± 0.0011", "−0.0023", "−0.0049 / −0.0027 / +0.0006", "0.28", "no effect"],
             ["MLP 3×", "mlp_mult 3", "1.6371 ± 0.0047", "+0.0020", "+0.0009 / −0.0025 / +0.0076", "0.57", "no effect; 7.6 MB"],
             ["EMA 0.997", "ema_decay 0.997", "1.6384 ± 0.0025", "+0.0033", "+0.0031 / +0.0035 / +0.0033", "0.001", "consistent (hurts)"],
             ["Muon momentum 0.97", "muon_momentum 0.97", "1.6411 ± 0.0028", "<b>+0.0060</b>", "+0.0061 / +0.0065 / +0.0055", "0.002", "<b>hurts</b>"],
             ["QK-gain 4.0", "qk_gain_init 4.0", "1.6415 ± 0.0022", "<b>+0.0064</b>", "+0.0030 / +0.0097 / +0.0065", "0.079", "<b>hurts</b>"]],
            [0.15, 0.155, 0.13, 0.095, 0.25, 0.06, 0.16],
            "Table 1: Single-technique ablation (val bpb, 3 seeds; baseline 1.6351 ± 0.0026). Noise floor 0.0024; "
            "“helps/hurts” = resolved, “consistent” = same sign on all seeds but |Δ| < 2× noise.", split=True),
      fig("golf_single_bars.png", 0.82, "Figure 1: Final val bpb of every single-technique run (bars: mean ± seed std; "
          "dots: the 3 seeds)."),
      p("<b>Sliding-window evaluation</b> (no retraining; <font name='DVM'>nanolm.compress</font> on the same weights). Each "
        "window of 512 tokens moves by the stride, and only its last <i>stride</i> tokens are scored, so every token has ≥ 512 − stride "
        "tokens of context instead of 0–511."),
      table([["stride", "baseline val bpb", "Δ", "final stack val bpb", "Δ", "eval time (stack)"],
             ["0 (non-overlapping)", "1.6351 ± 0.0026", "—", "1.5923 ± 0.0027", "—", "3.3 s"],
             ["256", "1.5950", "−0.0401", "1.5513", "−0.0411", "6.0 s"],
             ["128", "1.5901", "−0.0450", "1.5461", "−0.0463", "11.9 s"],
             ["64", "<b>1.5885</b>", "<b>−0.0465</b>", "<b>1.5443</b>", "<b>−0.0480</b>", "23.7 s"]],
            [0.2, 0.17, 0.12, 0.19, 0.12, 0.2], "Table 2: bpb vs. evaluation stride (3 seeds each; seed std 0.0026–0.0031)."),
      p("<b>Observations.</b>"),
      bullets(["<b>Sliding windows are the largest lever</b> (−0.047 at stride 64), larger than all trained techniques combined (§3), at "
               "zero training cost. Stride 256 already captures 86% of it at a quarter of the evaluation cost.",
               "<b>The tutorial's laptop results reproduce</b> in sign and size: LeakyReLU² −0.0055 (tutorial −0.0053), recurrence "
               "−0.0041 (−0.0053), value residual −0.0045 (−0.0033). Only LeakyReLU² clears our (larger) 2× noise threshold.",
               "<b>int6 pays for depth:</b> 8 layers at int6 (5.85 MB) beat 6 layers at int8 (6.09 MB) by 0.011, the largest trained "
               "effect; the int6 round trip costs only +0.001. <b>XSA</b>, never tested alone on the laptop, is second (−0.0073).",
               "<b>New ideas:</b> Canon (−0.0042) and MTP w = 0.1 (−0.0040) are negative on all seeds but below 2× noise. w = 0.3 is "
               "worse than 0.1, consistent with the auxiliary loss competing with the main loss at a small budget.",
               "<b>Three lab-scale tricks hurt:</b> Muon momentum 0.97 (+0.0060) and QK-gain 4.0 (+0.0064) are resolved, EMA (+0.0033) "
               "is consistent. Plausible (untested) reasons: higher momentum averages over too many of only 2,500 steps; the WSD "
               "decay already does EMA's averaging. MLP 3× does nothing and does not fit (7.6 MB)."]),
      p("<b>Bug or negative result?</b> Every run saw 40.96M tokens and was evaluated on the same 2,097,152 tokens. Parameter counts "
        "changed where they should (Canon +9k, MLP 3× +1.8M, 8 layers +2.1M; MTP trains 6.90M and exports 6.60M). The logs show "
        "“depth recurrence ON → layer schedule [0, 1, 2, 3, 2, 3, 4, 5]”, “MTP ON: 1 head(s), weight 0.1” and “[export] int6+lzma: "
        "5.848 MB”. Switches without a parameter change (XSA, value residual, QK-gain, momentum, EMA) give per-seed differences of "
        "one sign on all 3 seeds, which a switch that never ran would not. The harmful results are genuine negatives at this scale.")]

# ------------------------------------------------------------------ 3
S += [p("3. Final stack and leave-one-out", H1),
      p("The final stack (<font name='DVM'>configs/part4/G1_final_stack.yaml</font>) is L5 plus every technique that was negative on "
        "all 3 seeds: 8 layers + int6, XSA (last 3), LeakyReLU², value residual, Canon k = 4, depth recurrence on layers [3, 4] "
        "(the middle of 8) from 35%, MTP w = 0.1, and sliding stride 64. Removing one technique at a time gives its effect "
        "<i>in context</i>, Δ<sub>LOO</sub>(i) = bpb(stack) − bpb(stack − i), compared with its effect alone, "
        "Δ<sub>single</sub>(i) = bpb(baseline + i) − bpb(baseline). Negative = helps."),
      table([["technique", "alone", "verdict", "in the stack", "per seed (1337 / 42 / 7)", "p", "verdict", "stack / alone"],
             ["8 layers + int6", "−0.0112", "helps", "<b>−0.0173</b>", "−0.0155 / −0.0185 / −0.0179", "0.003", "<b>helps</b>", "<b>1.55</b>"],
             ["value residual", "−0.0045", "consistent", "<b>−0.0090</b>", "−0.0067 / −0.0075 / −0.0128", "0.042", "<b>helps</b>", "<b>2.02</b>"],
             ["LeakyReLU²", "−0.0055", "helps", "<b>−0.0065</b>", "−0.0056 / −0.0067 / −0.0070", "0.004", "<b>helps</b>", "1.18"],
             ["depth recurrence", "−0.0041", "consistent", "−0.0028", "−0.0032 / −0.0028 / −0.0025", "0.005", "consistent", "0.70"],
             ["XSA", "−0.0073", "helps", "−0.0029", "−0.0018 / −0.0004 / −0.0066", "0.26", "consistent", "0.40"],
             ["MTP w = 0.1 (new)", "−0.0040", "consistent", "−0.0009", "+0.0023 / −0.0001 / −0.0049", "0.71", "no effect", "0.23"],
             ["Canon k = 4 (new)", "−0.0042", "consistent", "+0.0005", "+0.0036 / +0.0010 / −0.0031", "0.81", "no effect", "−0.13"],
             ["<b>Σ of effects</b>", "<b>−0.0406</b>", "", "<b>−0.0389</b>", "", "", "", ""],
             ["<b>measured: stack − baseline</b>", "", "", "<b>−0.0427 ± 0.0021</b>", "−0.0442 / −0.0403 / −0.0437", "&lt;0.001", "",
              "<b>1.05 × Σ alone</b>"]],
            [0.15, 0.085, 0.085, 0.16, 0.235, 0.065, 0.09, 0.13],
            "Table 3: Additivity (Δ val bpb, before quantization; leave-one-out noise floor 0.0019). On the final metric (int6 round trip + "
            "stride 64) the pattern is the same: value residual −0.0110 (2.5× alone), 8 layers + int6 −0.0161, LeakyReLU² −0.0057, "
            "recurrence −0.0029, XSA −0.0023, MTP −0.0005, Canon +0.0006 (last three mixed signs)."),
      fig("golf_loo_vs_single.png", 0.98, "Figure 2: Effect of each technique alone (light) vs. inside the stack (dark), on val bpb "
          "(left) and on the final metric (right). Mean ± seed std over 3 seeds."),
      p("<b>Do the effects add up?</b>"),
      bullets(["<b>In total, almost exactly; individually, no.</b> The stack beats the baseline by 0.0427, 1.05× the sum of the single "
               "effects (−0.0406). The tutorial's ×2.4 super-additivity does not reproduce in aggregate, but the techniques trade places "
               "behind the near-perfect total.",
               "<b>Super-additive:</b> value residual (×2.0) and 8 layers + int6 (×1.55). Value residual (every layer reuses the first "
               "layer's values) was designed for deep networks, and the stack has 10 effective layers (8 + 2 recurrent) instead of 6. "
               "This interaction is a hypothesis; the 2×2 run that would isolate it (value residual × 6/8 layers) was not made.",
               "<b>Sub-additive (redundant):</b> XSA (×0.40), recurrence (×0.70), MTP (×0.23), Canon (≈ 0). XSA and value residual both "
               "act on the attention values, a plausible source of overlap. The leave-one-out effects sum to −0.0389, less than the total "
               "(−0.0427): when one technique is removed, the others compensate for part of it, as partial redundancy predicts.",
               "<b>Both new ideas vanish in the stack.</b> Bug check: the stack logs show “MTP ON” and the heads dropped (8.98M trained → "
               "8.68M exported), and Canon's 12.3k parameters (8 × 384 × 4) are exactly the stack − no_canon difference; the causality and "
               "MTP target tests pass. Verdict: a genuine negative result at this scale; their small single gains are absorbed by the "
               "other changes.",
               "<b>Nothing was dropped.</b> The rule fixed in advance was to drop a technique only if it <i>hurts</i> in the stack (resolved, "
               "positive). None does, so G1 is final. stack − Canon (1.5447 ± 0.0013) and stack − MTP (1.5459 ± 0.0017) on the final "
               "metric are indistinguishable from the stack (1.5453 ± 0.0033), so a simpler model is just as good. I kept G1 as the entry "
               "because picking the best of 8 configurations after seeing their validation scores would select on the test metric."])]

# ------------------------------------------------------------------ 4
S += [p("4. Bytes: quantization bits × compressor", H1),
      p("<font name='DVM'>nanolm.compress</font> on the 3 final seeds, bits {8, 6, 5, 4} × {zlib, lzma}. The round-trip bpb uses "
        "non-overlapping windows, so the cost is that of quantization alone. The artifact adds 26.1 kB of code."),
      table([["bits", "compressor", "model MB (mean)", "artifact MB (max)", "bits / param", "round-trip bpb", "quantization cost", "fits 6.5 MB"],
             ["8", "zlib", "8.044", "8.072", "7.41", "1.5924 ± 0.0027", "+0.0001", "no"],
             ["8", "lzma", "8.059", "8.086", "7.42", "1.5924 ± 0.0027", "+0.0001", "no"],
             ["6", "zlib", "6.102", "6.129", "5.62", "1.5934 ± 0.0028", "+0.0010", "yes"],
             ["<b>6</b>", "<b>lzma</b>", "<b>5.926</b>", "<b>5.959</b>", "<b>5.46</b>", "<b>1.5934 ± 0.0028</b>", "<b>+0.0010</b>", "<b>yes (chosen)</b>"],
             ["5", "zlib", "5.388", "5.415", "4.96", "1.5970 ± 0.0027", "+0.0047", "yes"],
             ["5", "lzma", "4.955", "5.008", "4.57", "1.5970 ± 0.0027", "+0.0047", "yes"],
             ["4", "zlib", "4.284", "4.312", "3.95", "1.6123 ± 0.0026", "+0.0199", "yes"],
             ["4", "lzma", "3.996", "4.034", "3.68", "1.6123 ± 0.0026", "+0.0199", "yes"]],
            [0.07, 0.1, 0.13, 0.13, 0.1, 0.17, 0.15, 0.15],
            "Table 4: Size and quantization cost of the final model (3 seeds; the cost's seed std is ≤ 0.0004 everywhere). "
            "Baseline at int8 + lzma: 6.091 MB, cost +0.0001.", hl=(4,)),
      fig("golf_bytes.png", 0.62, "Figure 3: Compressed size vs. round-trip bpb for each bit width; dashed line = 6.5 MB budget."),
      bullets(["<b>int8 does not fit the 8-layer model</b> (8.09 MB). int6 + lzma is the smallest bit width with a negligible cost (+0.0010, "
               "half the noise floor), and leaves 0.54 MB unused.",
               "<b>Below 6 bits the cost grows about 4–5× per bit:</b> 0.0010 → 0.0047 → 0.0199 for 6 → 5 → 4 bits. int5 would free another "
               "0.97 MB for +0.0037, about the size of one small technique. That 1.5 MB of headroom could pay for a wider or deeper "
               "model, as int6 did for 8 layers; this is the next experiment I would run.",
               "<b>lzma beats zlib by 3–8% at ≤ 6 bits, but not at 8 bits</b> (8.059 vs. 8.044 MB). A plausible reason: with ≤ 6 bits per "
               "stored byte, the unused high bits are redundancy that lzma removes better, while full 8-bit values are near "
               "incompressible for both (not verified)."])]

# ------------------------------------------------------------------ 5, 6
S += [p("5. What we learned that we did not expect", H1),
      p("The two ideas I added myself both looked like small, reliable wins on their own, negative on every seed, and both disappeared "
        "completely once combined with the other techniques. Meanwhile value residual, which was not even resolved alone, became the "
        "second-most valuable part of the stack, doubling its effect. Most surprising of all, these reshufflings cancelled out. The sum "
        "of the single effects (−0.041) predicted the stack's total (−0.043) almost exactly, even though it got almost every individual "
        "term wrong. The tutorial's ×2.4 super-additivity did not appear at all in aggregate. So the total of an ablation table is a "
        "much better predictor than its parts, and only a leave-one-out shows which parts actually carry the stack. I also did not "
        "expect the cheapest change of all, scoring each token with more context at evaluation time, to be worth more (−0.047) than "
        "all seven trained techniques combined (−0.043)."),
      p("6. Conclusion and limitations", H1),
      p("Under the laptop budget (41M tokens, ≤ 6.5 MB) the final stack reaches <b>1.5453 ± 0.0033 bpb</b> with a <b>5.96 MB</b> artifact, "
        "against ≈ 1.5886 for the baseline evaluated the same way (−0.043) and 1.6351 for its plain metric (−0.090). The gain splits into "
        "two roughly equal halves:"),
      bullets(["<b>Evaluation:</b> sliding stride 64, −0.047.",
               "<b>Training:</b> trained changes, −0.043, carried mainly by 8 layers paid for by int6, value residual and LeakyReLU²."]),
      p("Of 12 single techniques, 3 resolved helps, 2 resolved hurts, and the rest stayed within 2× noise. Both new ideas helped a little "
        "alone and not at all in the stack."),
      table([["final bpb (mean ± std, 3 seeds)", "artifact", "config"],
             ["<b>1.5453 ± 0.0033</b> (1.5416 / 1.5473 / 1.5471; int6 + lzma round trip, sliding stride 64)",
              "<b>5.96 MB</b> (5,958,554 bytes, max of 3 seeds, incl. 26 kB code)", "nanolm/configs/part4/G1_final_stack.yaml"]],
            [0.42, 0.3, 0.28], "Table 5: Leaderboard row."),
      p("<b>Limitations.</b>"),
      bullets(["<b>Few seeds:</b> three per configuration. Most single effects (≈ 0.004) are below 2× noise (0.0048); five seeds would "
               "resolve several of them.",
               "<b>One budget:</b> every effect is measured at 41M tokens. Long-run techniques (EMA, momentum, MTP) may behave "
               "differently at the competition's 7B tokens.",
               "<b>Inferred interactions:</b> the value-residual × depth super-additivity is inferred, not isolated.",
               "<b>No tuning inside the stack:</b> each technique kept its single-run setting, which could change the leave-one-out "
               "numbers.",
               "<b>Unused budget:</b> 0.54 MB of the 6.5 MB is left over.",
               "<b>Not leaderboard-comparable:</b> the numbers use the first 2.1M validation tokens, so they cannot be compared with the "
               "16 MB, full-validation competition leaderboard."])]

# ------------------------------------------------------------------ appendix
S += [PageBreak(), p("Appendix", H1),
      fig("golf_single_curves.png", 0.85, "Figure A1: Learning curves of the single-technique runs (val bpb vs. training tokens; mean of "
          "3 seeds, band = min/max)."),
      fig("golf_loo_curves.png", 0.85, "Figure A2: Learning curves of the leave-one-out runs. Removing value residual hurts most early in "
          "training; removing 8 layers + int6 hurts most at the end."),
      fig("golf_stride.png", 0.55, "Figure A3: bpb vs. evaluation stride for the baseline and the final stack (3 seeds)."),
      p("<b>Reproduce</b> (from <font name='DVM'>DeepDataMiningLearning/llm</font>, <font name='DVM'>conda activate test</font>): "
        "<font name='DVM'>bash docs/lm_from_scratch_part4/run_pipeline.sh</font> runs the tests, both sweeps (resumable), "
        "<font name='DVM'>nanolm.compress</font> on the baseline and stack seeds, <font name='DVM'>nanolm.analyze</font>, "
        "<font name='DVM'>nanolm.paired_diffs</font> and <font name='DVM'>nanolm.golf_study</font>. All tables are in "
        "<font name='DVM'>docs/lm_from_scratch_part4/results/</font>; the README gives the exact command for every number.")]

doc = SimpleDocTemplate(str(D / "HW4_Report.pdf"), pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch,
                        topMargin=0.6 * inch, bottomMargin=0.7 * inch,
                        title="HW 4 — Parameter Golf on a Laptop: Ablation, Leave-One-Out and Bytes", author="hassaanmuzammil")
flat=[]
for x in S:
    flat += x if isinstance(x, list) else [x]
S=flat
for i,x in enumerate(S):
    if isinstance(x, Paragraph) and x.style.name in ('h1','h2') or (isinstance(x, Paragraph) and x.text.startswith('<b>') and x.text.endswith('</b>') and len(x.text)<60):
        x.keepWithNext = True
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", D / "HW4_Report.pdf")
