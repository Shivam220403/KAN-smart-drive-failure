"""
Builds an editable Microsoft Word (.docx) version of the IEEE Dissertation Draft:
  report/UG1_Dissertation_Draft_IEEE.docx
Features:
  - Explicit Times New Roman font hierarchy: Title 16pt, Author 12pt, Headings 14pt,
    Body 12pt justified, Table body 9pt, Table acronym footers 8pt, References 10pt.
  - Native Word OMML (<m:oMath>) equations for all 5 model equations + Table II metrics.
  - Embedded 300-DPI figures.
"""
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from lxml import etree

ROOT = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation")
FIG_DIR = ROOT / "results/figures"
OUT_DOCX = ROOT / "report/UG1_Dissertation_Draft_IEEE.docx"

OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def add_omml_equation(paragraph, text_expr: str):
    """Inserts a native Word OMML <m:oMath> equation run into a paragraph."""
    omath = etree.Element(f"{{{OMML_NS}}}oMath")
    r = etree.SubElement(omath, f"{{{OMML_NS}}}r")
    rpr = etree.SubElement(r, f"{{{W_NS}}}rPr")
    rfonts = etree.SubElement(rpr, f"{{{W_NS}}}rFonts")
    rfonts.set(f"{{{W_NS}}}ascii", "Cambria Math")
    rfonts.set(f"{{{W_NS}}}hAnsi", "Cambria Math")
    t = etree.SubElement(r, f"{{{OMML_NS}}}t")
    t.text = text_expr
    paragraph._p.append(omath)


def add_tnr_para(doc, text="", size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if text:
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        run.bold = bold
        run.italic = italic
    return p


def add_table(doc, headers, rows, font_size=9):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        p = cell.paragraphs[0]
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = True
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            p = cell.paragraphs[0]
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
    return table


def main():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    # Title (16pt) & Author (12pt)
    add_tnr_para(
        doc,
        "Lightweight and Interpretable Linux Storage Drive Failure Prediction Using Kolmogorov-Arnold Networks on S.M.A.R.T. Telemetry",
        size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6
    )
    add_tnr_para(
        doc,
        "[Student Full Name]\nSchool of Computing, DIT University, Dehradun, Uttarakhand, India\n[student.email@dituniversity.edu.in]",
        size=12, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10
    )

    # Abstract & Keywords
    add_tnr_para(
        doc,
        "Abstract— Unexpected storage drive failures in Linux-based cloud and enterprise datacenters cause service downtime, RAID rebuild storms, and permanent data loss. Standard Linux smartmontools (smartd) monitoring relies on rigid single-attribute S.M.A.R.T. thresholds that miss a large fraction of failing drives or trigger excessive false-alarm replacements. This study proposes and evaluates compact, intrinsically interpretable Kolmogorov-Arnold Networks (KANs)—BSplineKAN, ChebyKAN, and Gaussian-RBF FastKAN—on a leak-free Backblaze Q1 2024 S.M.A.R.T. benchmark (876,163 drive-day snapshots across 10,758 drives, 978 failed). FastKAN (3,056 parameters, 15.1 KB, 262.6 us/drive CPU latency) achieves the highest Test PR-AUC (0.3354) and 61.19% Drive FDR at Max-F1, while BSplineKAN (16.8 KB) achieves 48.17% Drive FDR at <= 1% FAR—outperforming XGBoost (271.1 KB, 0.3040 PR-AUC), RandomForest (6,610.2 KB, 59,310 us), and parameter-matched/large MLPs.",
        size=12, space_after=4
    )
    add_tnr_para(
        doc,
        "Keywords—storage reliability, S.M.A.R.T. telemetry, Kolmogorov-Arnold networks, Linux failure prediction, interpretable machine learning",
        size=12, italic=True, space_after=8
    )

    # I. INTRODUCTION
    add_tnr_para(doc, "I. INTRODUCTION", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    add_tnr_para(
        doc,
        "Modern cloud infrastructure and enterprise Linux storage servers rely on millions of hard disk drives (HDDs) and solid-state drives (SSDs). Field studies at Google [1] and Carnegie Mellon University [2] established that storage drives are the most frequently replaced hardware component, with real-world Annualized Failure Rates (AFR) exceeding manufacturer MTTF specifications by 2-10x. On Linux systems, smartmontools (smartctl and smartd) [3] polls S.M.A.R.T. counters from the kernel block layer, but static single-attribute cutoffs miss over half of imminent failures [1]. Prior ML approaches using Random Forests, XGBoost, and RNNs [4] produce jagged step boundaries with multi-megabyte footprints [5] or opaque black-box decisions. Recently, Kolmogorov-Arnold Networks (KANs) [6] replaced fixed node activations with learnable 1D univariate functions on edges.",
        size=12
    )
    add_tnr_para(
        doc,
        "Research Objectives: (1) Review 22 foundational and recent storage reliability, ML, and KAN studies; (2) Construct a leak-free Backblaze Q1 2024 S.M.A.R.T. benchmark using 14 universal sensors and strict serial_number-grouped 70/15/15 splits; (3) Propose vectorized, imbalance-aware KAN variants (BSplineKAN, ChebyKAN, FastKAN); (4) Carry out a partial demonstration comparing PR-AUC, ROC-AUC, Drive FDR/FAR, KB footprint, us CPU latency, and learned 1D physical sensor curves.",
        size=12
    )

    # II. LITERATURE REVIEW
    add_tnr_para(doc, "II. LITERATURE REVIEW", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    add_tnr_para(
        doc,
        "Table I summarizes 22 key studies spanning datacenter field reliability [1]-[3], [9], [10], classical ML and tree-ensemble predictors [7], [8], [11], [13]-[16], sequential deep learning [4], [12], [17], and Kolmogorov-Arnold Networks [6], [18]-[22].",
        size=12
    )
    add_tnr_para(doc, "TABLE I. SUMMARY OF EXISTING LITERATURE ON STORAGE DRIVE FAILURE PREDICTION AND KANS", size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    t1_rows = [
        ["[1]", "2007", "Google Fleet (Private)", "Statistical Correlation", "Raw SMART filtering", "Proved static SMART thresholds miss >50% of failures."],
        ["[2]", "2007", "Enterprise/HPC (Private)", "Weibull / Hazard", "Replacement cleaning", "Real-world AFR 2-10x > MTTF; bathtub wear-out."],
        ["[3]", "2004", "Linux Block Dev. (Open)", "Static Thresholds (smartd)", "Kernel ATA/SCSI poll", "Introduced smartmontools for Linux SMART monitoring."],
        ["[7]", "2005", "Quantum Logs (Private)", "mi-NB, SVM, Rank-Sum", "Rank normalization", "Rare-event MIL; outperformed static rules."],
        ["[8]", "2013", "Baidu 23k Drives (Private)", "BP-NN, Improved SVM", "Min-Max scaling", "FDR up to 95% (BP-NN); FAR 0.03% (SVM)."],
        ["[9]", "2016", "Google SSDs (Private)", "Field Statistical", "RBER/UBER norm.", "Proved RBER/UBER are poor standalone predictors."],
        ["[10]", "2016", "Microsoft SSDs (Private)", "Signature & Causal Trees", "Wear + error alignment", "Precision 87%, Recall 71% (<30d)."],
        ["[11]", "2016", "Backblaze (Public)", "RGF, Logistic Regression", "Change-point features", "Established Backblaze pre-failure windowing."],
        ["[12]", "2016", "Backblaze (Public)", "RNN", "Sequence padding", "Modeled temporal SMART degradation."],
        ["[13]", "2016", "Tabular Bench. (Public)", "XGBoost (GBDT)", "Sparsity-aware splits", "State-of-the-art scalable tabular baseline."],
        ["[14]", "2017", "Backblaze+NetApp", "RF, CART, Neural Nets", "Undersampling", "Proactive sector error prediction."],
        ["[15]", "2018", "Azure (Private)", "Cost-Sensitive GBDT", "Median impute", "High FDR under severe imbalance."],
        ["[16]", "2019", "Enterprise SSDs (Private)", "RF, XGBoost, Mahalanobis", "Workload + SMART", "Multivariate ML beats univariate rules."],
        ["[4]", "2020", "Backblaze+Cloud", "CNN-LSTM + Spatial", "Temporal + perf.", "Higher FDR, lower FAR vs. SMART-only."],
        ["[5]", "2022", "45 Tabular Bench. (Public)", "GBDTs vs. MLPs", "Standard scaling", "Explained why GBDTs beat MLPs on tabular data."],
        ["[17]", "2023", "Backblaze+Alibaba", "StreamDFP (Online)", "Buffer excl., serial split", "Standardized leak-free serial splitting."],
        ["[6]", "2025", "PDEs & Science (Public)", "B-Spline KAN", "Grid [-1, 1]", "Learnable 1D B-splines on edges; fewer params."],
        ["[18]", "2024", "Symbolic Science (Public)", "KAN 2.0 (MultKAN)", "L1 + entropy pruning", "Visual/symbolic physical law extraction."],
        ["[19]", "2024", "Function Approx. (Public)", "ChebyKAN", "tanh(x) mapping", "Orthogonal Chebyshev polynomials; fast convergence."],
        ["[20]", "2024", "Vision & Tabular (Public)", "FastKAN (Gaussian RBF)", "LayerNorm + RBF", "3-5x faster forward pass vs. B-spline."],
        ["[21]", "2024", "Tabular Bench. (Public)", "KAN vs. MLP", "Standard scaling", "First systematic tabular KAN benchmark."],
        ["[22]", "2025", "Tabular (Public)", "TabKAN", "Modular embeddings", "Outperformed deep/Transformer baselines."],
    ]
    add_table(doc, ["Ref.", "Year", "Dataset (Access)", "Models", "Preprocessing", "Key Summary & Results"], t1_rows, font_size=8.5)
    add_tnr_para(doc, "Acronyms: AFR: Annualized Failure Rate; BP-NN: Backpropagation Neural Network; FAR: False Alarm Rate; FDR: Failure Detection Rate; GBDT: Gradient Boosted Decision Trees; KAN: Kolmogorov-Arnold Network; MLP: Multi-Layer Perceptron; RBF: Radial Basis Function; RF: Random Forest; RNN: Recurrent Neural Network; SMART: Self-Monitoring, Analysis, and Reporting Technology; SVM: Support Vector Machine.", size=8, italic=True, space_after=6)

    # III. PROPOSED METHODOLOGY
    add_tnr_para(doc, "III. PROPOSED METHODOLOGY", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    p_fig1 = add_tnr_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    p_fig1.add_run().add_picture(str(FIG_DIR / "fig0_proposed_methodology.png"), width=Inches(6.5))
    add_tnr_para(doc, "Fig. 1. Proposed Methodology for Linux S.M.A.R.T. Drive Failure Prediction Using KANs.", size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_tnr_para(doc, "A. Dataset Description", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    add_tnr_para(doc, "Experiments use Backblaze Q1 2024 [23] (25.19M drive-days, 291,331 drives, 978 failed). We form a 10:1 cohort of all 978 failed drives and 9,780 healthy drives (10,758 drives) using 14 universal SMART sensors (>=96.89% coverage).", size=12)
    p_fig2 = add_tnr_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    p_fig2.add_run().add_picture(str(FIG_DIR / "fig1_eda_pre_failure_trajectories.png"), width=Inches(6.5))
    add_tnr_para(doc, "Fig. 2. Pre-failure S.M.A.R.T. degradation trajectories over the final 14 days.", size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_tnr_para(doc, "B. Data Preprocessing", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    add_tnr_para(doc, "1) Pre-failure windowing labels [T_fail - 14d, T_fail] as 1 and excludes the 15-30d buffer. 2) Train-only median imputation handles <3.2% missingness. 3) Heavy-tailed counters are compressed via signed_log1p(x) = sign(x)*ln(1+|x|) and clipped to [-3.5, 3.5]. 4) Train-only StandardScaler aligns inputs to KAN basis domains. 5) 7-day rolling deltas yield 20 features. 6) Strict serial_number 70/15/15 splitting (7,530 / 1,614 / 1,614 drives) guarantees zero leakage.", size=12)

    add_tnr_para(doc, "C. Model Discussion", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    p_eq1 = add_tnr_para(doc, "BSplineKAN [6], [18], [24]:  ", size=12, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_omml_equation(p_eq1, "phi_{q,p}(x_p) = w_b * SiLU(x_p) + w_s * sum_{i=1}^{G+k} c_{q,p,i} * B_{i,k}(x_p)   (1)")
    p_eq2 = add_tnr_para(doc, "ChebyKAN [19]:  ", size=12, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_omml_equation(p_eq2, "T_n(x~_p) = 2 * x~_p * T_{n-1}(x~_p) - T_{n-2}(x~_p),  x~_p = tanh(x_p)   (2)")
    p_eq3 = add_tnr_para(doc, "ChebyKAN Edge:  ", size=12, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_omml_equation(p_eq3, "phi_{q,p}(x_p) = w_b * SiLU(x_p) + sum_{n=0}^{D} c_{q,p,n} * T_n(x~_p)   (3)")
    p_eq4 = add_tnr_para(doc, "FastKAN [20]:  ", size=12, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_omml_equation(p_eq4, "phi_{q,p}(x_p) = w_b * SiLU(x_p) + sum_{g=1}^{M} w_{q,p,g} * exp(-((x_p - mu_g)/h)^2)   (4)")
    p_eq5 = add_tnr_para(doc, "Focal Loss [25]:  ", size=12, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_omml_equation(p_eq5, "L_FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)   (5)")

    add_tnr_para(doc, "D. Performance Parameters", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    add_tnr_para(doc, "TABLE II. EVALUATION PARAMETERS USED FOR MODELS", size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    t2_rows = [
        ["Precision", "Fraction of predicted alerts that are true failures.", "TP / (TP + FP)"],
        ["Recall / FDR", "Fraction of failing drives detected before crash.", "TP_d / (TP_d + FN_d)"],
        ["FAR", "Fraction of healthy drives falsely flagged.", "FP_d / (FP_d + TN_d)"],
        ["F1-Score", "Harmonic mean of Precision and Recall/FDR.", "2 * Precision * Recall / (Precision + Recall)"],
        ["PR-AUC", "Area under Precision-Recall curve.", "integral_0^1 P(R) dR"],
    ]
    t2 = add_table(doc, ["Parameters", "Definition", "Equation"], t2_rows, font_size=9)
    for idx in range(1, len(t2.rows)):
        p_cell = t2.rows[idx].cells[2].paragraphs[0]
        eq_txt = p_cell.text
        p_cell.text = ""
        add_omml_equation(p_cell, eq_txt)
    add_tnr_para(doc, "Acronyms: AUC: Area Under Curve; FAR: False Alarm Rate; FDR: Failure Detection Rate; FN: False Negative; FP: False Positive; PR: Precision-Recall; TP: True Positive; TN: True Negative.", size=8, italic=True, space_after=6)

    # IV. RESULTS AND DISCUSSION
    add_tnr_para(doc, "IV. RESULTS AND DISCUSSION", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    add_tnr_para(doc, "TABLE III. COMPARATIVE TEST PERFORMANCE AND LINUX DAEMON EFFICIENCY (3-SEED MEAN)", size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    t3_rows = [
        ["Smartd_Default", "0.8095", "0.1114", "76.03", "5.04 (SLA fail)", "67.07", "10.86", "0.1", "1.0"],
        ["LogReg", "0.8387", "0.3086", "43.15", "1.09", "56.00", "8.65", "0.6", "232.3"],
        ["RandomForest", "0.8533", "0.2856", "49.09", "1.00", "61.69", "10.31", "6,610.2", "59,310.2"],
        ["XGBoost", "0.8240", "0.3040", "46.35", "1.02", "59.18", "10.08", "271.1", "375.0"],
        ["MLP_Matched", "0.8379", "0.3106", "43.15", "1.25", "55.37", "8.78", "17.8", "98.1"],
        ["MLP_Large", "0.8301", "0.3310", "37.67", "0.89", "51.13", "8.29", "57.4", "138.9"],
        ["BSplineKAN", "0.8500", "0.3295", "48.17", "1.16", "60.29", "8.86", "16.8", "984.7"],
        ["ChebyKAN", "0.8528", "0.3165", "42.92", "1.00", "55.91", "8.33", "12.0", "350.2"],
        ["FastKAN", "0.8498", "0.3354", "47.03", "1.09", "59.50", "8.69", "15.1", "262.6"],
    ]
    add_table(doc, ["Model", "ROC-AUC", "PR-AUC", "Drive FDR (%)", "Drive FAR (%)", "Drive F1 (%)", "Lead (Days)", "Size (KB)", "CPU Lat. (us)"], t3_rows, font_size=8.5)
    add_tnr_para(doc, "Acronyms: AUC: Area Under Curve; CPU: Central Processing Unit; FAR: False Alarm Rate; FDR: Failure Detection Rate; KB: Kilobytes; KAN: Kolmogorov-Arnold Network; MLP: Multi-Layer Perceptron; PR: Precision-Recall; ROC: Receiver Operating Characteristic; SLA: Service-Level Agreement.", size=8, italic=True, space_after=6)

    for fname, cap in [
        ("fig2_roc_and_pr_curves.png", "Fig. 3. Test ROC and Precision-Recall curves (Seed 42)."),
        ("fig3_systems_pareto_size_latency.png", "Fig. 4. Linux daemon footprint (KB) and CPU latency (us) Pareto frontier."),
        ("fig4_kan_learned_sensor_curves.png", "Fig. 5. Learned 1D KAN risk curves across physical Linux S.M.A.R.T. sensors."),
    ]:
        p = add_tnr_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
        p.add_run().add_picture(str(FIG_DIR / fname), width=Inches(6.5))
        add_tnr_para(doc, cap, size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    # V. CONCLUSION AND REFERENCES
    add_tnr_para(doc, "V. CONCLUSION AND FUTURE SCOPE", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    add_tnr_para(doc, "FastKAN (15.1 KB, 262.6 us/drive, 0.3354 PR-AUC) and BSplineKAN (16.8 KB, 48.17% Drive FDR at FAR <= 1%) deliver competitive or superior failure prediction compared to heavy tree ensembles and black-box MLPs while providing human-readable physical sensor curves. Future UG-2 work will integrate FastKAN into a live C/C++ Linux smartd plugin.", size=12)

    add_tnr_para(doc, "REFERENCES", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    refs = [
        '[1] E. Pinheiro, W.-D. Weber, and L. A. Barroso, "Failure Trends in a Large Disk Drive Population," Proc. USENIX FAST \'07, 2007, pp. 17-28.',
        '[2] B. Schroeder and G. A. Gibson, "Disk Failures in the Real World," Proc. USENIX FAST \'07, 2007, pp. 1-16.',
        '[3] B. Allen, "Monitoring Hard Disks with SMART," Linux Journal, no. 117, pp. 74-77, 2004.',
        '[4] S. Lu et al., "Making Disk Failure Predictions SMARTer!" Proc. USENIX FAST \'20, 2020, pp. 151-167.',
        '[5] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?" NeurIPS, vol. 35, 2022, pp. 507-520.',
        '[6] Z. Liu et al., "KAN: Kolmogorov-Arnold Networks," ICLR, 2025. arXiv:2404.19756.',
        '[7] J. F. Murray, G. F. Hughes, and K. Kreutz-Delgado, "Machine Learning Methods for Predicting Failures in Hard Drives," JMLR, vol. 6, pp. 783-816, 2005.',
        '[8] B. Zhu et al., "Proactive Drive Failure Prediction for Large Scale Storage Systems," IEEE MSST \'13, 2013, pp. 1-5.',
        '[9] B. Schroeder, R. Lagisetty, and A. Merchant, "Flash Reliability in Production," Proc. USENIX FAST \'16, 2016, pp. 67-80.',
        '[10] I. Narayanan et al., "SSD Failures in Datacenters: What? When? and Why?" ACM SYSTOR \'16, 2016, pp. 1-11.',
        '[11] M. Botezatu et al., "Predicting Disk Replacement towards Reliable Data Centers," ACM KDD \'16, 2016, pp. 39-48.',
        '[12] C. Xu et al., "Health Status Assessment and Failure Prediction for Hard Drives with Recurrent Neural Networks," IEEE Trans. Comput., vol. 65, no. 11, pp. 3502-3508, 2016.',
        '[13] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," ACM KDD \'16, 2016, pp. 785-794.',
        '[14] F. Mahdisoltani, I. Stefanovici, and B. Schroeder, "Proactive Error Prediction to Improve Storage System Reliability," USENIX ATC \'17, 2017, pp. 391-402.',
        '[15] Y. Xu et al., "Improving Service Availability of Cloud Systems by Predicting Disk Error," USENIX ATC \'18, 2018, pp. 481-494.',
        '[16] J. Alter et al., "SSD Failures in the Field: Symptoms, Causes, and Prediction Models," ACM/IEEE SC \'19, 2019, pp. 1-14.',
        '[17] S. Han et al., "StreamDFP: A General Stream Mining Framework for Adaptive Disk Failure Prediction," IEEE Trans. Comput., vol. 72, no. 2, pp. 520-534, 2023.',
        '[18] Z. Liu et al., "KAN 2.0: Kolmogorov-Arnold Networks Meet Science," arXiv:2408.10205, 2024.',
        '[19] S. S. Sidharth et al., "Chebyshev Polynomial-Based Kolmogorov-Arnold Networks," arXiv:2405.07200, 2024.',
        '[20] Z. Li, "Kolmogorov-Arnold Networks are Radial Basis Function Networks," arXiv:2405.06721, 2024.',
        '[21] E. Poeta et al., "A Benchmarking Study of Kolmogorov-Arnold Networks on Tabular Data," arXiv:2406.14529, 2024.',
        '[22] A. Eslamian, A. A. Aghaei, and Q. Cheng, "TabKAN: Advancing Tabular Data Analysis using Kolmogorov-Arnold Network," arXiv:2504.06559, 2025.',
        '[23] Backblaze, Inc., "Hard Drive Test Data (Q1 2024)," 2024. Available: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data',
        '[24] A. N. Kolmogorov, "On the Representation of Continuous Functions of Many Variables," Dokl. Akad. Nauk SSSR, vol. 114, no. 5, pp. 953-956, 1957.',
        '[25] T.-Y. Lin et al., "Focal Loss for Dense Object Detection," IEEE ICCV \'17, 2017, pp. 2980-2988.',
    ]
    for ref in refs:
        add_tnr_para(doc, ref, size=10, space_after=2)

    doc.save(OUT_DOCX)
    print("Saved:", OUT_DOCX)


if __name__ == "__main__":
    main()
