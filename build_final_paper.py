
from pathlib import Path
import zipfile
import shutil
import subprocess
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("LADAC_Final_Paper")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight"
})

def save(fig, name):
    for ext in ["pdf", "svg"]:
        fig.savefig(
            FIG / f"{name}.{ext}",
            bbox_inches="tight"
        )
    plt.close(fig)

# Figure: heterogeneity
methods = [
    "FedAvg", "FedProx", "SCAFFOLD",
    "Norm variant", "Directional LADAC"
]

means = np.array([
    [37.94, 46.94, 47.63],
    [37.96, 46.92, 45.44],
    [33.45, 45.22, 48.59],
    [35.96, 43.92, 48.38],
    [33.95, 44.91, 48.57]
])

stds = np.array([
    [10.31, 3.12, 1.73],
    [10.33, 3.14, 1.71],
    [8.36, 1.57, 1.58],
    [6.94, 1.98, 2.48],
    [8.13, 2.00, 1.61]
])

fig, ax = plt.subplots(figsize=(7.2, 3.8))

for i, name in enumerate(methods):
    ax.errorbar(
        np.arange(3) + (i-2)*0.045,
        means[i],
        yerr=stds[i],
        marker=["o","s","^","D","P"][i],
        capsize=3,
        linewidth=1.3,
        label=name
    )

ax.set_xticks(range(3), ["0.1", "0.5", "1.0"])
ax.set_xlabel(r"Dirichlet concentration $\alpha$")
ax.set_ylabel("Test macro F1 (%)")
ax.grid(axis="y", alpha=.2)
ax.legend(frameon=False, ncol=2, fontsize=8)
save(fig, "heterogeneity")

# Figure: matched baseline comparison
names = [
    "FedAvg", "FedProx", "SCAFFOLD",
    "FedLAMA*", "FedLWS*", "FedNova*",
    "FedAdam*", "Norm variant",
    "Directional LADAC"
]

ham = [46.94,46.92,45.22,46.69,46.90,
       38.15,39.86,43.92,44.91]
pad = [45.41,45.52,44.86,45.04,45.52,
       41.77,41.07,43.35,44.73]
hs = [3.12,3.14,1.57,3.46,2.97,
      7.90,3.49,1.98,2.00]
ps = [1.80,1.94,3.46,1.81,1.94,
      3.00,2.31,4.01,3.42]

fig, ax = plt.subplots(figsize=(7,5))
y = np.arange(len(names))

ax.errorbar(
    ham,y-.12,xerr=hs,fmt="o",
    capsize=3,label="HAM10000"
)
ax.errorbar(
    pad,y+.12,xerr=ps,fmt="s",
    capsize=3,label="PAD-UFES-20"
)
ax.set_yticks(y,names)
ax.invert_yaxis()
ax.set_xlabel("Test macro F1 (%)")
ax.legend(frameon=False)
ax.grid(axis="x",alpha=.2)
save(fig,"comparison")

# Figures: confusion matrices
matrices = {
    "ham": (
        ["AKIEC","BCC","BKL","DF","MEL","NV","VASC"],
        [[92,20,39,8,17,10,0],
         [70,93,41,25,26,34,11],
         [55,24,348,16,128,78,5],
         [24,8,15,29,3,5,0],
         [77,17,121,2,301,128,8],
         [65,34,275,67,511,3027,32],
         [0,8,5,0,7,14,62]]
    ),
    "pad": (
        ["ACK","BCC","MEL","NEV","SCC","SEK"],
        [[235,55,5,11,28,47],
         [135,273,7,28,55,24],
         [3,0,14,0,0,4],
         [4,24,14,83,5,17],
         [40,64,0,6,22,15],
         [19,8,23,26,4,85]]
    )
}

for ds,(labels,mat) in matrices.items():
    mat = np.asarray(mat)
    norm = mat / mat.sum(axis=1,keepdims=True)
    fig,ax = plt.subplots(figsize=(5,4.5))
    im = ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,i,f"{100*norm[i,j]:.1f}",
                ha="center",va="center",fontsize=8,
                color="white" if norm[i,j]>.5 else "black"
            )

    ax.set_xticks(range(len(labels)),labels,rotation=45)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(im,ax=ax,label="Row proportion")
    save(fig,f"confusion_{ds}")

# Figure: privacy experiment
fig,ax = plt.subplots(figsize=(6.2,3.6))
x = np.arange(3)

ax.bar(
    x-.18,[42.947972,42.954014,8.836311],
    .36,label="SCAFFOLD"
)
ax.bar(
    x+.18,[42.752847,42.564198,9.64221],
    .36,label="Directional LADAC"
)

ax.set_xticks(
    x,["Plain","Share-based\naggregation",
       "Gaussian DP\nsimulation"]
)
ax.set_ylabel("Test macro F1 (%)")
ax.legend(frameon=False)
ax.grid(axis="y",alpha=.2)
save(fig,"privacy")

# Manuscript
tex = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=25mm]{geometry}
\usepackage{amsmath,amssymb,booktabs}
\usepackage{graphicx}
\usepackage{microtype}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta}
\usepackage{hyperref}
\usepackage{caption}
\usepackage{cite}

\title{Directional Disagreement-Aware Federated
Learning for Skin Lesion Classification:
A Comparative Study under Data Heterogeneity
and Privacy Constraints}

\author{Anonymous manuscript}
\date{}

\begin{document}
\maketitle

\begin{abstract}
Statistical heterogeneity across participating
institutions remains a major challenge in
federated medical image classification.
We investigate a directional disagreement-aware
extension of control-variate federated learning,
in which correction strengths are adapted across
trainable parameter groups using normalized
client-update directions.
Unlike magnitude-based disagreement statistics,
the proposed statistic distinguishes aligned
updates from opposing updates of equal magnitude.
Experiments use lesion-disjoint HAM10000 and
patient-disjoint PAD-UFES-20 evaluation protocols,
ImageNet initialization, matched training settings,
and three random seeds.
At a Dirichlet concentration of 0.5, the directional
method achieves macro F1 scores of 44.91 and
44.73 percent on the respective datasets.
These results improve upon the magnitude-based
variant but do not establish superiority over
uniform averaging or SCAFFOLD.
Additional experiments investigate normalization,
class weighting, local optimization imbalance,
client count, and aggregate-only privacy mechanisms.
A joint-message Gaussian mechanism provides a
conditional idealized privacy accounting framework,
but substantially reduces classification utility.
The findings clarify both the potential and the
limitations of adaptive drift correction in
heterogeneous medical federated learning.
\end{abstract}

\noindent\textbf{Keywords:}
Federated learning; skin lesion classification;
client drift; directional disagreement;
differential privacy; non-IID data.

\section{Introduction}

Collaborative medical image classification is
constrained by the difficulty of pooling sensitive
patient data across institutions.
Federated learning (FL) enables participating
clients to optimize a shared model through the
exchange of model information rather than direct
centralization of training records \cite{fedavg}.
Nevertheless, the exchange of model updates does
not itself guarantee privacy.

Differences in disease prevalence, sample sizes,
and acquisition conditions may produce
heterogeneous client objectives.
Under such conditions, local optimization can
deviate from the direction associated with a shared
objective. Proximal regularization and control
variates address aspects of this problem
\cite{fedprox,scaffold}.

A remaining question is whether the strength of
control-variate correction should vary across
parameter groups. Update magnitude alone cannot
determine whether clients disagree in direction:
two opposing vectors may have identical norms.
We therefore investigate a normalized directional
statistic and bounded group-dependent correction.

The contributions are a direction-sensitive
correction rule with an algebraically consistent
control update; a matched evaluation on two
skin-lesion datasets; and an explicit examination
of privacy, communication, and optimization
limitations.

\section{Related work}

Federated averaging aggregates locally optimized
models \cite{fedavg}. FedProx introduces a proximal
term to constrain local departures from a shared
model \cite{fedprox}. SCAFFOLD introduces local
and server control variates to mitigate client
drift \cite{scaffold}.

FedNova addresses objective inconsistency
associated with unequal local optimization
\cite{fednova}, whereas adaptive federated
optimization uses server-side optimizer states
\cite{fedadam}. Layer-dependent aggregation is
also investigated in FedLAMA \cite{fedlama}.
These approaches motivate comparisons under
a common model and data protocol.

Privacy-preserving aggregation and differential
privacy address different threat models.
Secure aggregation restricts access to individual
messages, whereas differential privacy bounds
the influence of protected input changes on
released outputs \cite{bonawitz,zcdp}.

\section{Methodology}

\subsection{Problem formulation}

Let $M$ denote the number of participating clients.
For local objectives $F_i$, the uniform-client
objective is
\begin{equation}
F(w)=\frac{1}{M}\sum_{i=1}^{M}F_i(w).
\end{equation}
The use of equal client weights is an explicit
experimental choice and differs from conventional
sample-weighted FedAvg.

\subsection{Model architecture}

An ImageNet-pretrained ResNet18 provides the
feature extractor \cite{resnet}.
The prefix through the first residual block of
layer4 is fixed. The remaining residual block,
global average pooling, and classification layer
form the prediction head.
Trainable parameters are divided into residual
and classifier groups.
Batch-normalization running statistics are fixed
in the primary protocol.

\begin{figure}[ht]
\centering
\resizebox{\linewidth}{!}{
\begin{tikzpicture}[
box/.style={draw,rounded corners=1pt,
align=center,minimum height=1cm,
minimum width=2.8cm,fill=gray!6},
>=Latex
]
\node[box] (data) {Client training\\partition};
\node[box,right=8mm of data] (prefix)
{Fixed ResNet18\\feature prefix};
\node[box,right=8mm of prefix] (head)
{Trainable residual\\and classifier groups};
\node[box,below=9mm of head] (local)
{Local SGD\\control correction};
\node[box,left=8mm of local] (server)
{Server aggregation\\and control update};
\node[box,left=8mm of server] (beta)
{Directional statistic\\next-round coefficients};
\draw[->] (data)--(prefix);
\draw[->] (prefix)--(head);
\draw[->] (head)--(local);
\draw[->] (local)--node[above,fontsize=\small]
{$\Delta_i,\Delta c_i$}(server);
\draw[->] (server)--(beta);
\draw[->] (beta.south) -- ++(0,-.6)
-| node[pos=.25,below]{$\beta^{t+1}$}
(local.south);
\end{tikzpicture}}
\caption{Training workflow for one simulated
client and the shared server. Each dataset is
evaluated in a separate federation.}
\label{fig:architecture}
\end{figure}

\subsection{Directional control correction}

At round $t$, client $i$ initializes local
parameters from $w^t$ and performs SGD updates
\begin{equation}
w_{i,k+1}=w_{i,k}
-\eta[g_{i,k}+\beta_\ell^t(c^t-c_i^t)],
\end{equation}
where the coefficient is applied coordinate-wise
within parameter group $\ell$.

Writing $\Delta_i=w_{i,K_i}-w^t$, the local
control update follows from summing the SGD
recurrence:
\begin{equation}
c_i^{t+1}=
-\frac{\Delta_i}{K_i\eta}
-\beta_\ell^t(c^t-c_i^t).
\end{equation}

The server applies
\begin{align}
w^{t+1}&=w^t+\frac1M\sum_i\Delta_i,\\
c^{t+1}&=c^t+\frac1M\sum_i(c_i^{t+1}-c_i^t).
\end{align}

For each group, define the normalized direction
$q_{i,\ell}=\Delta_{i,\ell}/
\|\Delta_{i,\ell}\|_2$ for nonzero updates.
Let $m_\ell$ be the number of such updates.
The disagreement statistic is
\begin{equation}
D_\ell=1-\left\|
\frac{1}{m_\ell}\sum_iq_{i,\ell}
\right\|_2^2.
\end{equation}
The implementation assigns zero disagreement
when fewer than two valid updates exist.
The statistic is clipped to $[0,1]$.

Using the mean disagreement $\bar D$ across
parameter groups, the next-round coefficient is
\begin{equation}
\beta_\ell^{t+1}=
\operatorname{clip}
\left(1+\frac12
\left(\frac{D_\ell}{\bar D}-1\right),
0.5,1.5\right).
\end{equation}
Coefficients equal one initially and when the
mean disagreement is numerically negligible.

This statistic is invariant to positive scaling
of an individual nonzero update. However,
the use of normalized directions does not
guarantee independence from dimensionality,
optimization dynamics, or estimation noise.
No convergence guarantee beyond the empirical
evaluation is asserted.

\subsection{Joint-message privacy diagnostic}

The privacy experiment separately investigates
model updates, control updates, and normalized
direction vectors.
For directional LADAC, the concatenated message
is
\begin{equation}
z_i=[\Delta_i/0.1,\ \Delta c_i,\ q_i].
\end{equation}
Messages are jointly clipped to norm $C=1$.
Fixed-point additive shares emulate two
noncolluding aggregation recipients.
The implementation uses a single process,
rather than deployed distributed cryptography.

For replacement of one client's complete
training input under fixed public membership,
the ideal continuous sensitivity is bounded by
$2C$. With fixed-point resolution $2^{-24}$ and
message dimension $d$, the corresponding
quantized bound is
\begin{equation}
S=2C+\sqrt d\,2^{-24}.
\end{equation}
An ideal trusted Gaussian mechanism adds noise
with standard deviation $\sigma S$ to the sum.
For $T$ fully participating rounds,
\begin{equation}
\rho=\frac{T}{2\sigma^2},\qquad
\epsilon=\rho+2\sqrt{\rho\log(1/\delta)}.
\end{equation}
For $T=30$, $\sigma=5$ and $\delta=10^{-5}$,
the idealized single-run budget is
$\epsilon\approx5.8565$ \cite{zcdp}.

The released aggregate supports post-processing
of the model, control state, and disagreement.
Zero directional updates are represented by zero
vectors in this variant.
No formal implementation-level DP certification
or privacy guarantee for joint release with
nonprivate runs is claimed.

\section{Experimental design}

HAM10000 comprises 10,015 dermoscopic images
in seven diagnostic categories \cite{ham}.
PAD-UFES-20 comprises 2,298 clinical images
in six categories \cite{pad}.

\begin{table}[ht]
\centering
\caption{Image counts in fixed evaluation splits.}
\begin{tabular}{lrrr}
\toprule
Dataset & Train & Validation & Test\\
\midrule
HAM10000 & 6412 & 1608 & 1995\\
PAD-UFES-20 & 1475 & 362 & 461\\
\bottomrule
\end{tabular}
\end{table}

HAM10000 is partitioned using disjoint lesion
identifiers. PAD-UFES-20 is partitioned using
disjoint patient identifiers. All images belonging
to a grouping unit remain together.
The training groups are allocated to simulated
clients through class-stratified Dirichlet
partitioning; PAD allocation uses patient-level
modal diagnosis.

The primary configuration uses five clients,
30 communication rounds, one local epoch,
batch size 32, resolution $112\times112$,
SGD learning rate 0.003, and seeds 42--44.
Class-weighted cross entropy uses global
training-set counts, which are accessible within
the simulator. Checkpoints are selected by
validation macro F1, not test performance.

HAM10000 uses concentrations 0.1, 0.5 and 1.
PAD-UFES-20 and the additional optimization
baselines use concentration 0.5.
FedLAMA and FedLWS are adapted comparisons
rather than official reproductions.
FedNova and FedAdam use the common uniform
aggregation convention.

The privacy experiment instead uses unweighted
cross entropy and fixed final-round evaluation.
Its results are compared only within that
separate protocol.

\section{Results}

\subsection{Sensitivity to data heterogeneity}

\begin{table}[ht]
\centering
\caption{HAM10000 test macro F1
(mean and sample standard deviation, percent).}
\begin{tabular}{lccc}
\toprule
Method & $\alpha=.1$ & $\alpha=.5$ & $\alpha=1$\\
\midrule
Uniform averaging &37.94$\pm$10.31&46.94$\pm$3.12&47.63$\pm$1.73\\
FedProx-style &37.96$\pm$10.33&46.92$\pm$3.14&45.44$\pm$1.71\\
SCAFFOLD &33.45$\pm$8.36&45.22$\pm$1.57&48.59$\pm$1.58\\
Norm variant &35.96$\pm$6.94&43.92$\pm$1.98&48.38$\pm$2.48\\
Directional LADAC &33.95$\pm$8.13&44.91$\pm$2.00&48.57$\pm$1.61\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=.95\linewidth]
{figures/heterogeneity.pdf}
\caption{Test macro F1 across Dirichlet
concentrations. Error bars denote one sample
standard deviation across three seeds.}
\end{figure}

The results indicate strong seed dependence
under severe heterogeneity. Directional
correction provides no consistent improvement
over fixed control correction.

\subsection{Comparison across datasets}

\begin{figure}[ht]
\centering
\includegraphics[width=.95\linewidth]
{figures/comparison.pdf}
\caption{Matched comparisons at $\alpha=0.5$.
Error bars show sample standard deviations.
Asterisks indicate protocol-adapted baselines.}
\end{figure}

\begin{table}[ht]
\centering
\caption{Test macro F1 at $\alpha=0.5$
(mean $\pm$ sample SD, percent).}
\begin{tabular}{lcc}
\toprule
Method & HAM10000 & PAD-UFES-20\\
\midrule
Uniform averaging &46.94$\pm$3.12&45.41$\pm$1.80\\
FedProx-style &46.92$\pm$3.14&45.52$\pm$1.94\\
SCAFFOLD &45.22$\pm$1.57&44.86$\pm$3.46\\
FedLAMA adaptation &46.69$\pm$3.46&45.04$\pm$1.81\\
FedLWS adaptation &46.90$\pm$2.97&45.52$\pm$1.94\\
FedNova adaptation &38.15$\pm$7.90&41.77$\pm$3.00\\
FedAdam adaptation &39.86$\pm$3.49&41.07$\pm$2.31\\
Norm variant &43.92$\pm$1.98&43.35$\pm$4.01\\
Directional LADAC &44.91$\pm$2.00&44.73$\pm$3.42\\
\bottomrule
\end{tabular}
\end{table}

Relative to the norm-based variant, directional
LADAC improves macro F1 by 0.99 percentage
points on HAM10000 and 1.38 points on PAD.
Relative to SCAFFOLD, the corresponding
differences are -0.31 and -0.13 points.
Three seeds do not establish statistically
significant superiority.

\subsection{Controlled supplementary experiments}

\begin{table}[ht]
\centering
\caption{Supplementary HAM10000 macro F1
(mean percentages across three seeds).}
\begin{tabular}{lrr}
\toprule
Configuration&SCAFFOLD&Directional LADAC\\
\midrule
No class weighting&31.21&30.86\\
Equal local steps&43.35&44.03\\
Live head BN&34.36&34.00\\
Ten clients&40.66&40.69\\
Approximately IID, balanced sizes&48.41&48.47\\
\bottomrule
\end{tabular}
\end{table}

Equal-step training uses replacement sampling
to control the number of local optimization
steps. Live BN aggregates floating running
statistics and retains maximum integer counters
within the trainable head.
Balanced-size allocation also changes class
heterogeneity, and therefore does not identify
an isolated causal effect of client size.

\subsection{Class-level performance}

\begin{figure}[ht]
\centering
\includegraphics[width=.48\linewidth]
{figures/confusion_ham.pdf}
\includegraphics[width=.48\linewidth]
{figures/confusion_pad.pdf}
\caption{Row-normalized confusion matrices
for directional LADAC on HAM10000 (left)
and PAD-UFES-20 (right). Counts are pooled
over three predictions of the same held-out
test set; these are not independent patients.}
\end{figure}

For HAM10000, mean class F1 ranges from
25.15 percent for dermatofibroma to
82.79 percent for melanocytic nevi.
On PAD-UFES-20, squamous cell carcinoma
remains challenging at 15.75 percent.
The low minority-class scores prevent any
claim of clinical readiness.

\subsection{Privacy and utility}

\begin{figure}[ht]
\centering
\includegraphics[width=.85\linewidth]
{figures/privacy.pdf}
\caption{Mean test macro F1 under the separate,
unweighted, fixed-final-round privacy protocol.
The Gaussian experiment has an idealized
single-run budget of $\epsilon=5.8565$
at $\delta=10^{-5}$.}
\end{figure}

Share-based aggregation approximately preserves
the plain aggregate performance.
Joint clipping and Gaussian perturbation,
however, substantially reduce utility:
directional LADAC decreases from 42.75 to
9.64 percent macro F1. The result illustrates
the difficulty of client-level privacy in
a small federation with high-dimensional
messages. The experiment does not establish
a complete privacy--utility curve.

\subsection{Communication accounting}

The HAM10000 trainable head contains 4,724,231
parameters. Assuming FP32 point-to-point
transmission, five clients and 30 rounds,
model-only exchange requires approximately
5.67 GB in total.
Exchanging full model and control vectors
requires approximately 11.34 GB.
The adapted FedLAMA parameter-transfer
count corresponds to approximately 4.35 GB.

These estimates exclude network metadata,
setup, protocol messages and retransmissions.
The private directional variant additionally
communicates direction vectors and two
fixed-point shares. Consequently, neither
communication efficiency nor deployed
network performance is established.

\section{Discussion}

Directional disagreement provides a more direct
geometric measure of update conflict than
variation in update magnitudes. Its conceptual
advantage does not imply superior optimization.
The experiments reveal small benefits relative
to the norm-based variant but inconsistent
performance relative to established baselines.

The supplementary experiments illustrate
sensitivity to class weighting, normalization
and optimization schedules. The findings do
not establish that any one factor causally
explains all observed performance differences.

The fixed feature extractor and two parameter
groups restrict the scope of the investigation.
Furthermore, uniform client weighting,
simulated institutions and three random seeds
limit generalization. The two datasets are
evaluated independently rather than through
cross-dataset transfer.

The centralized feature cache is a simulation
convenience, not a deployed privacy-preserving
medical system. Global class counts are used
in the nonprivate protocol.
The privacy experiment assumes trusted
aggregate release, fixed membership and
noncolluding share recipients; it does not
certify finite-precision Gaussian sampling
or resistance to real-world adversaries.

Future research should examine public
low-dimensional update representations,
larger federations, validation-only
hyperparameter selection and external
institutional cohorts.

\section{Conclusion}

We evaluated a directional disagreement-aware
control correction mechanism for federated
skin-lesion classification under matched
heterogeneous conditions. Normalized
direction statistics address a conceptual
limitation of magnitude-based adaptation,
but the observed improvements do not
establish superiority over conventional
control correction or uniform averaging.

The privacy diagnostic further demonstrates
that formal privacy objectives may impose
substantial utility costs in small,
high-dimensional federations.
The study supports a cautious assessment
of adaptive correction and motivates more
efficient private optimization mechanisms.

\section*{Declarations}

\textbf{Data availability.}
The experiments use the publicly available
HAM10000 and PAD-UFES-20 datasets.

\textbf{Code availability.}
The accompanying implementation and
experimental configurations should be
archived with the final reproducibility
materials.

\textbf{Ethics, funding, competing interests
and author contributions.}
To be confirmed by the authors before submission.

\textbf{AI-assisted preparation.}
The authors should disclose AI assistance
in drafting, coding and visualization
according to the chosen journal's policy.
All scientific claims and experimental
materials require author verification.

\begin{thebibliography}{99}

\bibitem{fedavg}
McMahan et al.
Communication-efficient learning of deep
networks from decentralized data.
AISTATS, 2017.

\bibitem{fedprox}
Li et al.
Federated optimization in heterogeneous networks.
MLSys, 2020.

\bibitem{scaffold}
Karimireddy et al.
SCAFFOLD: Stochastic controlled averaging for
federated learning.
ICML, 2020.

\bibitem{fednova}
Wang et al.
Tackling the objective inconsistency problem
in heterogeneous federated optimization.
NeurIPS, 2020.

\bibitem{fedadam}
Reddi et al.
Adaptive federated optimization.
ICLR, 2021.

\bibitem{fedlama}
Lee et al.
Layer-wise adaptive model aggregation for
scalable federated learning.
arXiv:2110.10302.

\bibitem{bonawitz}
Bonawitz et al.
Practical secure aggregation for privacy-preserving
machine learning.
ACM CCS, 2017.

\bibitem{zcdp}
Bun and Steinke.
Concentrated differential privacy:
Simplifications, extensions, and lower bounds.
TCC, 2016.

\bibitem{resnet}
He et al.
Deep residual learning for image recognition.
CVPR, 2016.

\bibitem{ham}
Tschandl, Rosendahl and Kittler.
The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common
pigmented skin lesions.
Scientific Data, 2018.

\bibitem{pad}
Pacheco et al.
PAD-UFES-20: A skin lesion dataset composed
of patient data and clinical images collected
from smartphones.
Data in Brief, 2020.

\end{thebibliography}

\end{document}
"""

# Correct TikZ node font option.
tex = tex.replace(
    "fontsize=\\small",
    "font=\\small"
)

(OUT/"main.tex").write_text(tex,encoding="utf-8")

(OUT/"README.txt").write_text(
    "Compile main.tex twice with pdfLaTeX "
    "or upload the ZIP to Overleaf.\n"
    "Figures are generated from experimental values.\n"
    "Before submission: verify author details, "
    "declarations, citations, baseline implementations "
    "and target journal requirements.\n",
    encoding="utf-8"
)

# Compile automatically if LaTeX is installed.
if shutil.which("pdflatex"):
    for _ in range(2):
        proc = subprocess.run(
            ["pdflatex","-interaction=nonstopmode",
             "-halt-on-error","main.tex"],
            cwd=OUT
        )
        if proc.returncode != 0:
            print("LaTeX compilation failed; check main.log")
            break

with zipfile.ZipFile(
    "LADAC_Final_Paper.zip",
    "w",zipfile.ZIP_DEFLATED
) as z:
    for f in OUT.rglob("*"):
        if f.is_file() and f.suffix in {
            ".tex",".pdf",".svg",".txt"
        }:
            z.write(f,f.relative_to(OUT))

print("Created: LADAC_Final_Paper.zip")
