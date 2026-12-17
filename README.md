# On computable convergence of nonlinear maps in finite precision

Code and manuscript for:

> E. G. Nepomuceno, E. M. A. M. Mendes, D. C. R. Oliveira, A. S. L. O. Campanharo, D. N. Butusov.
> *On computable convergence of nonlinear maps in finite precision*. Submitted to *Nonlinear Science* (Elsevier), 2026.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erivelton-nepomuceno/26disconected-set/blob/main/R0/code/reproduce_all.ipynb)
[![reproduce](https://github.com/erivelton-nepomuceno/26disconected-set/actions/workflows/reproduce.yml/badge.svg)](https://github.com/erivelton-nepomuceno/26disconected-set/actions/workflows/reproduce.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25305384.svg)](https://doi.org/10.5281/zenodo.25305384)

## What the paper shows

The stability set of an unstable fixed point or periodic orbit (the points whose
exact orbits land on it) is dense for topologically exact maps. Every rounding
interval therefore contains starting points with different exact limits, and
extra precision only delays the loss of an unstable regime by
ln 10 / ln|f'(x*)| iterations per decimal digit. The analysis covers the
logistic map, the sine map, several chaotic parameter values of both families,
and the two-dimensional Lozi map.

## Repository layout

```
R0/                    first submission (R0)
  paper/               LaTeX source (elsarticle), bibliography, highlights, figures
  code/
    reproduce_all.py   single script: every number and figure in the paper
    reproduce_all.ipynb the same code as a Jupyter/Colab notebook, one section per figure
    requirements.txt   numpy, scipy, mpmath, matplotlib
    results.txt        reference output, for comparison with your own run
    figures/           reference figures fig01.pdf ... fig14.pdf
.github/workflows/     continuous check that the script still reproduces results.txt
```

## Reproducing the results

```bash
cd R0/code
python -m pip install -r requirements.txt
python reproduce_all.py      # about 3 minutes; writes figures/ and results.txt
```

The computation is deterministic (no random numbers). Apart from the first line,
which records the Python and library versions, your `results.txt` should match
the committed one. Or click the Colab badge above and choose *Runtime > Run all*;
the last cell downloads `results.zip`.

| Paper | Content | Section of the script/notebook |
|---|---|---|
| Fig. 1 | finite vs exact precision, logistic map | Fig. 1 |
| Figs. 2-5 | stability sets, Kolmogorov-Smirnov test | Figs. 2-5 |
| Fig. 6 | two algebraically identical implementations | Fig. 6 |
| Figs. 7-9 | loss of the period-4 orbit | Figs. 7-9 |
| Fig. 10 | two numbers, one binary32 value, two regimes | Sec. 4.5 |
| Figs. 11-12 | sine map | Section 5 |
| Fig. 13 | other chaotic parameters | Section 6 |
| Fig. 14 | Lozi map | Section 7 |

## Building the paper

```bash
cd paper
pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

Requires the `elsarticle` class (included in TeX Live and on Overleaf).

## Citation

See `CITATION.cff`, or use the Zenodo DOI above for the archived version.

## Licence

Code (`R0/code/`): MIT, see `LICENSE`.
Paper text and figures (`R0/paper/`): CC BY 4.0, see `R0/paper/LICENSE`.

## Contact

Erivelton G. Nepomuceno, Maynooth University, Ireland.
