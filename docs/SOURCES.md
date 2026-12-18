# Mathematical references

| Reference | Implementation connection |
|---|---|
| [Bayesian Transfer Learning](https://arxiv.org/abs/2312.13484) | Background on transfer between domains and Bayesian approaches |
| [Murphy, Conjugate Bayesian analysis of the Gaussian distribution](https://ani.stat.fsu.edu/~debdeep/conjugate-Gaussian.pdf) | Known variance, unknown variance and multivariate Gaussian posterior and predictive laws |
| [Ibrahim and Chen, Power prior distributions for regression models](https://doi.org/10.1214/ss/1009212673) | Fixed historical likelihood powers in `power_prior` |
| [Carvalho and Ibrahim, On the normalized power prior](https://arxiv.org/abs/2004.14912) | Normalization when the historical discount is learned |
| [DerSimonian and Laird, Meta-analysis in clinical trials](https://pubmed.ncbi.nlm.nih.gov/3802833/) | Plug-in moment estimator for between-task variation |
| [Laurie, Calculation of Gauss-Kronrod quadrature rules](https://doi.org/10.1090/S0025-5718-97-00861-2) | Background on embedded quadrature rules. The 7/15 coefficients are checked against polynomial moments. |
| [Hobbs et al., hierarchical commensurate and power prior models](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134568/) | Scalar Gaussian departure variance in `Commensurate` |
| [Schmidli et al., robust meta-analytic-predictive priors](https://pubmed.ncbi.nlm.nih.gov/25355546/) | Mixing an informative prior with a weak component |
| [StatLect, Dirichlet distribution](https://new.statlect.com/probability-distributions/Dirichlet-distribution) | Normalized-Gamma construction behind grouping and conditional allocation |
| [Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) | Logarithmic score and CRPS, implemented with smaller losses preferred |
| [NIST DLMF §5.11](https://dlmf.nist.gov/5.11) | Stirling series for log Gamma and log Gamma differences |

The [mathematical guide](THEORY.md) states the specific assumptions and reductions used here. The examples use synthetic inputs. The references motivate the methods and do not constitute validation of this implementation.

See [multi-fidelity computation](MULTIFIDELITY.md#references-and-verification) for the Gaussian process, control-variate and multilevel sampling references.
