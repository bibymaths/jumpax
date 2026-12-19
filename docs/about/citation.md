# Citation

If jumpax contributes to your work, please cite both the software and the
paper that introduced the method.

## The software

<div class="jx-badges" markdown>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25426383.svg)](https://doi.org/10.5281/zenodo.25426383)

</div>

Every release is archived on [Zenodo](https://doi.org/10.5281/zenodo.25426383). The concept DOI
[`10.5281/zenodo.25426383`](https://doi.org/10.5281/zenodo.25426383) always resolves to the latest version;
cite a version DOI (version 0.1.0: [`10.5281/zenodo.25426384`](https://doi.org/10.5281/zenodo.25426384)) when you need
results to be reproducible against an exact release.
Citation metadata is kept in
[`CITATION.cff`](https://github.com/bibymaths/jumpax/blob/main/CITATION.cff), and
GitHub's **Cite this repository** button exports it as APA or BibTeX.

```bibtex
@software{mishra2026jumpax,
  author  = {Mishra, Abhinav},
  title   = {jumpax: jump-diffusion generator matching for irregular time series in {JAX}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/bibymaths/jumpax},
  doi     = {10.5281/zenodo.25426384}
}
```

## The paper

jumpax implements the method of Pfohl et al. Please cite the paper when you use
the method or report results that build on it.

> O. Pfohl, J. Chemseddine, P. Hagemann, G. Steidl, C. Wald and T. Jahn.
> *A Jump-Diffusion Framework for Irregular Time Series Generation.*
> arXiv:2505.23215, 2026.
> [arxiv.org/abs/2505.23215](https://arxiv.org/abs/2505.23215)

```bibtex
@misc{pfohl2026jump,
  title         = {A Jump-Diffusion Framework for Irregular Time Series Generation},
  author        = {Pfohl, O. and Chemseddine, J. and Hagemann, P. and Steidl, G. and Wald, C. and Jahn, T.},
  year          = {2026},
  eprint        = {2505.23215},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA},
  doi           = {10.48550/arXiv.2505.23215},
  url           = {https://arxiv.org/abs/2505.23215}
}
```

The author list and category above come from the arXiv record. arXiv gives the
first names as initials only. Version 1 appeared in May 2025 and version 2,
which this package follows, in 2026.

!!! note "Independent implementation"

    jumpax is an independent implementation written from the paper. It is not
    the authors' code, and the authors' experiment code is not public.
