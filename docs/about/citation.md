# Citation

If jumpax contributes to your work, please cite both the software and the
paper that introduced the method.

## The software

<div class="jx-badges" markdown>

![DOI pending](https://img.shields.io/badge/DOI-pending-a9cbd3?style=flat-square)

</div>

jumpax will be archived on [Zenodo](https://zenodo.org), which assigns a DOI to
every release. Until the first archive exists, cite the repository and version.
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
  note    = {DOI pending}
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
