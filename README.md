# **README**

This repository provides a **MontePython likelihood** for the **auto- and cross-angular power spectra** involving the **DESI Legacy Survey**, **Planck CMB lensing**, and **Planck CMB temperature**.

Specifically, it includes:

- Galaxy auto-correlation: $C_\ell^{gg}$
- Galaxy–lensing cross-correlation: $C_\ell^{\kappa g}$
- Galaxy–temperature cross-correlation: $C_\ell^{tg}$

## **Theory model**

The theoretical predictions are computed using **plk20_clgg_clkg_cltg**, a theory engine based on **swiftCl**:

https://cosmo-gitlab.phys.ethz.ch/cosmo_public/swiftcl

```
cd plk20_clgg_clkg_cltg
pip install -e .
```

## **Data**

- The $C_\ell^{gg}$ and$ C_\ell^{\kappa g}$ data are taken directly from **MaPar**: https://github.com/NoahSailer/MaPar
- The $C_\ell^{tg}$ spectrum is measured using **NaMaster**.



## Reference

If you use this package in your work, we would be grateful if you cite the following paper:

```
@article{Lu:2025sjg,
    author = "Lu, Zhiyu and Simon, Th{\'e}o",
    title = "{A new multiprobe analysis of modified gravity and evolving dark energy}",
    eprint = "2511.10616",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "11",
    year = "2025"
}
```

The following works are also essential to the development of this package and should be cited where appropriate.

```
@article{Sailer:2024jrx,
    author = "Sailer, Noah and others",
    title = "{Cosmological constraints from the cross-correlation of DESI Luminous Red Galaxies with CMB lensing from Planck PR4 and ACT DR6}",
    eprint = "2407.04607",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    doi = "10.1088/1475-7516/2025/06/008",
    journal = "JCAP",
    volume = "06",
    pages = "008",
    year = "2025"
}


@article{Reymond:2025ixl,
    author = "Reymond, Laura and Reeves, Alexander and Zhang, Pierre and Refregier, Alexandre",
    title = "{$\texttt{SwiftC}_\ell$: fast differentiable angular power spectra beyond Limber}",
    eprint = "2505.22718",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "5",
    year = "2025"
}
```

