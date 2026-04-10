# Probabilistic Methods for Image Segmentation and Classification

This repository collects four experiments on Bayesian and probabilistic pattern-recognition methods for image segmentation and classification. Instead of preserving the original homework-style structure, the public version groups the work by task: single-feature Bayesian segmentation, Gaussian generative modeling with feature selection, predictive-versus-MAP Bayesian classification, and EM-based Gaussian mixtures.

## Bayesian Segmentation with a Single DCT Feature

This experiment uses the index of the **second-largest DCT coefficient** as a single discrete feature and applies a **Bayes minimum-error rule** to segment the cheetah image.

- **Main silhouette recovery** is already possible with a very compact hand-crafted feature.
- The dominant failure mode is **false-positive speckle noise** and **unsmooth boundaries**.
- The main limitation comes from **independent sliding-window decisions** and reliance on **one discrete feature**, which leaves the classifier sensitive to local noise.

![Bayesian segmentation mask](bayesian-segmentation-single-dct-feature/Segmentation%20Mask.jpg)

## Gaussian Modeling and Feature Selection

This experiment models foreground and background with **Gaussian class-conditional densities** and compares the full **64-dimensional representation** with a manually selected **best-8 feature subset**.

- **Best-8 feature selection** gives a cleaner segmentation mask than the full **64D Gaussian model**.
- The most useful dimensions are the ones with **well-separated means**, **low overlap**, and more distinctive foreground/background marginal shapes.
- The weaker 64D result is consistent with the **curse of dimensionality**: too many weak dimensions dilute the most informative features and make parameter estimation noisier.

![Best-8 segmentation mask](gaussian-feature-selection-for-segmentation/Mask_best-8D.png)

## Predictive Distribution Versus MAP Classification

This experiment compares **predictive distribution** and **MAP** classification under two prior strategies and multiple dataset sizes.

- With an **informative prior**, the error of **strategy 1** rises as prior influence weakens; with a **less helpful prior**, the error of **strategy 2** falls as the classifier becomes more data-driven.
- Both strategies **converge toward the ML regime** once the prior is effectively ignored, especially on the largest dataset.
- The **predictive distribution** is slightly worse than **MAP** because accounting for parameter uncertainty broadens the class density and increases overlap, especially for the smaller cheetah class.

<p align="center">
  <img src="predictive-vs-map-bayesian-classification/figs/S1_D4.png" alt="Strategy 1 on D4" width="48%">
  <img src="predictive-vs-map-bayesian-classification/figs/S2_D4.png" alt="Strategy 2 on D4" width="48%">
</p>

## EM for Gaussian Mixture Models

This experiment studies segmentation performance under different **EM initializations**, feature dimensions, and numbers of **Gaussian mixture components**.

- **Initialization sensitivity** is weak across the tested initialization pairs, which suggests that the EM solution is fairly stable for this dataset and model size.
- The best performance tends to sit in the **16-to-32-dimensional range**, where the representation is expressive without becoming too noisy.
- Varying the number of components shows a clear **underfitting-to-overfitting transition**: very small mixtures are too rigid, performance improves as flexibility increases, and the best overall result appears around **C = 16** before larger mixtures become less stable.

![Mixture-component comparison](em-gaussian-mixture-segmentation/various-C.png)

## Repository Layout

- `bayesian-segmentation-single-dct-feature/`: single-feature Bayesian segmentation code, figures, and `Project Description.pdf`.
- `gaussian-feature-selection-for-segmentation/`: Gaussian generative modeling, feature-selection results, and `Project Description.pdf`.
- `predictive-vs-map-bayesian-classification/`: predictive-distribution versus MAP comparison and `Project Description.pdf`.
- `em-gaussian-mixture-segmentation/`: EM and Gaussian-mixture experiments with `Project Description.pdf`.

## Naming Note

If you want a repository title that is more specific to the tasks than the current GitHub repo name, the cleanest umbrella name is:

**Probabilistic Methods for Image Segmentation and Classification**
