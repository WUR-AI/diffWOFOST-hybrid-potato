# Learning nitrogen-sensitive biomass allocation in potato

Can a learned allocation rule improve WOFOST's response to nitrogen fertilizer? In this example, a small neural network adjusts how much new dry matter goes to leaves and stems. WOFOST still simulates the crop and soil day by day.

## Trials and models

We use the Dutch potato trials of [ten Den et al. (2024)](https://doi.org/10.7910/DVN/1LC6W7) at Lelystad and Vredepeel. The trials cover five cultivars across six site–cultivar combinations, two irrigation levels, and three nitrogen rates (N0, N1 and N2). Treatment means give 36 trajectories per year. We fit on 2019 and evaluate retrospectively on 2020 at the same sites. All three models use the recorded weather and management for this evaluation.

**WOFOST** uses the WOFOST 8.1/SNOMIN configuration with the calibrated cultivar parameters, soil inputs, initial conditions, and management from [Berghuijs et al. (2026)](https://doi.org/10.1016/j.fcr.2026.110396). In their simulations, low nitrogen supply led to greater overestimation of leaf area, and tuber yield responded weakly to fertilizer. Here we assume a maximum N uptake rate of 7.2 kg N ha⁻¹ d⁻¹ and a tuber N demand concentration of 1.4% of tuber dry matter in both WOFOST variants.

**WOFOST + learned allocation** maps simulated shoot nitrogen stress, $s=1-\mathrm{NNI}$, to a pair of multipliers. If $f_L$ and $f_S$ are the original whole-plant fractions allocated to leaves and stems, the updated fractions are

$$
f'_L=m_L(s) f_L,\qquad f'_S=m_S(s) f_S.
$$

Both multipliers equal one at zero stress. When they reduce allocation to leaves and stems, WOFOST gives the released share to roots and tubers in proportion to their original shares. The adjustment conserves newly produced dry matter. One network is shared across the 2019 trajectories. The loss uses LAI, leaf dry matter and stem dry matter through canopy peak, including their N2–N0 contrasts. Harvest yield is evaluated separately from that loss.

![The learned allocation network inside the WOFOST simulator and its training loop](learned_allocation_diagram.png)

The **LSTM** is a data-driven reference. It predicts LAI, leaf, stem and tuber dry matter, and leaf and tuber nitrogen using weather, management, and site, soil and cultivar descriptors. Its training includes tuber dry matter. We report the mean of three run-level scores. See [training](TRAINING.md) for the fitting procedures and settings.

## What changed in 2020?

- **Canopy.** LAI RMSE through the observed N2 canopy peak fell from **0.93 to 0.55 m²/m²** across 114 treatment-date means. The decrease was largest at N0, from 1.31 to 0.57. The LSTM's mean RMSE over the same dates was 1.46.
- **Harvest.** Tuber dry-matter RMSE fell from **2.51 to 2.14 t/ha** across 36 treatment means. The mean N2–N0 harvest contrast rose from **0.57 to 2.03 t/ha**, compared with **2.55 t/ha** observed. The LSTM recovered a comparable mean contrast (2.21 t/ha) with a mean harvest RMSE of 3.42 t/ha.
- **Variation across treatments.** Harvest RMSE fell under partial irrigation (3.08 to 2.39 t/ha) and rose slightly under full irrigation (1.77 to 1.86 t/ha). Seasonal leaf nitrogen RMSE also rose (12.68 to 14.02 kg N/ha).

![Learned multipliers, seasonal LAI in fully irrigated Fontane at Lelystad, and harvest response across all treatment groups](case_study_results.png)

The multipliers declined across the simulated nitrogen stress range even though the fit allowed nonmonotonic curves. The result is consistent with the direction of the canopy response to nitrogen shortage, but the learned relationship may also compensate for errors in simulated N supply or other processes. The 2020 comparison describes performance in a second season at these sites; broader transfer and the physiological mechanism require independent evidence.

## Results and replay

- [Allocation notebook](notebooks/learned_allocation.ipynb) — the partitioning class, the training loss, and the learned rule. [Open it in Colab](https://colab.research.google.com/github/WUR-AI/diffWOFOST-hybrid-potato/blob/3e96bf36b6d1b6c222849be88195d966dde7dd4e/docs/notebooks/learned_allocation.ipynb).
- [Download the crop-variable PDF](tenden_nitrogen_process_learning_crop_variables.pdf) for seasonal trajectories for all site–cultivar combinations in both years. Its plots compare the two WOFOST variants and the field data; the LSTM appears in the score summaries.
- [2020 RMSE and bias by site, cultivar, irrigation and nitrogen rate](../results/manuscript/2020_errors_by_stratum_and_seed.csv) and [harvest N2–N0 contrasts](../results/manuscript/2020_harvest_n2_minus_n0.csv). The replay also exports predictions at individual treatment dates.
- [Run or refit the models](TRAINING.md).
