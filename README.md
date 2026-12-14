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

![The learned allocation network inside the WOFOST simulator and its training loop](docs/learned_allocation_diagram.png)

The **LSTM** is a data-driven reference. It predicts LAI, leaf, stem and tuber dry matter, and leaf and tuber nitrogen using weather, management, and site, soil and cultivar descriptors. Its training includes tuber dry matter. We report the mean of three run-level scores.

## Evaluation on 2020

The network is scored on 2020 only. That season was not used for fitting. Scores below are for WOFOST and for WOFOST with the learned allocation, with the LSTM as a reference.

- **Canopy.** LAI RMSE through the observed N2 canopy peak was **0.93 m²/m²** for WOFOST and **0.55 m²/m²** for the learned allocation, across 114 treatment-date means. At N0 the two scores were 1.31 and 0.57. The LSTM's mean RMSE over the same dates was 1.46.
- **Harvest.** Tuber dry-matter RMSE was **2.51 t/ha** for WOFOST and **2.14 t/ha** for the learned allocation, across 36 treatment means. The mean N2–N0 harvest contrast was **0.57 t/ha** and **2.03 t/ha**, compared with **2.55 t/ha** observed. The LSTM's mean contrast was 2.21 t/ha, with a mean harvest RMSE of 3.42 t/ha.
- **Variation across treatments.** Under partial irrigation, harvest RMSE was 3.08 t/ha for WOFOST and 2.39 t/ha for the learned allocation. Under full irrigation the scores were 1.77 and 1.86 t/ha. Seasonal leaf nitrogen RMSE was 12.68 kg N/ha for WOFOST and 14.02 kg N/ha for the learned allocation.

![Learned multipliers, seasonal LAI in fully irrigated Fontane at Lelystad, and harvest response across all treatment groups](docs/case_study_results.png)

The multipliers declined across the simulated nitrogen stress range even though the fit allowed nonmonotonic curves. The result is consistent with the direction of the canopy response to nitrogen shortage, but the learned relationship may also compensate for errors in simulated N supply or other processes. The 2020 comparison describes performance in a second season at these sites; broader transfer and the physiological mechanism require independent evidence.

## Code and seasonal plots

- [Allocation notebook](docs/notebooks/learned_allocation.ipynb) — the partitioning class, the training loss, and the learned rule. [Open it in Colab](https://colab.research.google.com/github/WUR-AI/diffWOFOST-hybrid-potato/blob/44ccd0d3c8d029a3dbed4730d1b9255d63b25ce9/docs/notebooks/learned_allocation.ipynb).
- [Seasonal crop-variable PDF](https://github.com/WUR-AI/diffWOFOST-hybrid-potato/blob/3e96bf36b6d1b6c222849be88195d966dde7dd4e/docs/tenden_nitrogen_process_learning_crop_variables.pdf) — daily trajectories for all site–cultivar combinations in 2019 and 2020. The plots compare the two WOFOST variants and the field data; the LSTM appears in the score summaries.
- [2020 RMSE and bias by site, cultivar, irrigation and nitrogen rate](results/manuscript/2020_errors_by_stratum_and_seed.csv) and [harvest N2–N0 contrasts](results/manuscript/2020_harvest_n2_minus_n0.csv).
- Fit the allocation network with `python -m hybrid_potato.train_shoot_allocation` and the LSTM with `python -m hybrid_potato.lstm`. Replay the saved weights with `python -m hybrid_potato.replay_figure3`. The scripts document the loss, the optimizer and the files they write.

The inputs live in `data/` and the analysis code in `hybrid_potato/`.

## Licence

The code uses EUPL-1.1, the same licence as [diffWOFOST](https://github.com/WUR-AI/diffWOFOST). See [DATA_LICENSE.md](DATA_LICENSE.md) for field data, model inputs, and checkpoints.
