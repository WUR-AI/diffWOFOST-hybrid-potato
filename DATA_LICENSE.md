# Data licence

The trial inputs and the fitted weights are separate from the EUPL code licence.

## Field observations and weather

`data/obs`, `data/weather`, and `data/matched_observations.csv` come from:

> Ten Den, T., van de Wiel, I., van Evert, F., van Ittersum, M., de Wit, A.,
> & Reidsma, P. (2024). *Agronomic dataset on potato growth and yield in the
> Netherlands.* Harvard Dataverse.
> https://doi.org/10.7910/DVN/1LC6W7

Licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International (CC BY-NC-SA 4.0). Attribute the authors, do not use the data
commercially, and share adaptations under the same licence.

## Crop, soil, site, and fertiliser schedules

`data/crop`, `data/soil`, `data/site`, and `data/agro` are the WOFOST 8.1/SNOMIN
inputs for the unshaded Lelystad and Vredepeel treatments in Berghuijs et al.
(2026), with Herman Berghuijs's corrected fertiliser dates. The agro files in
this repository use that corrected schedule. For fully irrigated Markies at
Lelystad in 2020 the high rate is 420 kg N/ha.

> Berghuijs, H. N. C., et al. (2026). Field Crops Research.
> https://doi.org/10.1016/j.fcr.2026.110396

## Saved networks

The weight files under `results/` were trained on these trials. Treat them as
adaptations of the field data and keep the CC BY-NC-SA 4.0 terms.
