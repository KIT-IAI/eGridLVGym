# data

Input data of the simulator: the grid (`1-LV-rural1--2-sw.pkl`), the vehicle distributions (`car_distributions.csv`)
and the electricity prices.

## Electricity prices

The prices are the spot market price according to § 3 No. 42a EEG, published by the German transmission system
operators at [netztransparenz.de](https://www.netztransparenz.de/de-de/Erneuerbare-Energien-und-Umlagen/EEG/Transparenzanforderungen/Marktpr%C3%A4mie/Spotmarktpreis-nach-3-Nr-42a-EEG)
in ct/kWh.

| File | Content |
|---|---|
| `spotmarket_01012023_30092025.csv` | original export, hourly values, 1 January 2023 to 30 September 2025 |
| `spotmarket_01102025_31102026.csv` | original export, quarter-hourly values, 1 October 2025 to 31 October 2026 |
| `spotmarket_reduced_quarters_2023_2024_2025.csv` | prepared prices of the calendar years 2023, 2024 and 2025 in one file |
| `spotmarket_reduced_quarters_2023.csv`, `…_2024.csv`, `…_2025.csv` | the same years as single files, each clipped and normalized on its own |

`utils/price_data_helper_netztransparenz.py` filters the original exports into the prepared files:

```
python utils/price_data_helper_netztransparenz.py
```

It converts the time stamps to local time, puts the prices on the 15-minute grid of the simulator, clips outliers and
normalizes the clipped price. The joint file holds the three years with one pair of clipping bounds and one
normalization, so that all three years are loaded once from a single CSV file. Its columns are `price` (ct/kWh),
`price_clipped`, `price_clipped_normalized` and `price_normalized`. The details of the preparation are documented at
the top of the script.

The simulator reads the joint file `spotmarket_reduced_quarters_2023_2024_2025.csv` (`egridlv_gym/envs/splits.py`, `PRICE_FILE`); the price of
step t of an episode with price year y is row offset(y) + t, with the offsets 0 (2023), 35 040 (2024) and 70 176 (2025).
`spotmarket_reduced_quarters_2023.csv` is the price file of earlier versions.
