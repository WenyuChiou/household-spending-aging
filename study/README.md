# U.S. household spending simulation

This archive accompanies *Simulating U.S. Household Spending Under Population Aging Using Large Language Models*. It includes the study's simulation source, final aggregate inputs for reproducing the reported summaries, and the settings that identify the five-seed forecast campaigns.

## Reproduce the reported results from saved outputs

Extract the archive and run these commands from the extracted folder. The first command uses only the Python standard library. The second needs Matplotlib. These commands use saved aggregate outputs and make zero model calls.

```text
python replay/scripts/reproduce_forward_summaries.py
python replay/scripts/plot_sq1_comparison.py replay/data reproduced-sq1
```

The first command reconstructs the U.S. fourth-quarter growth table and the 2030 annual gasoline-feedback comparison. The second redraws the historical series and writes the reported method scores and the raw model diagnostic in `reproduced-sq1/figure-verification.json`. The regional paired estimates underlying the final gasoline figure are in `replay/data/sq3-regional-quarterly-paired-effects.csv`. The separate `validation/aggregate-reproduction-v19.zip` includes the baseline and market-validation checks, with its own README.

## Simulation source

The files in `simulation/` retain their study workspace structure. The path prefix below is relative to `simulation/`.

| Comparison | Study entry point |
| --- | --- |
| SQ1 historical households | `output/ce-quarterly-spending-2021-2025/region-age-eight-groups/group-pilot-v3/household-cohort-12q-20261113/run_warmup.py` |
| SQ2 five-seed scenario simulation with prescribed gasoline prices | `output/ce-quarterly-spending-2021-2025/sq2-full-one-way-five-seeds-20261129/run_one_way.py` |
| SQ3 paired gasoline feedback | `output/ce-quarterly-spending-2021-2025/sq3-vehicle-anchors-five-seeds-20261129/run_vehicle_matched.py` |

See `settings/sq2.json` and `settings/sq3.json` for the recorded model identifiers, model digests, temperature, seeds, scenarios and input checksums. The forward runs used the same 500 starting household profiles, Gemma 4 12B, temperature 0.7 and seeds 42, 1729, 4099, 8191 and 16381. `manifest.json` verifies the archived files and records the portable source changes.

Use the [original public source archive](https://github.com/WenyuChiou/AutoResearchAgent/tree/e77c1afd54089d83929d644088230e0eb6f48c8e/course-final) when resuming an already sealed SQ3 execution. That receipt pins the original prompt-module bytes.

### Inputs for a fresh model run

The original campaign scripts require Windows, local Ollama, and the archived study input tree. A full rerun requires the prepared historical cohort and saved household starting states, the matching macro path and population weights, and the SQ3 fuel anchors and national market inputs identified by the checksums in the settings. Use the code alongside those inputs in the recorded layout. The archive includes public price assumptions, reporting aggregates, and a placeholder prompt guide. The original Windows campaign also expects archived per-household requests and accepted responses, saved state receipts and the manifest paths recorded in the study workspace. A fresh SQ2 batch needs the locally confirmed SQ3 listener's port and process ID following the check step. Use the released replay commands to verify reported results without access to those individual records.

- **SQ1** uses the Consumer Expenditure Interview Survey for household profiles and observed spending. The survey data initialization and quarterly simulator are beside `run_warmup.py`. [BLS public-use microdata](https://www.bls.gov/cex/pumd.htm) · [BLS Consumer Price Index](https://www.bls.gov/cpi/)
- **SQ2** uses the saved 2025 household states and the prepared price and income paths. The path preparation scripts are in `sq2-age-composition-v1/forward-2030/`. From that Windows study environment, run `run_one_way.py check` before launching the batch. The check validates its inputs. The batch requires a configured local Ollama listener. [CBO economic data](https://www.cbo.gov/data/economic-data)
- **SQ3** builds fuel inputs with `prepare_vehicle_fuel.py` and runs paired scenarios with `run_vehicle_matched.py`. Use the same starting states and the market basis in the recorded settings. [EIA gasoline data](https://www.eia.gov/petroleum/gasdiesel/) · [FHWA Highway Statistics](https://www.fhwa.dot.gov/policyinformation/statistics.cfm)

Start with the archived-results commands when reviewing the course project. They reproduce computations on the saved runs. Fresh LLM calls require the additional inputs above and can yield new model responses.

