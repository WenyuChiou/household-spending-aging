# Simulating U.S. Household Spending Under Population Aging Using Large Language Models

**Wenyu Chiou and Hongyu Deng** · Lehigh University · 2026

[Preprint on alphaXiv](https://www.alphaxiv.org/abs/2612.llm-household-spending-aging) · [Paper PDF](https://wenyuchiou.github.io/assets/household-spending-v116.pdf) · [Download code and saved results](https://github.com/WenyuChiou/household-spending-aging/archive/refs/heads/main.zip) · [Prepared inputs](https://github.com/WenyuChiou/AutoResearchAgent/raw/c1b429a975f42d841e6d6079b090d7bc6f6b3b1e/course-final/household-spending-run-inputs.zip)

How would U.S. household spending change if a larger share of households were headed by older adults? This repository contains the quarterly household simulator, the gasoline market model, and the saved results used in the paper. It also lets you reproduce the published comparisons without running a language model.

## Reproduce the results

Run these commands from the repository root after cloning or extracting the code ZIP. The first two use only the Python standard library. The verifier requires Python 3.11 or later. We checked the calculations with Python 3.14.

```sh
python verify.py
python study/replay/scripts/reproduce_forward_summaries.py
```

The second command prints the U.S. spending summaries for SQ2 and the 2030 gasoline feedback estimates for SQ3. It checks the calculations against the archived tables. The `q4_year_over_year` series compares each fourth quarter with the same quarter a year earlier. The historical output key `sq3.table_4` refers to the annual feedback comparison.

To reproduce the historical figure and score table, install Matplotlib in your Python environment and run the plotting script.

```sh
python -m pip install matplotlib==3.10.7
python study/replay/scripts/plot_sq1_comparison.py study/replay/data reproduced-sq1
```

Open `reproduced-sq1/figure-verification.json` for the scores. The script draws the figure from the archived regional series. Font availability can affect the appearance of the figure.

## Find the code for each question

| Question | Simulation | Evidence |
| --- | --- | --- |
| **SQ1** · How well does the simulation reproduce past spending? | [Quarterly household decisions](study/simulation/output/ce-quarterly-spending-2021-2025/region-age-eight-groups/group-pilot-v3/household-cohort-12q-20261113/run_warmup.py) | [Historical comparison](study/replay/scripts/plot_sq1_comparison.py) |
| **SQ2** · How does a change in the age mix affect spending with prescribed prices? | [One-way simulation](study/simulation/output/ce-quarterly-spending-2021-2025/sq2-full-one-way-five-seeds-20261129/run_one_way.py) | [Quarterly spending by seed](study/replay/data/five-run-sq2-quarterly-by-seed.csv) |
| **SQ3** · How much does feedback through gasoline prices change that estimate? | [Paired market simulations](study/simulation/output/ce-quarterly-spending-2021-2025/sq3-vehicle-anchors-five-seeds-20261129/run_vehicle_matched.py) | [Regional feedback estimates](study/replay/data/sq3-regional-quarterly-paired-effects.csv) |

The historical comparison covers four U.S. regions and two age groups, 45–54 and 65+. The displayed replay uses adjustments chosen after inspecting the historical period. Its scores measure historical fit. The verification file reports the original model output separately.

The forward simulations use 500 starting profiles and a common price and income path. Each scenario raises the share of households with a reference person aged 65 or older by 0, 5, 10, or 15 percentage points by 2030. SQ3 pairs each scenario with and without gasoline price feedback. The bands show the range across five seeds under these assumptions.

## Run a new simulation

The [prepared input ZIP](https://github.com/WenyuChiou/AutoResearchAgent/raw/c1b429a975f42d841e6d6079b090d7bc6f6b3b1e/course-final/household-spending-run-inputs.zip) contains the 200 historical profiles, 500 forecast starting states, scenario weights, and fuel market inputs. To check the original ZIP before extraction, run `python verify.py household-spending-run-inputs.zip`. Extract it inside `study/` so that its `simulation/` directory lines up with the source tree. Read `RUN-INPUTS.md` and the [original setup notes](study/README.md) before starting.

A new model run needs the Windows environment, Ollama, and the model snapshot recorded in the [SQ2 settings](study/settings/sq2.json) and [SQ3 settings](study/settings/sq3.json). The original SQ2 launcher also checks per-household prompts and completion records that are outside the public release. The public inputs alone cannot restart that campaign. The commands above reproduce the reported summaries from saved outputs.

## Provenance and citation

The files under [study/](study/) preserve the bytes of the [original public code package](https://github.com/WenyuChiou/AutoResearchAgent/raw/c1b429a975f42d841e6d6079b090d7bc6f6b3b1e/course-final/household-spending-project-code.zip). The [manifest](study/manifest.json) records the files and the changes made when packaging the source. The [upstream license](LICENSE) and [notice](NOTICE) are included with the code. See [CITATION.cff](CITATION.cff) to cite the preprint.
