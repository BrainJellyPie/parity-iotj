# PARITY

Code for the manuscript "Physical Laws as Parity Checks for Decoding the Quantities and Units of IoT Channels" by Minhyeok Lee, Chung-Ang University.

PARITY determines the quantity and the unit of anonymous IoT channels from their values. A single-channel model scores each label of a channel, a search compares the channels with a library of physical laws, and a decoder combines both sources of evidence by message passing. The repository contains the model, the comparison methods, all experiments of the paper, and the scripts that write its tables and figures. It does not contain data, trained models, or results, which the scripts download or create.

## 1. Environment

The experiments run on a CPU and need no GPU. They were tested on Linux with Python 3.13 and the package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`mantis-tsfm` and `huggingface-hub` are needed only for the comparison with MantisV2, whose pretrained weights (`paris-noah/MantisV2`) are downloaded from Hugging Face at the first use.

| Variable | Meaning | Default |
| --- | --- | --- |
| `PARITY_DATA` | folder of the raw data | `data/` |
| `PARITY_CACHE` | folder of the windows, scores, and trained models | `cache/` |
| `PARITY_THREADS` | number of PyTorch threads | 2 |
| `OMP_NUM_THREADS` | number of threads of the other libraries | set by the libraries |
| `PARITY_ONLY` | comma-separated methods for `main.py SEED baselines` | all methods |

## 2. Input data

All data are public. `data_sources.csv` lists the title, source, license, and files of the 54 systems and of the weather archive, and `data_files.csv` lists the address, size, and MD5 checksum of each file.

```bash
python download_data.py            # about 1.8 GB, written to data/ and unpacked there
python download_data.py --check    # compares the files with the checksums
```

If a download fails, run the command again. Files that are already complete are skipped. A file can also be saved by hand under the path in the first column of `data_files.csv`. The Ventilation Meter uses only the first 9 MB of a compressed file of 305 MB, so the script requests only this part.

The first call of each loader converts the raw files and stores the result in `data/` as `systems.pkl`, `external.pkl`, and `external2.pkl`. Delete these files after a change of the raw data or of the loaders.

## 3. Running the experiments

All commands are started in the root folder of the repository.

```bash
bash run_all.sh                    # all stages
bash run_all.sh windows main       # selected stages
```

The stages depend on each other and must run in the order of this table.

| Stage | Content | Scripts |
| --- | --- | --- |
| `windows` | windows with random units and channel order | `build.py` |
| `main` | cross-validation on the 28 training systems | `main.py` |
| `heldout` | 26 held-out systems, larger models, pairwise classifier with laws | `external.py`, `external2.py`, `exp_r5.py`, `exp_r4.py` |
| `checks` | scale of the laws, algebra of unit errors, published labels | `audit.py`, `extras.py`, `exp_r2.py audit`, `exp_r7.py`, `exp_r8.py`, `exp_r10.py`, `exp_r13.py` |
| `tests` | parts of the method, law library, published units, processing time | `further.py`, `exp_r1.py`, `exp_r9.py`, `exp_r11.py`, `published_units.py`, `exp_r2.py low`, `exp_r2.py foreign`, `exp_r3.py` |
| `design` | design choices on the nine design systems | `dev2.py`, `dev_rounds.py` |
| `collect` | repair, field conditions, full enumeration, summaries | `aggregate.py`, `agg_v4.py`, `exp_r12.py`, `exp_r12x.py`, `exp_r12h.py`, `agg_v4b.py`, `stats5.py`, `agg5.py`, `stats6.py`, `text4.py`, `agg_r4.py` |
| `report` | tables and figures | `make_tables.py`, `make_fig_data.py`, `figures/make_method_figure.py`, `figures/make_figures.py`, `wrong_constant_matches.py`, `bms.py` |

The complete run takes many hours on a CPU, and the comparison methods in `main` need the largest part. For the results of PARITY alone on the training systems with one random seed, use

```bash
mkdir -p out cache
python build.py 0
python main.py 0 parity
```

Each script states its arguments in its first lines. `run_all.sh` creates the folders `out/` and `cache/`, which must exist before a script is started alone.

Windows, scores, and trained models are read from `cache/` if they exist. After a change of the model, the laws, or the windows, delete `cache/` and `out/`.

## 4. Evaluation protocol

The scripts apply the following conditions of the paper without further options.

- **Windows:** 256 consecutive samples of one site or device, random units, values rounded to five significant digits, random channel order. Each channel is missing with a probability of 15%, but at least three channels remain. Each system contributes 150 windows for each random seed (`data.draw`, `build.bank`).
- **Training systems:** 28 systems in seven folds of whole systems (`cv.FOLDS`). Each fold is labeled by models trained with the other six. The scores that train the reliability network come from single-channel models that have not seen the scored system (`cv.scorer_cv`).
- **Design systems:** nine of the 28 systems (`data.DEV`), used for the design choices by leaving out one system at a time (`dev2.py`, `dev_rounds.py`).
- **Held-out systems:** 26 systems, ten in `external.py` and 16 in `external2.py`, labeled by models trained with all 28 training systems. The main comparison uses the 22 of them that contain a law (`agg_v4.py`).
- **Random seeds:** 0, 1, and 2. Set Transformer uses the seeds 0 and 1 for the training systems and all three for the held-out systems, while InceptionTime and MantisV2 use 0 and 1. The tests in `exp_r3.py` and `exp_r2.py low` and the design choices use 0 and 1, and the larger models, the reduced training sets, the published units, the channels outside the vocabulary, the range check, the processing time, and the full enumeration use 0. `run_all.sh` contains these assignments.
- **Accuracy:** share of channels whose quantity and unit are both correct, averaged first within each system, then across the seeds and the systems. Confidence intervals of 95% come from 10,000 bootstrap resamples of the systems, and paired comparisons use the Wilcoxon signed-rank test with Holm correction (`agg_v4.py`, `stats5.py`, `make_tables.py`).
- **Repair:** 60 windows of each held-out system with laws for metadata with a given share of wrong labels and 40 for single wrong units. The settings of the comparison methods are the best ones for the test data, whereas PARITY uses fixed settings (`exp_r12.py repair`, `agg5.py`).
- **Field conditions:** 48 windows of each held-out system with laws for the published values and for independent errors, and 16 for the other conditions (`exp_r12.py field`).
- **Published labels:** 60 windows of each system for each seed, and 40 of each file of the weather archive. The beliefs are averaged across all windows and seeds (`exp_r2.py audit`, `exp_r10.py`, `exp_r8.py`, `exp_r13.py`).

## 5. Results

| Folder | Content |
| --- | --- |
| `cache/` | windows, scores, embeddings, and trained models |
| `out/*.pkl` | predictions and measurements of each experiment and random seed |
| `out/*.json` | summaries over systems and seeds, with confidence intervals and tests |
| `out/tables/*.csv` | values of the result tables (`table_3.csv` is Table III, `table_S7.csv` is Table S7 of the supplement) |
| `out/dev2_*.txt` | upper part of Table S10 |
| `figures/fig_data.json` | all values plotted in Figs. 2 to 8 |
| `figures/fig1_method.pdf` to `figures/fig8_robust.pdf` | figures of the paper, also as PNG |

| Item of the paper | Experiments |
| --- | --- |
| Fig. 2, Table S5 | `audit.py`, `extras.py residuals`, `extras.py coverage` |
| Fig. 3, Table III, Tables S11 to S18, S20, and S23 | `main.py`, `external.py`, `external2.py`, `exp_r5.py`, `exp_r1.py mech`, `exp_r9.py` |
| Fig. 4 | `extras.py trace` |
| Fig. 5, Tables S21 and S26 | `further.py`, `exp_r1.py mech`, `exp_r3.py`, `exp_r9.py`, `exp_r11.py` |
| Figs. 6 and 8, Tables S19 and S28 to S30 | `exp_r12.py` |
| Fig. 7, Tables S34 and S35 | `external.py station`, `exp_r2.py audit`, `exp_r7.py`, `exp_r8.py`, `exp_r10.py`, `exp_r13.py` |
| Tables S7 to S10 | `exp_r4.py`, `extras.py theory`, `dev2.py`, `dev_rounds.py` |
| Tables S22, S24, S25, and S27 | `exp_r12x.py`, `exp_r12h.py`, `exp_r3.py`, `main.py ablations`, `exp_r2.py low` |
| Tables S31 to S33 | `published_units.py`, `exp_r2.py foreign`, `exp_r1.py time` |
| Single numbers in the text | `text4.py`, `wrong_constant_matches.py`, `bms.py` |

## 6. Code structure

| File | Content |
| --- | --- |
| `units.py` | quantities, units, and typical ranges |
| `laws.py` | law library and search for matches |
| `data.py`, `external.py`, `external2.py` | loaders of the training systems and of the two sets of held-out systems |
| `build.py` | windows, descriptors, and matches |
| `model.py` | single-channel model (`fit_trees`, `score_trees`), reliability network, and decoder. The neural variant `Scorer` is not used in the paper |
| `cv.py` | folds and training for systems outside the training data |
| `baselines.py` | comparison methods |
| `theory.py` | algebra of unit errors |
| `robust.py`, `repair_fair.py` | degradations and repair methods that the experiments import. Both can also be run with a seed, but no table of the paper uses this output |

The comparison methods come from published work. Random forest and ExtraTrees use scikit-learn, LightGBM uses its own package, and MantisV2 uses `mantis-tsfm`. `baselines.py` implements compact versions of TabM (Gorishniy et al., ICLR 2025), InceptionTime (Fawaz et al., Data Mining and Knowledge Discovery 2020), Set Transformer (Lee et al., ICML 2019), and a conditional random field in the manner of Sato (Zhang et al., VLDB 2020).

Some names in the code differ from those in the paper.

| Code | Paper |
| --- | --- |
| `Scorer` | single-channel model |
| `Pairs + learned weights` | pairwise classifier with laws |
| `Law matching` | greedy law assignment |
| `Votes` | PARITY without the agreement among the channels of a match |
| `claimed` | recorded labels without repair |
| `check` (`ck`) | match of a law |

The names of four systems also differ. `data_sources.csv` gives both names.

## 7. Licenses

The license of this code has not been decided. The data keep the licenses of their providers (`data_sources.csv`), and one of them, Compressor Heat Recovery, excludes commercial use. The fonts `figures/Inter-*.ttf` are distributed under the SIL Open Font License 1.1 (`figures/Inter-LICENSE.txt`).
