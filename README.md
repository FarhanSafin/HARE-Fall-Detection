# HARE: Human Activity Recognition for Fall Events

Benchmark code for the HARE dataset: an indoor CCTV video dataset for
fall detection, recorded with four fixed cameras in a Bright-Light Session
(colour) and a Dark Session (greyscale).

- **Dataset:** https://doi.org/10.5281/zenodo.24432866 (the split CSV files are included in the dataset download)
- **Paper:** link will be added after publication

## Dataset at a glance

| | Bright-Light Session (`DAY`) | Dark Session (`NIGHT`) |
|---|---|---|
| Clips | 5,297 | 2,046 |
| Identities | 24 | 6 (2 also in Bright-Light) |
| Video | H.264, 30 FPS, colour, 1920×976 (500 clips 1280×650) | H.264, 30 FPS, greyscale, 1920×976 |

32 volunteers were recorded, 28 distinct identities could be distinguished in the clips.
Each clip shows one person.

Classes: `FALL` (Fall), `NGD` (Getting Down), `NGU` (Getting Up), `SIT` (Sitting), `WALK` (Walking).

Download `HARE_DAY.zip` and `HARE_NIGHT.zip` from the dataset page and unzip both
into the same folder. This gives:

```
HARE/DAY/{FALL,NGD,NGU,SIT,WALK}/*.mp4|*.mov
HARE/NIGHT/{FALL,NGD,NGU,SIT,WALK}/*.mp4
```

## Participant-disjoint split

No participant appears in more than one partition, so no camera view of the
same event can leak from training into testing.

The two split files, `hare_day_split.csv` and `hare_night_split.csv`, are included
in the dataset download (not in this repository).

**`hare_day_split.csv`** (Bright-Light Session), one row per clip:

| column | meaning |
|---|---|
| `rel_path` | location of the clip after unzipping, e.g. `HARE/DAY/FALL/xxx.mp4` |
| `file`, `class` | file name and activity class |
| `split` | `train`, `val`, `test`, or `excluded` (could not be attributed to one person) |
| `group_id` | identity group (participants that could not be separated are kept together) |
| `participants` | pseudonymous participant IDs in that group |

| split | identities | clips |
|---|---|---|
| train | 8 | 3,707 |
| val | 6 | 417 |
| test | 10 | 1,057 |
| excluded | – | 116 |

**`hare_night_split.csv`** (Dark Session), one row per clip: `rel_path`, `file`,
`class`, `participant`, and `fold` (1–3 = participant-disjoint folds, 0 = participant unknown).
In the benchmark the Dark Session is used only for testing. `P08` also belongs to
the Bright-Light training partition, the *Dark unseen* test set excludes it.

## Running the benchmark

```bash
pip install torch torchvision transformers pytorchvideo decord scikit-learn numpy pandas

# Bright-Light train -> test on Bright-Light test, Dark, and Dark unseen
python hare_benchmark_v2.py --exp day --model videomae \
    --day_root /path/to/HARE/DAY --day_csv /path/to/hare_day_split.csv \
    --night_root /path/to/HARE/NIGHT --night_csv /path/to/hare_night_split.csv --seeds 0

# add --gray_test to also evaluate the Bright-Light test clips in greyscale
```

Models: `videomae`, `x3d_m`, `vivit`, `timesformer`.
Other protocols (`--exp`): `night_cv` (Dark -> Dark, 3 folds), `night2day`, `mixed_cv`.
Defaults match the paper: AdamW 5e-5, weight decay 0.05, batch 2 × 4 accumulation,
3 epochs, best epoch by validation macro-F1.

Outputs go to `<out>/<exp>/<model>/<fold>/seed<k>/` (`metrics.json`,
`preds_*.csv`, `train_log.csv`) plus a `summary.csv` per model.

### Other scripts

- `make_day_split.py` copies the Bright-Light clips into `train/ val/ test/` folders from the manifest.
  Pass the folder that contains `HARE/` as `--day`:
  `python make_day_split.py --day /path/to/folder_with_HARE --out /path/to/DAY_SPLIT --csv hare_day_split.csv --run`
- `make_checksums.py` writes `SHA256SUMS.txt` and `MANIFEST.txt` for a release folder.

## Citation

If you use HARE, please cite the dataset (and the paper once published):

```bibtex
@dataset{hare_dataset2026,
  title     = {HARE: An Indoor CCTV Video Dataset for Fall Detection under Bright and Dark Lighting Sessions},
  author    = {Rabbi, Rawhatur and Siraj, Farhan Md. and Chaman, Ummay Maimona and Noor, Abtahi and Ahmed, Zonaed and Zereen, Aniqua Nusrat},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0},
  doi       = {10.5281/zenodo.24036092},
  url       = {https://doi.org/10.5281/zenodo.24036092}
}
```

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0 (see the dataset page).
