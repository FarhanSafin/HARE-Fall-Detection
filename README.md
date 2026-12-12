# An indoor surveillance video dataset for fall detection under bright and low-light conditions

Benchmark code for the dataset: an indoor surveillance video dataset for
fall detection and activity recognition, recorded with four fixed cameras in a
Bright-Light Session (colour) and a Low-Light Session (greyscale).

- **Dataset:** https://doi.org/10.5281/zenodo.24432867 (the split CSV files and SHA-256 checksums are included in the dataset record)
- **Paper:** *An indoor surveillance video dataset for fall detection under bright and low-light conditions* (link will be added after publication)

## Dataset at a glance

| | Bright-Light Session (`DAY`) | Low-Light Session (`NIGHT`) |
|---|---|---|
| Clips | 4,299 | 1,439 |
| Frames | 835,270 (about 7.7 h) | 378,034 (about 3.5 h) |
| Identities | 24 | 6 (2 also in Bright-Light) |
| Video | H.264, 30 FPS, colour | H.264, 30 FPS, greyscale |
| Resolution | 1920×976 (400 clips 1280×650) | 1920×976 |
| Container | MP4 (992 clips MOV) | MP4 |

In total there are 5,738 clips and 1,213,304 frames. 32 volunteers were recorded,
and 28 distinct identities could be distinguished in the clips. Each clip shows
one person from one camera view. All falls are simulated.

Classes: `FALL` (Fall), `NGD` (Getting Down), `NGU` (Getting Up), `SIT` (Sitting), `WALK` (Walking).

| Session | Fall | Getting Down | Getting Up | Sitting | Walking | Total |
|---|---|---|---|---|---|---|
| Bright-Light | 909 | 206 | 753 | 536 | 1,895 | 4,299 |
| Low-Light | 129 | 241 | 263 | 113 | 693 | 1,439 |

Download `HARE_DAY.zip` and `HARE_NIGHT.zip` from the dataset page and unzip both
into the same folder. This gives:

```
HARE/DAY/{FALL,NGD,NGU,SIT,WALK}/*.mp4|*.mov
HARE/NIGHT/{FALL,NGD,NGU,SIT,WALK}/*.mp4
```

## Participant-disjoint split

The Bright-Light train, validation and test partitions are participant-disjoint.
Participants who could not be told apart are linked into one identity group, and
each participant or group, including every camera view of an event, stays in one
partition.

The two split files, `hare_day_split.csv` and `hare_night_split.csv`, are included
in the dataset download (not in this repository).

**`hare_day_split.csv`** (Bright-Light Session), one row per clip:

| column | meaning |
|---|---|
| `rel_path` | location of the clip after unzipping, e.g. `HARE/DAY/FALL/xxx.mp4` |
| `file`, `class` | file name and activity class |
| `split` | `train`, `val`, `test`, or `excluded` (released, but not used in the benchmark) |

Each row also has a pseudonymous participant label, which is blank for some clips.

| split | participants | clips |
|---|---|---|
| train | 8 | 2,976 |
| val | 6 | 352 |
| test | 10 | 864 |
| excluded | – | 107 |

Participant counts follow the recording review. The public CSV lists 7, 6 and 8
distinct non-empty labels in train, val and test.

**`hare_night_split.csv`** (Low-Light Session) has the same columns. Every clip is
assigned to `test`, and clips without a determined participant are labelled
`unattributed`.

| Low-Light test set | participants | clips |
|---|---|---|
| all | 6 | 1,439 |
| unseen | 5 | 1,143 |

Two Low-Light participants also appear in the Bright-Light Session: `P08` in the
training partition and one other in the validation partition. The *unseen* set
removes the 270 clips of `P08` and the 26 unattributed clips. It still includes
the participant shared with validation.

## Running the benchmark

```bash
pip install torch torchvision transformers pytorchvideo decord scikit-learn numpy pandas

# Bright-Light train -> test on Bright-Light test, Low-Light, and Low-Light unseen
python hare_benchmark_v2.py --exp day --model videomae \
    --day_root /path/to/HARE/DAY --day_csv /path/to/hare_day_split.csv \
    --night_root /path/to/HARE/NIGHT --night_csv /path/to/hare_night_split.csv --seeds 0

# add --gray_test to also evaluate the Bright-Light test clips in greyscale
```

Models: `videomae`, `x3d_m`, `vivit`, `timesformer`.

Training defaults match the paper: AdamW 5e-5, weight decay 0.05, batch 2 × 4
accumulation, 3 epochs, best epoch by validation macro-F1. The paper reports one
run with seed 0. Without `--seeds`, the script runs seeds 0, 1 and 2.

The script also has other protocols (`--exp`): `night_cv`, `night2day` and
`mixed_cv`. These are not reported in the paper.

Outputs go to `<out>/<exp>/<model>/<fold>/seed<k>/` (`metrics.json`,
`preds_*.csv`, `train_log.csv`) plus a `summary.csv` per model.

This repository does not include scripts for the paper's bootstrap intervals,
duration-matched analysis, figures or tables.

### Other scripts

- `make_day_split.py` copies the Bright-Light clips into `train/ val/ test/` folders from the manifest.
  Pass the folder that contains `HARE/` as `--day`:
  `python make_day_split.py --day /path/to/folder_with_HARE --out /path/to/DAY_SPLIT --csv hare_day_split.csv --run`
- `make_checksums.py` writes `SHA256SUMS.txt` and `MANIFEST.txt` for a release folder.

## Citation

If you use the dataset, please cite the dataset (and the paper once published):

```bibtex
@dataset{hare_dataset2026,
  title     = {An indoor surveillance video dataset for fall detection under bright and low-light conditions},
  author    = {Rabbi, Rawhatur and Siraj, Farhan Md. and Chaman, Ummay Maimona and Noor, Abtahi and Ahmed, Zonaed and Zereen, Aniqua Nusrat},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24432867},
  url       = {https://doi.org/10.5281/zenodo.24432867}
}
```

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0 (see the dataset page).
