# HARE: Human Activity Recognition for Fall Events

Benchmark code for the HARE dataset: an indoor CCTV video dataset for
fall detection, recorded with four fixed cameras in a Bright-Light Session
(colour) and a Dark Session (greyscale).

- **Dataset:** link will be added after publication (the split CSV files are included in the dataset download)
- **Paper:** link will be added after publication

## Dataset at a glance

| | Bright-Light Session (`DAY`) | Dark Session (`NIGHT`) |
|---|---|---|
| Clips | 5,297 | 2,046 |
| Participants | 24 | 6 (2 also in Bright-Light) |
| Video | 1920×1080, 30 FPS, H.264, colour | 1920×1080, 30 FPS, H.264, greyscale |

Classes: `FALL` (Fall), `NGD` (Getting Down), `NGU` (Getting Up), `SIT` (Sitting), `WALK` (Walking).

The videos are organized by session and class:

```
DAY/{FALL,NGD,NGU,SIT,WALK}/*.mp4|*.mov
NIGHT/{FALL,NGD,NGU,SIT,WALK}/*.mp4
```

Unzip `DAY_DATASET.zip` into `DAY/` and `NIGHT_DATASET.zip` into `NIGHT/`.

## Participant-disjoint split

No participant appears in more than one partition, so no camera view of the
same event can leak from training into testing.

The two split files, `hare_day_split.csv` and `hare_night_split.csv`, are included
in the dataset download (not in this repository). Place them next to
`hare_benchmark_v2.py`, or pass their location with `--day_csv` and `--night_csv`.

**`hare_day_split.csv`** (Bright-Light Session), one row per clip:

| column | meaning |
|---|---|
| `rel_path` | path inside `DAY/` |
| `file`, `class` | file name and activity class |
| `split` | `train`, `val`, `test`, or `excluded` (could not be attributed to one person) |
| `group_id` | identity group (participants that could not be separated are kept together) |
| `participants` | pseudonymous participant IDs in that group |

| split | participants | clips |
|---|---|---|
| train | 8 | 3,707 |
| val | 6 | 417 |
| test | 10 | 1,057 |
| excluded | – | 116 |

**`hare_night_split.csv`** (Dark Session), one row per clip: `rel_path`, `file`,
`class`, `participant`, and `fold` (1–3 = participant-disjoint folds; 0 = participant unknown).
In the benchmark the Dark Session is used only for testing. `P08` also belongs to
the Bright-Light training partition; the *Dark unseen* test set excludes it.

## Running the benchmark

```bash
pip install torch torchvision transformers pytorchvideo decord scikit-learn numpy pandas

# Bright-Light train -> test on Bright-Light test, Dark, and Dark unseen
python hare_benchmark_v2.py --exp day --model videomae \
    --day_root /path/to/DAY --day_csv hare_day_split.csv \
    --night_root /path/to/NIGHT --night_csv hare_night_split.csv --seeds 0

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
- `make_checksums.py` writes `SHA256SUMS.txt` and `MANIFEST.txt` for a release folder.

## Citation

```bibtex
@article{hare2026,
  title  = {HARE: An Indoor CCTV Video Dataset for Fall Detection under Bright and Dark Lighting Sessions},
  author = {Rabbi, Rawhatur and Siraj, Farhan Md. and Chaman, Ummay Maimona and Noor, Abtahi and Ahmed, Zonaed and Zereen, Aniqua Nusrat},
  year   = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Dataset: see the dataset page.