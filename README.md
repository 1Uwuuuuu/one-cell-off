# One Cell Off

How much does a one-cell error in an occlusion mask cost? This CPU experiment keeps the damaged digit fixed and changes the mask reported to a distance classifier. It was developed using the [ARIS Codex workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/676f77f0b4bb0d6e76a9188517f550d60fe4b1e6/skills/skills-codex/research-pipeline).

## Reproduce

From the repository root, use a fresh Python 3.11 environment.

    python -m pip install -r requirements.txt
    python run.py --mode check --out results/check
    python run.py --mode pilot --out results/pilot
    python run.py --mode full --out results/main

Data are packaged with scikit-learn 1.6.1. No additional dataset download is required. Leave digits.csv.gz absent to use the packaged loader. The study uses 1,797 examples from [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It creates its own splits within this subset.

## Read the outputs

- **metrics.csv** contains 250 rows of accuracies on a 0–1 scale. Each seed contributes two clean rows and 48 occlusion conditions.
- **predictions.npz** contains positions, labels, indices and predictions. The eight columns for shifted policies correspond to the offsets in metadata.json.
- **metadata.json** records splits, checks, software versions and conditional paired bootstrap intervals. Reusing the output directory replaces earlier results.

For seed 0, filter metrics.csv to model 1nn, side 3 and black fill. Exact exclusion (oracle) scores 96.34% and shifted exclusion 80.52%. The paired gap is 15.82 percentage points. Dilation uses the reported mask alone. Union and intersection also use the true mask and only serve as controls.

A stratified pilot pool of 355 images is excluded from all main splits. Seeds 0–4 reuse the remaining 1,442 images. Seed 0 is primary. The other splits measure sensitivity, not independent replication across writers.
