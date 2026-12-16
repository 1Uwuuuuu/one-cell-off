# One Cell Off

Exhaustive single-label sensitivity study for nearest-neighbor handwritten digit recognition. The [ARIS research pipeline](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/676f77f0b4bb0d6e76a9188517f550d60fe4b1e6/skills/skills-codex/research-pipeline) produced the study and supplied independent Codex review stages.

Run from the repository root with Python 3.11.

    python -m pip install -r requirements.txt
    python run.py --out results

The default run evaluates three stratified splits and k = 1, 3, 5 and 9. Each split has 1,252 training rows, 545 test rows and 11,268 single-label replacements. Read results/summary.csv for the 12 reported cells. The run also saves per-intervention values, clean predictions, neighborhood data, paired differences and verification checks.

Data source is E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits* (1998), [UCI](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled gzip contains the 1,797-row subset formatted and distributed by scikit-learn 1.6.1 (64 integer columns plus a label). This study reapportions those rows rather than recreating the original UCI split.
