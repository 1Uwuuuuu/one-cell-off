# One Cell Off
Reproduction code for the mask localization study. The study used ARIS skills (676f77f) in Codex, including separate same-family reviews.

Use Python 3.11 in a fresh environment. Run from this directory.

    python -m pip install -r requirements.txt
    python run.py

Data come from scikit-learn 1.6.1 (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak, https://doi.org/10.24432/C50P49). The script reads the packaged data offline.

results.csv contains all 42 conditions. avg and all are mean and all-placement accuracy in percent. gap is the exact-minus-offset penalty in points. Fold columns 0–4 correspond to F1–F5 in Appendix A. controls.csv gives the six matched and factorial comparisons in Appendix B. Each run replaces both files. Optional sanity check: python run.py --pilot.

