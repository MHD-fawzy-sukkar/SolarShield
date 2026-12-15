# SolarShield | EL Model 5
Lana Hassan · Frozen test evaluation

## Deliverables

- [Technical documentation](EL_TESTING_DOCUMENTATION.md) and [report](EL_Testing_Report.pdf). The Word copy is editable.
- [Full score summary](EL_Final/final_evaluation.json), tables, figures and the original predictions.

## Reproduce the analysis

If starting from a clean environment, use Python 3.12 and run `python -m pip install -r requirements.txt`. These pins describe the report reproduction environment. Keep the existing model environment separate. The default run regenerates derived reports, so use a working copy. A skipped gallery message is expected without raw ELPV images. The included gallery remains available.

Extract the archive into a separate folder. With the team's Python environment active, run `python el_testing_final.py`. The script reads EL_Results/test_predictions.csv and regenerates tables and charts in EL_Final. It does not load model weights by default. Accuracy and review rates use fractions between 0 and 1. Confusion matrix rows are true classes. Columns are predictions.

The example gallery is included. Regenerating it requires the original elpv-dataset folder beside the script. The standalone package does not include model weights, raw data or private runtime logs. For the optional validation check in the original workspace, place the script in the parent folder of SolarShield, EL_Prepared and elpv-dataset and use --check. This requires SolarShield, EL_Prepared and elpv-dataset in that workspace. The test has already been completed. The --infer option is for a new authorized run only and refuses to overwrite a predictions CSV.

## Report text
We evaluated the fixed Model 5 ensemble on 401 cells from seven modules held out from development. All cells received predictions. The model classified 300 correctly (74.81% accuracy). Macro-F1 was 0.6906, below the 0.75 target. F1 was 0.7873 for No Defect, 0.3784 for Suspected Defect and 0.9061 for Confirmed Defect. Of 102 suspected predictions, only 28 matched the reference label. The model classified 70 healthy cells as suspected and seven confirmed defects as healthy.

Macro-F1 was 0.6690 on 180 monocrystalline cells and 0.7099 on 221 polycrystalline cells. Module M25_mono accounted for 44 of 101 errors, including 35 healthy cells predicted as suspected. The seven modules differed substantially, so this comparison alone cannot establish an effect of crystal type.

The review rule flagged 186 cells (46.38%), including 91 of 101 errors and 95 correct predictions. Ten errors remained unflagged. Flags indicate referrals only. Human review outcomes were unavailable. Top-label ECE was 0.0516 using the team's ten-bin method on rounded probabilities. The deployed decision rule upweights the suspected class. Its decision differed from the highest-probability class on 16 cells. ECE for the actual returned decision was 0.0694.

## Slide copy
**EL testing | 401 cells from 7 unseen modules**

- Accuracy reached 74.81%. Macro-F1 reached 0.6906 against a 0.75 goal.
- Confirmed defects had the highest F1 (0.9061). Suspected defects had the lowest (0.3784).
- Review flags covered 91 of 101 errors and sent 46.38% of all cells for review.

## Image credits
The example gallery uses six grayscale ELPV images from ZAE Bayern, arranged with additional labels. Gallery licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Dataset and attribution](https://github.com/zae-bayern/elpv-dataset/tree/93e82ae507c36b3f2c8227eade8b792fcbefcca6).
