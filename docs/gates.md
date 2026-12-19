# Pre-registered gates: exact record

75 gates recorded: 56 passed, 19 failed. Kind: confirmatory = single-use or fresh data; development = data used repeatedly; exploratory = a second use of spent data; integrity = a check of the code.

| Pilot | Gate | What it tests | Prior pass probability | Result | Kind | Note |
|---|---|---|---|---|---|---|
| F (single-site multi-task) | V | local baselines learn well enough (kappa, AUPR) |  | PASS | development |  |
| F (single-site multi-task) | H | plain multi-task gives +0.02 kappa on DDR test, CI > 0 |  | PASS | development |  |
| F (single-site multi-task) | U | no harm at the unseen camera (DeepDRiD) |  | PASS | development |  |
| F (single-site multi-task) | N | lesion maps not worse |  | PASS | development |  |
| F2 (first federation) | V | local baselines learn well enough |  | FAIL | development | verdict INVALID: gate V failed |
| F2 (first federation) | G1 | non-inferiority on grade and lesions |  | FAIL | development | verdict INVALID: gate V failed |
| F2 (first federation) | G2 | outputs at a hospital without those labels |  | PASS | development | verdict INVALID: gate V failed |
| F2 (first federation) | G3 | grade gain over per-kind federation |  | PASS | development | verdict INVALID: gate V failed |
| F2 (first federation) | U | unseen camera |  | PASS | development | verdict INVALID: gate V failed |
| F3 (five hospitals) | V | local baselines learn well enough |  | PASS | development |  |
| F3 (five hospitals) | G1 grade | non-inferiority, margin -0.02 (grade kappa) |  | PASS | development |  |
| F3 (five hospitals) | G1 lesion | non-inferiority, margin -0.02 (lesion AP) |  | PASS | development |  |
| F3 (five hospitals) | G1 disc_cup | non-inferiority, margin -0.02 (disc/cup Dice) |  | PASS | development |  |
| F3 (five hospitals) | G1 vessel | non-inferiority, margin -0.02 (vessel Dice) |  | PASS | development |  |
| F3 (five hospitals) | G2 | capability at a hospital without those labels (shared average BatchNorm) |  | FAIL | development | failed because of the deployment rule, repaired by R4 |
| F3 (five hospitals) | G3 | grade gain over the grade federation |  | PASS | development |  |
| F3 (five hospitals) | U | unseen hospitals (DeepDRiD, PAPILA) |  | FAIL | development | failed because of the deployment rule, repaired by R4 |
| F3b (repaired rules R1/R2) | Ub deepdrid R1 | unseen hospital no-harm |  | FAIL | development |  |
| F3b (repaired rules R1/R2) | Ub papila R1 | unseen hospital no-harm |  | FAIL | development |  |
| F3b (repaired rules R1/R2) | Ub deepdrid R2 | unseen hospital no-harm |  | FAIL | development |  |
| F3b (repaired rules R1/R2) | Ub papila R2 | unseen hospital no-harm |  | FAIL | development |  |
| F4a (label-free BN selection) | R3a D1 | DeepDRiD no-harm | 30% | FAIL | development |  |
| F4a (label-free BN selection) | R3a D2 | PAPILA disc/cup no-harm | 30% | FAIL | development |  |
| F4a (label-free BN selection) | R3a D3 | lesions at the grade-only hospital |  | PASS | development |  |
| F4a (label-free BN selection) | R3b D1 | DeepDRiD no-harm | 30% | PASS | development |  |
| F4a (label-free BN selection) | R3b D2 | PAPILA disc/cup no-harm | 30% | FAIL | development |  |
| F4a (label-free BN selection) | R3b D3 | lesions at the grade-only hospital |  | PASS | development |  |
| F4b (analytics) | G_E1 | deleting predicted lesions lowers the grade more than random regions | 85% | PASS | confirmatory-development |  |
| F4b (analytics) | G_E2 | consistency flag selects wrong grades (DDR test) | 55% | PASS | confirmatory-development | does not transfer to DeepDRiD (ratio 0.91) |
| F4c (5 seeds) | G1 x4 | non-inferiority on all four tasks with five seeds | 70% | PASS | confirmatory-development |  |
| F4d (head-owner BatchNorm) | M0a | R4 beats R1 at PAPILA disc/cup | 85% | PASS | development |  |
| F4d (head-owner BatchNorm) | M0b | R4 no-harm for the DeepDRiD grade | 55% | PASS | development |  |
| F4d (head-owner BatchNorm) | M0c | R4 keeps lesions at the grade-only hospital | 85% | PASS | development |  |
| F5 (single-use fresh test) | M1 | R4 beats R1 at disc/cup on the fresh set | 65% | PASS | confirmatory |  |
| F5 (single-use fresh test) | M2 vessel | vessel no-harm / gain | 75% | PASS | confirmatory |  |
| F5 (single-use fresh test) | M2 lesion | lesion Dice no-harm | 75% | PASS | confirmatory |  |
| F5 (single-use fresh test) | M2 grade | grade no-harm (secondary) | 60% | FAIL | confirmatory | grading-rule difference at MAPLES-DR |
| F6 (few-label study) | L1 | few labels improve the grade (DeepDRiD) | 10% | FAIL | development |  |
| F6 (few-label study) | L1 | few labels improve the grade (MAPLES-DR) | 70% | PASS | exploratory |  |
| F6 (few-label study) | L2 | no harm at an aligned hospital | 80% | PASS | development |  |
| F6 (few-label study) | L3 | flag can be re-set with 50 labels (DeepDRiD) | 40% | FAIL | development |  |
| F6 (few-label study) | L3 | flag can be re-set with 50 labels (MAPLES-DR) | 25% | PASS | exploratory |  |
| F7 (two fresh sets) | G1 sustech | zero-shot transfer | 65% | PASS | confirmatory |  |
| F7 (two fresh sets) | G4 sustech | few labels are safe at a matching rule | 75% | PASS | confirmatory |  |
| F7 (two fresh sets) | G5 sustech | label-free calibration reduces ECE | 40% | FAIL | confirmatory |  |
| F7 (two fresh sets) | G6 sustech | per-site uncertainty flag |  | PASS | confirmatory |  |
| F7 (two fresh sets) | G2 sustech | grading-rule direction (under-grading vs Scottish labels) | 70% | PASS | confirmatory |  |
| F7 (two fresh sets) | G3 sustech | 40 labels repair a moved cut-point | 45% | PASS | confirmatory |  |
| F7 (two fresh sets) | G1 msfresh | zero-shot transfer | 55% | PASS | confirmatory |  |
| F7 (two fresh sets) | G4 msfresh | few labels are safe at a matching rule | 75% | PASS | confirmatory |  |
| F7 (two fresh sets) | G5 msfresh | label-free calibration reduces ECE | 40% | FAIL | confirmatory |  |
| F7 (two fresh sets) | G6 msfresh | per-site uncertainty flag |  | PASS | confirmatory |  |
| F7 (two fresh sets) | G6 both | per-site uncertainty flag | 35% | PASS | confirmatory |  |
| F8 (aggregation ablation) | head-wise vs average-all | head-wise averaging helps | 70% | PASS | development |  |
| F8 (aggregation ablation) | head-wise vs encoder-only | head-wise averaging helps | 20% | FAIL | development | verdict H-worse by the rule; all differences < 0.015 |
| F8 (aggregation ablation) | G0 | retrained copy reproduces the saved model |  | FAIL | integrity | lesion Dice 0.0146 vs limit 0.01; GPU non-determinism likely |
| F9 (deletion test under R4) | G9a | deleting predicted lesions lowers the grade more than random regions, under the deployed rule R4 | 92% | PASS | confirmatory-development |  |
| F9 (deletion test under R4) | G9b | the R4 lesion drop is at least half of the R1 drop (>= 0.79) | 75% | PASS | confirmatory-development |  |
| F9 (deletion test under R4) | G9c | the same test on the MAPLES-DR photos with grade >= 2 | 85% | PASS | exploratory |  |
| Final system v2 | integrity | v2 reproduces verified grade probabilities |  | PASS | integrity |  |
| Final system v2 | flag | per-site flag reproduces the F7 ratios |  | PASS | integrity |  |
| F10 (standard baselines and controls) | G10a | FedProx: LSF-Net is non-inferior on all four tasks (difference at least -0.02, lower bound at least -0.04) | 85% | PASS | confirmatory-development |  |
| F10 (standard baselines and controls) | G10b | FedProx: LSF-Net is above it, with a lower bound above 0, on at least two tasks | 55% | PASS | confirmatory-development |  |
| F10 (standard baselines and controls) | G10c | FedPer: LSF-Net is non-inferior on all four tasks (same rule as G10a) | 70% | PASS | confirmatory-development |  |
| F10 (standard baselines and controls) | G10d | single-site network at hospital A: LSF-Net is above it in grade kappa and lesion Dice (lower bound above 0) | 95% | PASS | confirmatory-development |  |
| F10 (standard baselines and controls) | G10e | label kinds: the lesion labels add at least +0.02 to the grade kappa (lower bound above 0) | 40% | PASS | confirmatory-development | descriptive rule that decides one sentence |
| F10 (standard baselines and controls) | G10f | LSF-Net reaches 0.95 of the pooled network of the same step budget on each of the four tasks | 60% | FAIL | confirmatory-development | ratios 0.968, 0.937, 1.003 and 1.002; two descriptive analyses (new hospitals, label amount) have no gate |
| F11 (extras before submission) | E0 | every saved model state used loads and reproduces its stored grade probabilities (seed 42, 64 photographs) |  | PASS | integrity |  |
| F11 (extras before submission) | E1 integrity | the erasure test reproduces the Pilot F9 drops of LSF-Net and of the grade-only federation |  | PASS | integrity |  |
| F11 (extras before submission) | G11a | clean lesion-to-grade test: erasing the predicted lesions lowers the grade of the grade and lesion federation more than that of the grade and anatomy federation (lower bound above 0) | 80% | PASS | confirmatory-development |  |
| F11 (extras before submission) | G11b | LSF-Net is non-inferior to hospital B trained alone in lesion Dice at B (difference at least -0.02, lower bound at least -0.04) | 70% | PASS | confirmatory-development |  |
| F11 (extras before submission) | G11c | LSF-Net is above hospital C trained alone in grade kappa at C by at least +0.02 (lower bound above 0) | 75% | PASS | confirmatory-development |  |
| F11 (extras before submission) | G11d | after local fine-tuning, LSF-Net is non-inferior to the fine-tuned shared-encoder federation on all four tasks | 65% | PASS | confirmatory-development |  |
| F11 (extras before submission) | G11f | a small hospital C with 5% or 10% of its grades gains at least +0.02 kappa by joining (lower bound above 0) | 80% | PASS | confirmatory-development |  |
| F11 (extras before submission) | G11g | with 4 of the 5 hospitals in each round, LSF-Net is non-inferior to full participation on all four tasks | 80% | PASS | confirmatory-development | G11e (LSF-Net against RETFound) was not run: the gated weights were not installed |