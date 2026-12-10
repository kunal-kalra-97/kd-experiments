# Research log

## Alternate Research Direction Considerations
### Diminishing advantage of KD over SFT as training data increases. Motivated by Busbridge et al. (2025), *Distillation Scaling Laws*, and Liu et al. (2026), *Understanding Knowledge Distillation in Post-Training: When It Helps and When It Fails*.

Considered comparing SFT, oracle-based KD and KD with controlled teacher bias to distinguish between the effects of soft-label supervision independently of imperfections in the teacher's distribution. 

Since the true conditional distribution is unknown for real-world language modelling tasks, a synthetic, four feature dataset with a pre-defined mathematical distribution was considered. However, this direction was not pursued due to concerns about generalisability. The experiments would not be the best proxy for real world language modelling tasks. 

## Research problem

Does a higher-performing teacher necessarily produce a better student in logit-based knowledge distillation, and if not, why?
 
**Hypotheses.** For each target token, forward KL splits exactly into two parts:
 
KL(p_T ‖ p_S) = L_T + (1 − p_T(y)) · L_NT
 
L_T matches the teacher's probability of the correct token, and L_NT matches the teacher's distribution over the wrong tokens (its "non-target information"). Two explanations were proposed for why a stronger teacher could give a worse student:
 
- **H1 (information):** the stronger teacher's non-target information is less useful to a small student.
- **H2 (suppression):** the information is useful, but forward KL weights it by 1 − p_T(y). A more confident teacher therefore has its non-target information down-weighted.

Zhong et al. (ACL 2024) motivated the separation of target and non-target knowledge. Li et al. (COLING 2025) motivated examining whether long-tail probabilities contain useful information or noise. Zhang et al. (ACL 2025) motivated the broader capacity-gap question.
 
**Fixed setup.**
- **Models:** Pythia models, which share one tokenizer and were trained on the same data in the same order.
- **Task:** LAMBADA in its original format (`cimec/lambada`, revision `5953bd97`), predicting the last word of a passage.
- **Accuracy:** a passage counts as correct only if every token of the last word is the model's top prediction
- **Hardware:** Kaggle, with 2× T4 GPUs.

## Compute constraints

 Kaggle was chosen because it offers two NVIDIA T4 GPUs with 16 GB each. Kaggle's limits are 30 GPU-hours per week, 12-hour sessions and 20 GB of output storage. Following decisions were influenced by these constraints:
 
- **Offline teacher outputs.** Teacher distributions were computed once and stored, so students could be trained without running a teacher alongside them. 
- **LoRA for teachers.** Full fine-tuning of the 1.4B and 2.8B teachers does not fit on a 16 GB GPU, so all teachers were adapted the same way with LoRA (see 05 and 06).
- **Teacher sizes.** The 6.9B model needed both GPUs, ran out of memory in one benchmark (02) and was dropped once teachers had to be fine-tuned (06). The 12B model was ruled out on cost from the start.
- **Run length.** Runs were kept short enough to fit in single sessions, the final test run used only two teachers (07), and the number of seeds started at three and was raised only where the results required it (09, 10).
 
## Choice of models
  
- **Student.** Pythia-70M was considered first because it is the cheapest. Both 70M and 160M were piloted (03), and 160M was used from 04 onwards. 
- **Teachers.** 410M, 1.4B, 2.8B and 6.9B were used untrained (02–04). After teachers were fine-tuned, 410M, 1.4B and 2.8B remained (06), and the final runs used 410M and 2.8B (08).


| Model family | Sizes available | Why it was considered | Why it was not selected |
|---|---|---|---|
| **Pythia** (selected) | 70M–12B, plus intermediate checkpoints | One tokenizer, the same data in the same order, and about 300B training tokens for every size. Published LAMBADA results allow the evaluation to be validated. | Selected. |
| Qwen2.5 | 0.5B–72B, base and instruct | Shared tokenizer, a wide size range, and instruction-tuned versions that answer questions without fine-tuning. | Vocabulary size (151,936 output tokens) is three times Pythia's; stored teacher distribution would be 4.7 GB teacher instead of 1.54 GB. The smallest model (0.5B) would make every student run about three times as costly as Pythia-160M.
| OPT | 125M–175B | Zhong et al. (ACL 2024), the study H2 builds on, used OPT-125M as the student with larger OPT teachers. | No intermediate checkpoints were released. Pythia offers the same kind of controlled size sweep, with checkpoints and a peer-reviewed paper. |
| MobileLLM | 125M–1.5B, each trained on 1T tokens | Peer-reviewed (ICML 2024), with equal training tokens across sizes. | The largest model is 1.5B, which limits the range of teacher sizes.

 
## Choice of task
 
The task needed five properties. 
- Next token generation, so the teacher's full-vocabulary distribution at that position is meaningful. 
- Pythia models had to be able to do it. 
- Teacher confidence had to rise with size at the answer token(generally true)
- Labelled data for training, validation and test.
 
LAMBADA (Paperno et al., ACL 2016) meets all four. The model predicts the last word of a passage, so the non-target information covers the whole 50,277-token vocabulary. Of the tasks in the Pythia paper's evaluation, it is the only next-word task; the others are multiple choice. The original format (`cimec/lambada`) was used for training, validation and test

**Why classification and multiple-choice tasks were avoided.** In these tasks the teacher's distribution is confined to a small set of possible answers. There is little non-target information to study. With k options, the non-target distribution has k − 1 entries. H1 and H2 both study this distribution.

 
| Alternatives explored | Why it was not used |
|---|---|
| CommonsenseQA (Talmor et al., NAACL 2019) | It has five options, so the non-target information shrinks to four wrong answers. |
| A news classification task | It has a few fixed classes, so the non-target information is becomes less useful to study. |
| SciQ | With the supporting passage it is nearly solved (Pythia-160M scores 0.741 zero-shot), so fine-tuned teachers would saturate |
| ARC-Easy | When trained on answer tokens, the teachers' first-token weight on non-target information was about 0.98 for 160M, 410M and 1.4B alike, so H2 could not be tested. |
| TriviaQA, Natural Questions | Untrained small Pythia models answer almost none of them correctly. |
 
## Notebook format
 
| # | Notebook | Purpose |
|---|---|---|
| 01 | `01_zero_shot_eval` | Validate the evaluation against published numbers |
| 02 | `02_teacher_logits_untrained` | Fix the data split and cache untrained teachers' outputs |
| 03 | `03_student_pilot` | First SFT and KD runs |
| 04 | `04_e1_untrained_teachers_lr_search` | Learning-rate search and seeds with untrained teachers |
| 05 | `05_gate_lora_teacher_vs_sft_student` | Check that a fine-tuned teacher beats an SFT student |
| 06 | `06_teacher_finetune_and_cache` | Fine-tune teachers with LoRA and cache their outputs |
| 07 | `07_e1e2e3_validation` | First test of H1 and H2 on validation |
| 08 | `08_final_test_run` | Main experiment on the test set, with the shuffled control |
| 09 | `09_extra_seeds_sft_kd` | Seeds 4–8 for SFT and KD |
| 10 | `10_extra_seeds_e2` | Seeds 4–8 for E2 (the H2 tests) |
| 11 | `11_student_selection_exploratory` | Student capacity experiment (stopped) |

## 01. Validating the evaluation
 
**Goal** Make sure the scoring code reproduces known results before relying on it.
 
**Task** Five Pythia models (70M to 2.8B) were evaluated zero-shot on the OpenAI version of the LAMBADA test set, which is the version the Pythia paper reports. Inference latency, output throughput and peak memory were measured in float16 at batch sizes 1 and 16.
 
**Result** The accuracies match the published values (Biderman et al., ICML 2023) to within 0.001. 0.185, 0.329, 0.515, 0.616 and 0.647 for the 70M, 160M, 410M, 1.4B, 2.8B parameters respectively. The models' average probability on the correct token rises with size, from 0.30 (70M) to 0.54 (2.8B).

## 02. Data split and untrained teacher caches
 
**Goal** Fix the data splits, and store the teachers' output logits so that students can be trained without running the teachers again.
 
**Task**
- The original-format LAMBADA development set(consisting of 4,858 passages) split into 3,858 training and 1,000 validation passages, recorded with a hash of every passage in `splits.json`. The 5,153-passage test set was kept separate.
- For each potential teacher (160M, 410M, 1.4B, 2.8B, 6.9B), the full output distribution over the 50,277-token vocabulary was saved
 
**Problems**
- **6.9B out of memory.** The 6.9B model ran out of memory in the generation benchmark. The benchmark was skipped for models split across both GPUs, and each teacher's results were saved separately.

## 03. Pilot with untrained teachers
 
**Goal** Obtain full SFT and KD results and and timings for students.
 
**Task** 70M and 160M students were trained once each (one seed, lr 3e-5, 3 epochs) with full SFT and with KD from each untrained teacher.
 
**Result** SFT reached 41.1% (70M) and 51.4% (160M) validation accuracy. Every KD student was far below SFT, by 10 to 25 points. One run hinted that the 6.9B teacher was worse than the 2.8B teacher, but a single seed cannot separate an effect from noise.


| Condition | Teacher acc. | 70M student | 160M student |
|---|---|---|---|
| SFT | — | **41.1%** | **51.4%** |
| KD, 160M teacher | 24.9% | 16.2% | — |
| KD, 410M teacher | 39.5% | 25.3% | 28.0% |
| KD, 1.4B teacher | 51.3% | 29.1% | 36.5% |
| KD, 2.8B teacher | 54.4% | 29.2% | 39.1% |
| KD, 6.9B teacher | 55.7% | 31.2% | 37.0% |

Every KD student was well below full SFT. A hint of the effect was observed, with the 160M student, the 6.9B teacher's student (37.0%) was 2.1 points below the 2.8B teacher's (39.1%). However, this came from a single seed, and the 70M student showed the opposite where the 6.9B teacher gave its best student.


**Decision.** Only the 160M student was kept from 04 onwards. Every condition and seed has to be run once per student, so one student halves the number of runs. The 160M student is also the stronger baseline (SFT 51.4% against 41.1%).

## 04. Learning-rate search and seeds with untrained teachers
 
**Goal** Choose the learning rate, and test the pilot's hint with multiple seeds.
 
**Task** For the 160M student, each condition was trained at lr 3e-5 and 1e-4 (one seed), then with five seeds at the chosen better rate, for 5 epochs.
 
**Result**
- **Learning rate.** 3e-5 won for every condition by a wide margin (SFT: 52.5% against 30.8%). It was used in all later runs.
- **KD with untrained teachers was far worse than SFT** (50.2%). With five seeds, the KD students reached 28.9%, 35.5%, 37.4% and 36.6% for the 410M, 1.4B, 2.8B and 6.9B teachers respectively.
- **Teacher size.** Larger teachers helped up to 2.8B. The step from 2.8B to 6.9B was −0.8 points [−2.0, +0.5], so the pilot's hint was not established.
- The validation accuracy was still rising at epoch 5.
 

 | Untrained teacher | Teacher accuracy | KD student accuracy | KD minus SFT (points) |
|---|---|---|---|
| 410M | 39.5% | 28.9% | −21.3 |
| 1.4B | 51.3% | 35.5% | −14.7 |
| 2.8B | 54.4% | 37.4% | −12.9 |
| 6.9B | 55.7% | 36.6% | −13.7 |

Teacher accuracy is shown as a reference (validation, 160M student, lr 3e-5, 5 seeds; SFT student 50.2%)
 
 
**Decision**

**Why the teachers were fine-tuned.**
- **Teacher accuracy was too close to SFT.** The SFT student reached 50.2%. The best untrained teacher (6.9B) reached only 55.7%, and the 410M teacher (39.5%) was below the student. Untrained teachers are less accurate on this task than a fine-tuned student, so they cannot show whether a better teacher helps.
- **Confident teachers.** The untrained 1.4B teacher gave the correct token an average probability of 0.53 on the student's training passages, so forward KL suppressed little of its non-target information.

The teachers would be fine-tuned first. Later runs used 8 epochs, because the validation accuracy had not stablized at 5.

## 05. Gate test: is a fine-tuned teacher worth distilling from?
 
**Goal** Before building the full pipeline, check that a LoRA-fine-tuned teacher is clearly more accurate than an SFT-trained student.
 
**Task**
- The 3,858 training passages were split into a **teacher half** and a **student half** of 1,929 passages each (`splits_v2.json`, seed 2024). A teacher must not be trained on the passages its student learns from, otherwise its outputs on those passages could be memorised.
- A 1.4B teacher was fine-tuned with LoRA on the teacher half (full fine-tuning does not fit on a 16 GB T4), at learning rates 1e-4 and 3e-4 for 3 epochs each. It was compared with an SFT 160M student trained on the student half (lr 3e-5, 5 epochs, one seed).
 
**Result**
- **Accuracy.** The fine-tuned teacher reached 76.8% validation accuracy (lr 1e-4, epoch 2), against 51.3% for the untrained 1.4B teacher. The SFT student reached 49.7%, gap of **27.1 points**.
- **Confidence.** Fine-tuning made the teacher much more confident on the student-half passages. Its average probability on the correct token rose from 0.532 to 0.834, so its average non-target weight under forward KL fell from 0.468 to 0.166.
 
 
**Decision.** 
The gate passed, and fine-tuned teachers were adopted.

**Why LoRA rather than full fine-tuning.**
- **Memory.** Full fine-tuning with Adam needs at least 16 bytes per parameter in float32 (weights, gradients and two optimizer states). That is about 23 GB for the 1.4B teacher and 45 GB for the 2.8B teacher, more than a 16 GB T4 holds. With LoRA (rank 16), the 2.8B teacher peaked at 12.3 GB.
- **Smaller overhead.** LoRA trains only a small set of adapter weights, which keeps teacher fine-tuning short and its outputs small to store.

**Overhead Weighing.** The original design used untrained teachers precisely to avoid fine-tuning them. Fine-tuning adds a fixed cost to every KD condition that SFT does not have, so it was adopted only after this gate test showed that it produced a clearly stronger teacher. The cost was recorded for every teacher (06) and is included in every KD cost reported in 08–10. It turned out small: fine-tuning took 0.034 to 0.252 GPU-hours per teacher.

## 06. Fine-tuned teachers and their caches
 
**Task**
- **Teachers:** 410M, 1.4B and 2.8B, each fine-tuned on the teacher half with LoRA (rank 16, alpha 32, dropout 0.05, lr 1e-4).
- **Epoch selection:** each teacher's epoch was the one with the lowest validation cross-entropy
- **Caches:** outputs for the student half and the validation passages
 
**Why validation cross-entropy chooses the epoch.**
- **Measure of distillation.** The student learns from the teacher's distribution. Cross-entropy scores the probability the teacher gives the correct word on held-out passages, while accuracy only checks whether that word ranks first.
- It separates close epochs. 
- **Avoiding overconfident teacher.** Training past the best epoch can keep accuracy steady while the model grows overconfident, which raises cross-entropy. An overconfident teacher could artifically shift p_T(y), the quantity H2 is about.
 
**Result**
- **Accuracy.** On test, the 410M teacher reaches 69.2% and the 2.8B teacher 81.1%.
- **Confidence.** The average probability the teacher gives the correct token on the student half is 0.750 (410M), 0.825 (1.4B) and 0.848 (2.8B). So under forward KL, the average weight on non-target information is 0.250, 0.175 and 0.152.
- **Cost.** The fixed teacher cost (fine-tuning plus caching) is 0.046 GPU-hours for 410M, 0.146 for 1.4B and 0.346 for 2.8B.
 
**Decision.** The 6.9B teacher was dropped to keep runs short and avoid the memory limits.
 
## 07. First test of H1 and H2 (validation, 3 seeds)
 
**Goal.** Test whether the stronger teacher's student is worse, and which hypothesis explains it.
 
**Conditions.** A 160M student, trained on the student half with lr 3e-5, 8 epochs and batch 16, under five losses:
- **SFT:** cross-entropy only.
- **KD:** forward KL.
- **E2:** L_T + β·L_NT. Every token and both teachers get the same weight β. β = 0.25 is the 410M teacher's own average weight.
- **E3:** cross-entropy + β·L_NT. The teacher's confidence plays no role.
- **Target-only:** L_T alone.
 
An earlier proposed experiment (0.5·CE + 0.5·KL) was dropped as uninformative for H1 versus H2.
 
**How β was chosen.** β value was not fine-tuned tuned. β = 0.25 and 0.152 are the 410M and 2.8B teachers' own average non-target weights, 1 − p_T(y), on the student half. E2 at a teacher's own β keeps KD's average weight but makes it the same for every token. β = 1 in E3 gives the non-target term full weight, as if the teacher's confidence played no role.
 
**Result (validation set).**
 
| Condition | 410M | 1.4B | 2.8B |
|---|---|---|---|
| KD | 52.4% | 51.8% | 50.5% |
| E2, β = 0.25 | 53.8% | 52.7% | 52.5% |
| E3, β = 0.25 | 54.6% | 53.9% | 52.8% |
 
SFT reached 47.9%. The E3 gap between the 410M and 2.8B teachers was 1.8 points, positive in all three seeds. That looked like support for H1, because the teacher's confidence is absent in E3.
 
**Decisions.**
- **Test set.** Run the conclusive experiment only once on the test set, with only the 410M and 2.8B teachers.
- **Shuffled control.** At every position, the teacher's wrong-token probabilities are randomly reassigned among the wrong tokens. That keeps the amount and shape of the spread but destroys which words the teacher found plausible.
- **E2 at two weights:** 0.25 and 0.152, each teacher's own average weight.
 
## 08. Main experiment on the test set (3 seeds)
 
**Task** 15 conditions × 3 seeds, evaluated once after the last epoch on validation and on the 5,153 test passages. The conditions were SFT, plus KD, E2 at β = 0.25 and 0.152, E3 at β = 0.25 and 1, and shuffled E3 at β = 0.25 and 1, each with both teachers.
 
**Result (test).** For reference, the 410M teacher reaches 69.2% and the 2.8B teacher 81.1% on test.
- **KD.** The 2.8B teacher's student was 2.0 points worse than the 410M teacher's [−2.9, +6.8], in all three seeds. With three seeds the interval included zero.
- **E3 gap.** At β = 0.25 it was 0.1 points. **The validation result from 07 did not replicate.** The test set is five times larger, so it is the more reliable result.
- **Shuffled control.** Scrambling the non-target information cost 8.8 points (410M) and 11.1 points (2.8B), and left both students below SFT. KD's benefit therefore comes from real teacher knowledge, not from smoothing. The 2.8B teacher's information was worth more, not less, which **contradicts H1**.
- **Best method.** E3 at β = 1 beat SFT by 6.3 and 5.3 points, and KD by 3.8 and 4.7 points.
 
**Decision.** The KD gap was about the same size as the variation between seeds, so more seeds were needed. The number was fixed before running.
 
## 09. Extra seeds for SFT and KD (seeds 4–8)
 
**Task** Five more seeds for SFT and both KD conditions, merged with run 08. A rerun of one stored run (KD, 410M teacher, seed 1) reproduced it exactly, so seeds from different sessions can be paired.
 
**Why only these conditions.** SFT, KD and E2 (in 10) got extra seeds because the main claims rest on them and their effects were about the size of the variation between seeds. With three seeds, the KD gap's interval was [−2.9, +6.8]. SFT is the baseline for KD against SFT and is cheap to run. The H2 tests compare two gaps, which is noisier than a single gap. The shuffled controls stayed at three seeds because their effects (8.8 and 11.1 points) are far larger than the seed variation. E3 stayed at three because its gap (0.1 points) supports no claim, and H1 is rejected through the shuffled control. Limiting the extra seeds to these conditions also kept the runs within the Kaggle quota.
 
**Result (8 seeds).**
- **KD gap.** The 410M teacher's student beats the 2.8B teacher's by **2.0 points [+0.9, +3.1], in all eight seeds**. Seeds 4–8 alone give +2.0, matching seeds 1–3.
- **KD against SFT (48.0%).** KD beats SFT clearly with the 410M teacher (+3.1 [+1.8, +4.4]) and only barely with the 2.8B teacher (+1.1 [+0.03, +2.2]).
- **Cost.** Including the teacher, KD costs 0.10 GPU-hours with the 410M teacher (1.8× SFT) and 0.40 with the 2.8B teacher (7.2× SFT).
 
**Conclusion.** A teacher that is 12 points more accurate and four times as expensive produces a worse student.
 
## 10. Extra seeds for E2: testing H2 (seeds 4–8)
 
**Task** Five more seeds for all four E2 conditions. A reproduction check matched exactly again.
 
**Result (8 seeds, test).** For reference, the 410M teacher reaches 69.2% and the 2.8B teacher 81.1% on test.
 
| Test | H2 predicts | Result |
|---|---|---|
| Gap under KD | — | +2.00 [+0.87, +3.12] |
| Gap under E2, β = 0.25 | smaller | +0.59 [−0.29, +1.46] |
| Gap under E2, β = 0.152 | smaller | +0.26 [−0.31, +0.84] |
| E2 gap minus KD gap, β = 0.25 | negative | −1.41 [−2.81, −0.01] |
| E2 gap minus KD gap, β = 0.152 | negative | −1.73 [−3.10, −0.36] |
| 410M teacher, weight lowered | negative | −1.08 [−1.91, −0.25] |
| 2.8B teacher, weight raised | positive | +0.75 [−0.01, +1.52] |
 
Equal weighting removes 70–87% of the gap, and the remainder is not distinguishable from zero. Flattening the per-token weights helps both students, the 2.8B teacher's more (+1.70 against +1.05).
 
**Conclusion.** **H2 is supported.** All four predictions point the predicted way, three clearly and one at the edge of significance. 
 
## 11. Student capacity versus prior knowledge (exploratory, stopped)
 
**Why** After H2 was supported, the  question was whether the gap depends on the student. A small student might lack the capacity to use a stronger teacher, or lack the prior knowledge. Pythia's training checkpoints allow these to be separated: Student B has Student C's size but less pretraining, and Student A's starting accuracy but more parameters.

**Result** Starting accuracy was measured zero-shot on 2,929 passages (validation plus student half). Training used seed 1, 8 epochs and the student half, the same settings as Student C's SFT run in 07.

| Student | Model | Zero-shot accuracy | Zero-shot cross-entropy | SFT at lr 1e-5 | SFT at lr 3e-5 | SFT at lr 1e-4 |
|---|---|---|---|---|---|---|
| A | 70M, final | 14.89% | 4.34 | 42.3% | 39.3% | 33.5% |
| B | 160M, step 4,000 | 14.85% | 4.01 | 53.0% | 52.4% | 45.9% |
| C | 160M, final | 22.8% | 3.19 | not tested | 48.7% | not tested |

**Why it was stopped.**
- **Equal starting accuracy did not mean equal starting knowledge.** A and B agree on 90% of passages, but mostly on the ones both get wrong. Of the passages A gets right, B gets only two thirds. B also has lower cross-entropy (4.01 against 4.34), so it is better calibrated at the same accuracy.
- **Less pretraining did not mean a weaker student.** After SFT, B (52.4%) beat the fully trained C (48.7%) under identical settings. An early checkpoint adapts more easily to new data, so a B-versus-C comparison would measure how easily a checkpoint adapts, not how much it knows.

**Decision.** The experiment was stopped and is kept as future work. A fair version would need a way to match students on equal knowledge grounds rather than accuracy.
