# Can a Stronger Teacher Produce a Worse Student?

A study of the teacher–student capacity gap in knowledge distillation (KD) for language models, using Pythia models on LAMBADA.

## Question and hypotheses

Earlier work reports that a larger teacher can produce a worse student. Forward KL splits into a target term and a non-target term, weighted by the teacher's confidence:

KL = L_T + (1 − p_T(y)) · L_NT

- **H1:** the stronger teacher's non-target information is less useful.
- **H2:** forward KL down-weights a confident teacher's non-target information through 1 − p_T(y).

## Setup

- **Task:** LAMBADA, original format (`cimec/lambada`, revision `5953bd97664b64b95754f299b2309ecfbfbe81b9`). The model predicts the last word of each passage.
- **Student:** Pythia-160M, trained for 8 epochs at lr 3e-5 with batch size 16.
- **Teachers:** Pythia-410M and Pythia-2.8B, fine-tuned with LoRA (rank 16) on a separate half of the training passages.
- **Data:** 3,858 training passages, split into a teacher half and a student half (1,929 each). There are 1,000 validation and 5,153 test passages.
- **Conditions:** SFT, KD (forward KL), E2 (L_T + β·L_NT), E3 (CE + β·L_NT) and a shuffled-E3 control.
- **Compute:** Kaggle, with 2× T4 GPUs.

## Repository

| # | Notebook | Purpose | Uses results of |
|---|---|---|---|
| 01 | `01_zero_shot_eval` | Validates the evaluation against published Pythia results | — |
| 02 | `02_teacher_logits_untrained` | Creates the data splits and caches untrained teacher outputs | — |
| 03 | `03_student_pilot` | Pilot of SFT and KD with untrained teachers | 02 |
| 04 | `04_e1_untrained_teachers_lr_search` | Learning-rate search and 5-seed runs with untrained teachers | 02 |
| 05 | `05_gate_lora_teacher_vs_sft_student` | Checks that a fine-tuned teacher clearly beats the SFT student, and creates the teacher and student halves | 02 |
| 06 | `06_teacher_finetune_and_cache` | Fine-tunes the teachers with LoRA and caches their outputs | 02, 05 |
| 07 | `07_e1e2e3_validation` | All conditions on validation | 02, 06 |
| 08 | `08_final_test_run` | Final test run, including the shuffled control | 06 |
| 09 | `09_extra_seeds_sft_kd` | Extra seeds for SFT and KD (8 in total), merged with 08 | 06, 08 |
| 10 | `10_extra_seeds_e2` | Extra seeds for E2 (8 in total), merged with 09 | 06, 09 |
| 11 | `11_student_selection_exploratory` | Student capacity experiment (stopped; exploratory) | 06 |

- `notebooks/` holds the notebooks, each with its saved outputs.
- `results/` holds each notebook's output files, in folders with the same numbers.
- `RESEARCH_LOG.md` records every decision, its reason and its result in order.

## Running the notebooks

Each notebook was run on Kaggle with 2× T4 GPUs, using Kaggle's default Python environment at the time (December 2026). No package versions were pinned. To rerun a notebook, attach the outputs of the notebooks in its "Uses results of" column as Kaggle input datasets. The notebooks find them under `/kaggle/input` automatically.

The cached teacher outputs from 02 and 06 are too large for this repository.
