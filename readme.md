# Knowledge Distillation on `make_moons` Dataset

## Dataset
- Dataset: `make_moons` from `sklearn.datasets`
- Samples: 500,000
- Noise: 0.3
- Train/Test split: 85% / 15%
- Input features: 2
- Task: Binary classification

## Models

### Teacher (BigModel)
- Architecture: 4 linear layers `[20 → 10 → 4 → 1]`
- Activation: LeakyReLU
- Output: logits
- Optimizer: Adam, lr=0.03
- Loss: BCEWithLogitsLoss
- Epochs: 50

### Student (SmallModel)
- Architecture: 3 linear layers `[10 → 4 → 1]`
- Activation: LeakyReLU
- Output: logits
- Optimizer: Adam, lr=0.03
- Loss: BCEWithLogitsLoss
- Epochs: 50

## Training Results

| Model | Max Accuracy |
|-------|--------------|
| Teacher | 0.9149 |
| Student (supervised) | 0.8971 |
| Student (KD from scratch) | 0.9020 |
| Student (KD fine-tuned) | 0.9141 |

## Observations
- The teacher model achieves the highest accuracy due to its larger capacity.
- The student model trained purely on supervised labels performs reasonably well but is limited by its smaller architecture.
- Knowledge distillation (KD) helps the student model approach teacher performance.
- Fine-tuning the student with KD after supervised pretraining further improves accuracy, almost matching the teacher.

## Saved Model Files
- `big_model.pth` → Teacher weights
- `small_model.pth` → Student supervised weights
- `student_distilled.pth` → Student KD from scratch
- `student_distilled_fine_tune.pth` → Student KD after pretraining
