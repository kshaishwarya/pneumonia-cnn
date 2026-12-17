# Pneumonia Detection from Chest X-rays (PyTorch)

A convolutional neural network that classifies chest X-rays as normal or pneumonia. A personal project to practise transfer learning, handling class imbalance and evaluating a model with metrics that suit a screening task.

> Learning project only. Not a diagnostic tool.

## Data
- Source: Kaggle Chest X-Ray Images (Pneumonia), see `data/README.md`
- Split: the original `val` folder has only 16 images, so 20% of `train` is held out for validation. `test` is untouched until final evaluation.
- Class balance: the training split has 1,072 normal and 3,101 pneumonia images (about 1 to 2.9). The test set has 234 normal and 390 pneumonia images. This is handled with an inverse-frequency weighted loss.

![Class balance](results/class_balance.png)

## Approach
- Two models compared: a small CNN trained from scratch (`simple_cnn`) and an ImageNet-pretrained ResNet18 fine-tuned end to end (`resnet18`)
- Preprocessing: greyscale converted to 3 channels, resized to 224x224, ImageNet normalisation
- Augmentation: horizontal flip, small rotation, brightness/contrast jitter
- Training: Adam, batch size 32, learning rate 1e-3 for `simple_cnn` and 1e-4 for `resnet18`, up to 10 epochs with early stopping on validation AUC (patience 4)
- Checkpoint chosen by validation AUC, so the test set is never used for selection

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| simple_cnn | 0.829 | 0.925 | 0.790 | 0.852 | 0.916 |
| resnet18 | 0.864 | 0.824 | 0.995 | 0.901 | 0.967 |

Recall on the pneumonia class is the headline metric: for screening, missing a case is worse than a false alarm.

ResNet18 (pretrained) outperformed the baseline CNN trained from scratch on test AUC (0.967 vs 0.916) and F1 (0.901 vs 0.852). The two models fail differently at the default 0.5 threshold: the baseline misses about a fifth of pneumonia cases (82 of 390, recall 0.790), while ResNet18 catches almost all of them (recall 0.995) but at lower precision (0.824), meaning a noticeable share of its pneumonia predictions are false alarms. For a screening setting I would prioritise recall, so ResNet18 is the preferred model, with the false-alarm rate as its main weakness.

![ResNet18 confusion matrix](results/resnet18/confusion_matrix.png)
![ResNet18 training curves](results/resnet18/training_curves.png)

Further plots (ROC curves, confusion matrices and training curves for both models) are in `results/<model>/`.

## Limitations
- Single dataset, no external validation.
- The Kaggle data contains several images per patient and no patient IDs, so the train/validation split may leak patients and inflate validation scores. Validation AUC for ResNet18 was about 0.99 against 0.967 on the test set, a small drop that is consistent with this, though I did not investigate it.
- The decision threshold is fixed at 0.5. Validation recall swung between roughly 0.74 and 0.97 from epoch to epoch while AUC stayed stable, which suggests the threshold is a poor fit. Tuning it on the validation set (not the test set) is a next step.
- Results come from a single run with one random seed and no confidence intervals, so small differences between models should not be over-read.
- Models trained on this dataset can pick up non-clinical cues such as differences in how images were acquired. I have not checked this, for example with Grad-CAM.

## Run it
```bash
pip install -r requirements.txt
# download data into data/chest_xray (see data/README.md)
# run everything from the repo root
python src/train.py --model simple_cnn --lr 1e-3
python src/train.py --model resnet18 --lr 1e-4
python src/evaluate.py --checkpoint results/simple_cnn/best.pt
python src/evaluate.py --checkpoint results/resnet18/best.pt
```
Training is slow on CPU. Google Colab with a free GPU works well.

## Structure
- `src/` data loading, models, training, evaluation
- `results/` metrics and plots per model
- `notebooks/` data exploration
