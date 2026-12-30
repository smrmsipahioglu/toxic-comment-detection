# Toxic Comment Detection with LSTM

Classifies English online comments as toxic or non-toxic with an LSTM network, and explores their sentiment with VADER.

MSc course project, Computer Engineering, Istanbul Medipol University.

> The notebook output contains offensive words taken from the dataset.

## Data

A small subset (1,465 comments: 753 toxic, 712 non-toxic) of the public Jigsaw Toxic Comment Classification dataset, made of Wikipedia talk-page comments. The files are not included; see [`data/README.md`](data/README.md).

## Method

1. **Cleaning:** lowercase, remove punctuation and digits
2. **Class weighting:** toxic rows are repeated three times
3. **Tokenizing:** Keras `Tokenizer`, sequences of 50 words
4. **Model:** embedding (32) → LSTM (32) → dense (512) → sigmoid, with dropout and L2
5. **Training:** 15 epochs, batch size 32, Adam
6. **Prediction:** a comment is labelled toxic at a score of 0.9 or higher
7. **Sentiment:** VADER labels each comment positive, negative or neutral, separately from the classifier

## Results

Saved notebook run, on a sample of 297 rows:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Non-toxic | 0.78 | 0.69 | 0.73 |
| Toxic | 0.93 | 0.95 | 0.94 |

Accuracy 0.90. No random seed is fixed for training, so results change between runs; accuracy ranged from 0.68 to 0.96 across four runs.

**These scores do not measure performance on unseen comments.** The evaluation sample is drawn from the full dataset after toxic rows are repeated, so most of it was also used for training. Accuracy on new comments is expected to be clearly lower.

## How to run

Tested with Python 3.13, TensorFlow 2.22 and pandas 3.0.

```bash
pip install -r requirements.txt jupyter
jupyter notebook toxic_comment_detection.ipynb
```

`toxic_comment_detection.py` contains the same code as a plain script.

## Next steps

- Remove duplicates and split the data before repeating toxic rows
- Evaluate only on a held-out test set
- Compare with a TF-IDF + logistic regression baseline and a BERT model
- Train on the full Jigsaw dataset
