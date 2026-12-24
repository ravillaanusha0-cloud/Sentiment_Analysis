# Mobile Review Sentiment Analysis

Classifies mobile phone reviews as **Negative, Neutral or Positive**, comparing machine learning, deep learning and transformer models. Solo project.

## Data

- 1,440 reviews with title, rating and body
- Labels from star ratings: 1–2 Negative, 3 Neutral, 4–5 Positive
- Class counts: 729 Positive, 512 Negative, 199 Neutral
- Stratified 70/15/15 split: 1,008 train, 216 validation, 216 test

The dataset file is not included in this repository.

## Notebooks

| Notebook | Contents |
| --- | --- |
| `Sentiment Analysis.ipynb` | Exploration, text cleaning, TF-IDF with Logistic Regression, Naive Bayes and Linear SVM, plus LSTM, BiLSTM and GRU models |
| `DistilBERT.ipynb` | Fine-tuning DistilBERT with class-weighted loss |

## Results

| Model | Validation macro F1 | Test macro F1 |
| --- | --- | --- |
| TF-IDF + tuned Linear SVM | 0.685 | 0.661 |
| Class-weighted DistilBERT | 0.677 | 0.687 |

DistilBERT reached **81.0% test accuracy**.

## What I learned

- Neutral reviews are the hardest to classify. DistilBERT's test recall for them is only 0.23.
- The tuned SVM scored slightly higher on validation, while DistilBERT scored slightly higher on test. With 216 reviews per split, these differences are too small to declare a clear winner.
- The tuned SVM was the best model in the first notebook's comparison.

## Tools

Python, pandas, NLTK, scikit-learn, TensorFlow/Keras, PyTorch, Hugging Face Transformers

## Running the notebooks

Put your review file in the same folder, named `Dataset (2).xlsx`, then run either notebook from the top.
