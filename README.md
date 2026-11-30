# Mobile Phone Review Sentiment Analysis

An NLP and Deep Learning project that analyses customer reviews of mobile phones and classifies them into Positive, Neutral and Negative sentiments.

## Project Overview

Understanding customer feedback is important for businesses. Manually analysing thousands of reviews can be time-consuming.

This project uses Natural Language Processing (NLP) and Machine Learning to automatically identify customer sentiment from mobile phone reviews.

Two approaches are explored:
- TF-IDF with traditional Machine Learning.
- Fine-tuned DistilBERT Transformer model.

## Objectives

- Analyse customer reviews and identify sentiment.
- Perform text preprocessing and feature extraction.
- Build and evaluate sentiment classification models.
- Compare traditional Machine Learning with Transformer-based NLP.
- Predict sentiment for new customer reviews.

## Dataset

- Total records: 1,440
- Input features: Review title, review body and rating.
- Target: Three sentiment categories.

### Sentiment mapping

| Rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Matplotlib and Seaborn
- Jupyter Notebook

## Project Workflow

1. Load and explore the dataset.
2. Clean and preprocess customer reviews.
3. Generate sentiment labels from ratings.
4. Perform exploratory data analysis.
5. Extract text features using TF-IDF.
6. Train traditional Machine Learning models.
7. Fine-tune a pretrained DistilBERT model.
8. Evaluate models using classification metrics.
9. Generate predictions for new reviews.

## Model Comparison

| Metric | Original TF-IDF | DistilBERT |
|---|---:|---:|
| Accuracy | 79.63% | 83.80% |
| Macro F1 | 68.54% | 76.26% |

*These are recorded experiment results. Confirm that both models were evaluated on the same held-out test records before presenting this as a direct comparison.*

## DistilBERT Configuration

- Pretrained model: distilbert-base-uncased
- Maximum sequence length: 64
- Batch size: 8
- Learning rate: 2e-5
- Epochs: 1
- Optimizer: AdamW
- Device: CPU

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- Macro F1-score
- Classification report
- Confusion matrix

## Example Predictions

| Customer Review | Predicted Sentiment |
|---|---|
| Excellent battery life and camera | Positive |
| Average phone performance | Neutral |
| Battery drains quickly | Negative |

## Key Learning Outcomes

- Text preprocessing and NLP workflows.
- Traditional Machine Learning for text classification.
- Transformer-based language models.
- Fine-tuning pretrained models.
- Model evaluation and comparison.
- Building reusable sentiment prediction functions.

## Future Improvements

- Experiment with larger and more diverse review datasets.
- Improve Neutral sentiment classification.
- Compare additional Transformer architectures.
- Build an interactive Streamlit sentiment analysis dashboard.
- Develop an API for sentiment prediction.

## Author

BSc Computer Science Graduate | AI & Data Science Enthusiast