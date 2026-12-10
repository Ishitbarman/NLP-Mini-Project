# 💬 NLP Mini Project — Emotion Detection from Text

Classifying short sentences into **six emotions — joy, sadness, anger, fear, love and surprise** — using classic NLP preprocessing and machine-learning models.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishitbarman/NLP-Mini-Project/blob/main/NLP.ipynb)

## Dataset

`train.txt` contains **16,000 labelled sentences** in the format `text;emotion`, e.g.

```
i didnt feel humiliated;sadness
```

| Emotion | Samples |
|---|---|
| joy | 5,362 |
| sadness | 4,666 |
| anger | 2,159 |
| fear | 1,937 |
| love | 1,304 |
| surprise | 572 |

## Text Preprocessing

1. Lowercasing
2. Removing punctuation, digits and non-ASCII characters (emojis)
3. Tokenising with NLTK and removing English stopwords
4. Encoding the emotion labels as integers

## Models & Results (80/20 split)

| Features | Model | Accuracy |
|---|---|---|
| Bag of Words (`CountVectorizer`) | Multinomial Naive Bayes | 76.8% |
| TF-IDF | Multinomial Naive Bayes | 66.1% |
| TF-IDF | Logistic Regression | **86.2%** |

Logistic Regression on TF-IDF features performs best. Naive Bayes on TF-IDF suffers from the class imbalance (rare classes such as *surprise* get drowned out).

## Tech Stack

Python · scikit-learn · NLTK · pandas · NumPy · Matplotlib · Seaborn

## Project Structure

```
├── NLP.ipynb   # Preprocessing, vectorisation, models
└── train.txt   # 16,000 labelled sentences
```

## Run It

**Easiest:** click the *Open in Colab* badge above.

**Locally:**
```bash
pip install scikit-learn nltk pandas numpy matplotlib seaborn jupyter
jupyter notebook NLP.ipynb
```
The notebook downloads the required NLTK data (`punkt`, `punkt_tab`, `stopwords`) on first run.
