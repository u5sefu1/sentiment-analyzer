# Sentiment Analyzer

A text sentiment classifier built with **TF-IDF** vectorization and **Logistic Regression**. Classifies English text as `positive`, `negative`, or `neutral` with a calibrated confidence score.

## Features

- TF-IDF feature extraction (unigrams + bigrams)
- Logistic Regression with probability output
- 5-fold cross-validation during training
- Confusion matrix visualization
- CLI: `train` / `predict` / `demo`
- No GPU or internet connection required

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Train the model
python sentiment_analyzer.py train

# Predict sentiment for a text
python sentiment_analyzer.py predict "I love this product, it's amazing!"

# Run predictions on built-in demo examples
python sentiment_analyzer.py demo
```

## Example Output

```
$ python sentiment_analyzer.py predict "Absolutely terrible, waste of money."

Text      : Absolutely terrible, waste of money.
Sentiment : NEGATIVE (94.3%)
Scores    : positive=0.02, negative=0.94, neutral=0.04
```

```
$ python sentiment_analyzer.py demo

[positive] ████████████████████ 97%  — I absolutely love this! Best thing ever.
[negative] ██████████████████   91%  — This is a disaster. Do not buy.
[neutral ] ████████████         62%  — Arrived on time. Works as expected.
```

## Project Structure

```
sentiment-analyzer/
├── sentiment_analyzer.py   # Core model, training, and CLI
├── requirements.txt
├── model.pkl               # Saved model (generated after training)
└── confusion_matrix.png    # Generated after training
```

## How It Works

1. **TF-IDF Vectorizer** converts raw text into a sparse matrix of weighted term frequencies. Bigrams capture short phrases such as "not good" that unigrams miss.
2. **Logistic Regression** learns linear decision boundaries in the TF-IDF feature space and outputs calibrated class probabilities.

## License

MIT
