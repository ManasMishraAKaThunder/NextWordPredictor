# LSTM Next Word Prediction

An end-to-end NLP and Deep Learning project that predicts the next word in a text sequence using Long Short-Term Memory (LSTM) neural networks. The model is trained on Shakespeare's *Hamlet* dataset and deployed through an interactive Streamlit web application.

## Overview

This project demonstrates how recurrent neural networks can learn sequential patterns and contextual relationships in text to perform next-word prediction.

## Features

- Shakespeare's Hamlet dataset using NLTK Gutenberg corpus.
- Text preprocessing and tokenization.
- N-gram sequence generation.
- Sequence padding for uniform input lengths.
- Word embeddings using an Embedding layer.
- Stacked LSTM architecture for sequence learning.
- Dropout and Early Stopping to help reduce overfitting.
- Model and tokenizer serialization.
- Interactive Streamlit application for real-time predictions.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | TensorFlow, Keras |
| NLP | NLTK |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Model Architecture | LSTM, Embedding, Dense |
| Deployment | Streamlit |
| Serialization | Pickle, H5 |

## Project Structure

```text
LSTM-Next-Word-Prediction/
│
├── app.py
├── LSTM_RNN.ipynb
├── hamlet.txt
├── next_word_LSTM.h5
├── tokenizer.pickle
├── requirements.txt
└── README.md
```

## Installation

**1. Clone the repository**

```bash
git clone <YOUR_REPOSITORY_URL>
cd LSTM-Next-Word-Prediction
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

## Run the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

Enter a sequence of words in the input field and click **Predict Next Word** to generate the model's prediction.

## Model Architecture

The model uses the following architecture:

1. Embedding Layer – Converts word indices into dense vector representations.
2. LSTM Layer – Learns sequential dependencies.
3. Dropout Layer – Helps reduce overfitting.
4. LSTM Layer – Extracts additional contextual information.
5. Dense Layer – Uses Softmax activation to predict the next word across the vocabulary.

## Learning Outcomes

- Understanding LSTM-based sequence modeling.
- Implementing NLP preprocessing pipelines.
- Working with word embeddings and N-gram sequences.
- Training multi-class deep learning models.
- Deploying trained models using Streamlit.

## Future Improvements

- Experiment with GRU architectures.
- Train on larger and more diverse text datasets.
- Improve prediction quality through hyperparameter tuning.
- Implement top-k next-word predictions.

## Author

**Manas Mishra**

GitHub: [ManasMishraAKaThunder](https://github.com/ManasMishraAKaThunder)
