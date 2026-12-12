
from pathlib import Path
import pickle
import numpy as np
import streamlit as st

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_predictor_assets():
    """Load the pre-trained LSTM model and fitted tokenizer once per session."""
    loaded_model = load_model(BASE_DIR / "lstm_word_predictor.h5")
    with open(BASE_DIR / "tokenizer.pickle", "rb") as handle:
        loaded_tokenizer = pickle.load(handle)
    return loaded_model, loaded_tokenizer


model, tokenizer = load_predictor_assets()


# Function to predict the next word
def predict_next_word(model, tokenizer, text, max_sequence_len):

    token_list = tokenizer.texts_to_sequences([text])[0]

    if not token_list:
        return None

    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding="pre"
    )

    predicted = model.predict(token_list, verbose=0)

    predicted_word_index = np.argmax(predicted, axis=1)[0]

    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word

    return None


# Streamlit app
st.title("Next Word Predictor With LSTM")

input_text = st.text_input("Enter a text:")

if st.button("Predict Next Word"):

    if not input_text.strip():
        st.warning("Please enter some text.")

    else:
        max_sequence_len = model.input_shape[1] + 1

        next_word = predict_next_word(
            model,
            tokenizer,
            input_text,
            max_sequence_len
        )

        if next_word:
            st.success(f"Predicted Next Word: {next_word}")
        else:
            st.warning("Unable to predict the next word. Check your input.")
