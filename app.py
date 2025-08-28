import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# LOAD THE LSTM MODEL
model=load_model('next_word_lstm.h5')

# LOAD THE TOKENIZER
with open('tokenizer.pkl','rb') as file:
    tokenizer=pickle.load(file)

# FUNCTION TO PREDICT THE NEXT WORD
def predict_next_word(model, tokenizer, text, max_sequence_length):
    # Convert input text (string) to tokens
    token_list = tokenizer.texts_to_sequences([text])[0]

    # If it's longer than allowed, trim it
    if len(token_list) >= max_sequence_length:
        token_list = token_list[-(max_sequence_length-1):]

    # Pad the sequence
    
    token_list = pad_sequences([token_list], maxlen=max_sequence_length-1, padding='pre')

    # Predict the next word
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=-1)[0]

    # Map index back to word
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# stramlit app
st.title('NEXT WORD PREDICTION')
input_text=st.text_input("ENTER THE SEQUENCE OF WORDS","To be or not to be")
if st.button("PREDICT NEXT WORD"):
    max_sequence_len=model.input_shape[1]+1
    next_word=predict_next_word(model,tokenizer,input_text,max_sequence_len)
    st.write(f'NEXT WORD: {next_word}')
