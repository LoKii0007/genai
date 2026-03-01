import streamlit as st
import pandas as pd
from data_extractor import extract

st.title('financial data extractor')

paragraph = st.text_area("enter financial graph")

# mock function 
def extract(text):
    return {
        'revenue_actual': '93.5 billion',
        'revenue_expected': '98.8 billion',
        'eps_actual': '1.65',
        'eps_expected': '1.6',
    }

# button to extract data 

if st.button("Extract"):
    if paragraph:
        extracted_data = extract(paragraph)
        data = {
            'measure' : ['revenue', 'eps'],
            'estmiated':[extracted_data['revenue_expected'], extracted_data['eps_expected']],
            'actual':[extracted_data['revenue_actual'], extracted_data['eps_actual']]
        }
        df = pd.DataFrame(data)
        st.table(df)
    else:
        st.warning("please enter a paragraph to extract data from.")