import streamlit as st
from rag import generate_answer
from rag import process_urls

st.title("real estate agent workflow")

url1 = st.text_input("URL 1")
url2 = st.text_input("URL 2")
url3 = st.text_input("URL 3")

query = st.text_input("enter query")

placeholder = st.empty()

process_url_button = st.button("process urls")

if(process_url_button):
    urls = [url for url in (url1, url2, url3) if url != ""]

    if len(urls) == 0:
        placeholder.text("please provide at leaast 1 url")
        # raise RuntimeError("no url provided")
    
    if len(query) == 0:
        placeholder.text("please provide a query")
        # raise RuntimeError("no query provided")

    process_urls(urls)

    answer = generate_answer(query)
    placeholder.text(answer)


    print(f"answer : {answer}")

