from pathlib import Path
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

chroma_client = chromadb.Client()

collection_name = "faq_collection"
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-miniLM-L6-v2"
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODLE_NAME = "openai/gpt-oss-120b"


print(GROQ_API_KEY)
client = Groq(
    api_key=GROQ_API_KEY,
)


def ingest_faq_data(path):
    existing_collections = [c.name for c in chroma_client.list_collections()]
    if collection_name in existing_collections:
        raise RuntimeError("this collection already exists")

    print("creating collection")
    faq_collection = chroma_client.get_or_create_collection(
        name=collection_name, embedding_function=ef
    )

    print("reading csv data")
    csv_data = pd.read_csv(path)

    documents = csv_data["question"].to_list()
    metadata = [{"answer": ans} for ans in csv_data["answer"].to_list()]
    ids = [f"id_{i}" for i in range(len(documents))]

    faq_collection.add(documents=documents, metadatas=metadata, ids=ids)


def get_context(query):
    faq_collection = chroma_client.get_collection(name=collection_name)

    query_result = faq_collection.query(query_texts=query)

    return query_result


def get_answer(query):

    result = get_context(query)

    context = "".join([r.get("answer") for r in result["metadatas"][0]])

    print("context : ", context)

    prompt = f"""
    Use the question and context to generate an answer for the question using the given context only. If you dont find any releveant answer in the context just return "I dont know"

    question : {query}
    context : {context}
    """

    print('generating answer...')
    answer = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model=GROQ_MODLE_NAME,
    )
    
    print(answer.choices[0].message.content)

    return answer.choices[0].message.content


faq_path = Path(__file__).parent / "resources/faq_data.csv"

if __name__ == "__main__":
    print(faq_path)

    ingest_faq_data(faq_path)

