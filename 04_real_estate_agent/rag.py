from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from uuid import uuid4
from pathlib import Path


# ================= CONFIG =================

COLLECTION_NAME = "real_estate"
VECTORSTORE_DIR = Path(__file__).parent / "resources/vector_store"
CHUNK_SIZE = 1000
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

llm = None
vector_store = None


# ================= INITIALIZATION =================

def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatOllama(model="granite4")

    if vector_store is None:
        ef = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=ef,
            persist_directory=str(VECTORSTORE_DIR)
        )


# ================= GENERATE ANSWER =================

def generate_answer(query):

    if not vector_store:
        raise RuntimeError("vector store not initialized")

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template(
        """
        Answer the question ONLY using the provided context.
        If the answer is not in the context, say you don't know.

        Context:
        {context}

        Question:
        {question}
        """
    )

    # LCEL RAG pipeline (no chains module)
    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = rag_chain.invoke(query)

    return answer



# ================= PROCESS URLS =================

def process_urls(urls):

    print("initializing components...")
    initialize_components()

    vector_store.reset_collection()

    print("loading data...")
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    print("splitting in chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " "],
        chunk_size=CHUNK_SIZE
    )

    docs = text_splitter.split_documents(data)

    uuids = [str(uuid4()) for _ in range(len(docs))]

    print("storing in db...")
    vector_store.add_documents(
        ids=uuids,
        documents=docs
    )


# ================= MAIN =================

if __name__ == "__main__":

    urls = [
        "https://in.investing.com/news/economy-news/pentagon-warns-trump-of-risks-in-extended-iran-military-campaign--wsj-93CH-5252662",
        "https://fred.stlouisfed.org/series/MORTGAGE30US"
    ]

    process_urls(urls)

    answer = generate_answer(
        "what is the 30 year fixed mortgage rate along with the date"
    )

    print(f"Answer: {answer}")