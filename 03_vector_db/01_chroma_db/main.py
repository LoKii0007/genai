import chromadb

chroma_client = chromadb.Client()

collection = chroma_client.create_collection(name="news_collection") 

collection.add(
    ids = ['id1', 'id2'],
    documents = [
        "gemini 3.1 is trash",
        "i like cars"
    ]
)

results = collection.query(
    query_texts = 'datasets were bad for training'
)

print(results)