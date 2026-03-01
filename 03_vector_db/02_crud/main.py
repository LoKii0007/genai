import chromadb

chroma_client = chromadb.Client()

collection = chroma_client.create_collection(name = "crud_chroma")

collection.add(
    ids=['1', '2', '3', '4', '5'],
    documents=[
        "Amazing product, very good quality and fast delivery.",
        "Not satisfied with the build quality, feels cheap.",
        "Great value for money. Highly recommend buying this.",
        "Average experience, packaging was damaged but item works.",
        "Excellent performance and battery life exceeded expectations."
    ],
    metadatas=[
        {"rating": 5, "category": "positive", "product": "headphones"},
        {"rating": 2, "category": "negative", "product": "headphones"},
        {"rating": 4, "category": "positive", "product": "headphones"},
        {"rating": 3, "category": "neutral", "product": "headphones"},
        {"rating": 5, "category": "positive", "product": "headphones"}
    ]
)

# embeddings are not created for metadatas 

# res = collection.query(
#     query_texts=['cheap'],
#     n_results=1
# )


res = collection.query(
    query_texts=['cheap'],
    # n_results=1,
    where={
        "category":"positive"
    }
)

print(res)

#* update 
collection.update(
    ids=['2'],
    documents=[
        "Not satisfied with the build quality, feels cheap.",
    ],
    metadatas=[
        {"rating": 1, "category": "negative", "product": "headphones"},
    ]
)

updated_res = collection.query(
    query_texts=['cheap'],
    n_results=1
)

print(updated_res)

#* delete 
collection.delete(
    ids=['4', '5']
)

print(collection.peek())

#* delete collection 
chroma_client.delete_collection(name="crud_chroma")