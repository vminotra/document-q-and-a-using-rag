import chromadb

db_path = "C:/Users/vik20/Desktop/rag-project"
client = chromadb.PersistentClient(path=db_path)
collection = client.get_collection(name="fixed_token_chunks")

res = collection.get(limit=100, offset=0)
print(res)
