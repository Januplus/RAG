from pinecone import Pinecone
from dotenv import load_dotenv
from typing import List
import os

pinecone = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pinecone.Index(os.getenv("PINECONE_INDEX_NAME"))

def vector_data_to_upsert(chunks: List[str], embeddings: List[List[float]], namespace: str = ""):
    vector_dataset = []
    for i ,(chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vector_data = {
            "id" : f"chunk_{i}",
            "values" : embedding,
            "metadata" : {
                "text" : chunk,
                "index" : i,
            }
        }
        vector_dataset.append(vector_data)
    
    batch_size = 100 # 100 is pinecone recommended 
    for i in range(0, len(vector_dataset), batch_size):
        batch_data = vector_dataset[i: i+batch_size]
        index.upsert(vectors=batch_data, namespace=namespace)

def user_query_to_vector(query_vector: List[float], top_k: int = 4, namespace: str="hr_policy"):
    get_data = index.query(
        vector=query_vector,
        top_k= top_k,
        include_metadata= True,
        namespace=namespace
    )
    matched_chunks = []
    for match in get_data.matches:
        matched_chunks.append(match.metadata.get("text",""))
    return matched_chunks
