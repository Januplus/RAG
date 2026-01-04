from openai import OpenAI
from dotenv import load_dotenv
from typing import List
import os

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = "text-embedding-3-small"

def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """Embed chunks using OpenAI's embedding system."""
    embeddings = []
    for chunk in chunks:
        response = client.embeddings.create(
            input= chunk,
            model=EMBEDDING_MODEL
        )
        embeddings.append(response.data[0].embedding)
    return embeddings

def user_query(query: str) -> List[float]:
    """Embed the user query using Open AI embedding system."""
    response = client.embeddings.create(
        input=query,
        model= EMBEDDING_MODEL
    )
    return response.data[0].embedding
