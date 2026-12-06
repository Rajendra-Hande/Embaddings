from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import numpy as np
import os
import math

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1" 
)

query1 = input("Enter the first query: ")
query2 = input("Enter the second query: ")

vector1 = embeddings.embed_query(query1)
print("\n" + "="*50)
print(f"Details of Vector1")
print("="*50)
print(f"length of embedding for query1: {len(vector1)}")
print(vector1[:10])  # Print the first 10 dimensions of the embedding for query1


print("\n" + "="*50)
print(f"Details of Vector2")
print("="*50)
vector2 = embeddings.embed_query(query2)
print(f"length of embedding for query2: {len(vector2)}")
print(vector2[:10])  # Print the first 10 dimensions of the embedding for query2

# first approach to calculate cosine similarity without using numpy
def cosine_similarity(vec1, vec2):
    if len(vec1) != len(vec2):
        raise ValueError("Vectors must be of the same length")
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a ** 2 for a in vec1))
    magnitude2 = math.sqrt(sum(b ** 2 for b in vec2))
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    return dot_product / (magnitude1 * magnitude2)

# second approach to calculate cosine similarity using numpy
def cosine_similarity_numpy(vec1, vec2):
    if len(vec1) != len(vec2):
        raise ValueError("Vectors must be of the same length")    
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    dot_product = np.dot(vec1, vec2)
    magnitude1 = np.linalg.norm(vec1)
    magnitude2 = np.linalg.norm(vec2)
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    return dot_product / (magnitude1 * magnitude2)

print(f"\nCosine Similarity: {cosine_similarity(vector1, vector2):.2f}")
print(f"Cosine Similarity (NumPy): {cosine_similarity_numpy(vector1, vector2):.2f}")




