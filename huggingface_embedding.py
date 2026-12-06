#pip install langchain_huggingface
from langchain_huggingface import HuggingFaceEmbeddings 

#pip install -U sentence-transformers
embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
)

vectors = embeddings.embed_query("Hello world!")

print(type(vectors))
print(f"Length of embedding: {len(vectors)}")
print(vectors[:5])  # Print the first 10 dimensions of the embedding