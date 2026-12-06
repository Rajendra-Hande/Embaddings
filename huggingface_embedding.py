#pip install langchain_huggingface
from langchain_huggingface import HuggingFaceEmbeddings 

#pip install -U sentence-transformers
embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
)

vector = embeddings.embed_query("Hello world!")

print(type(vector))
print(f"Length of embedding: {len(vector)}")
print(vector[:5])  # Print the first 5 dimensions of the embedding