from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embedding = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

Texts = [
    "Python is a popular programming language.",
    "LangChain helps developers build LLM applications.",
    "Embeddings convert text into numerical vectors."
]

vector_store = FAISS.from_texts(Texts, embedding)

print(vector_store)
print(f"Number of vectors in the store: {vector_store.index.ntotal}")
print(f"Dimension of the vectors: {vector_store.index.d}")
print(f"documents ids:{vector_store.index_to_docstore_id}")
