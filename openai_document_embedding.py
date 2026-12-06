from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
import os

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", 
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") 
)

documents = [
    Document(
        page_content="LangChain is a framework for building applications powered by Large Language Models.",
        metadata={"source": "article", "topic": "langchain"}
    ),
    Document(
        page_content="Retrieval-Augmented Generation (RAG) combines information retrieval with text generation.",
        metadata={"source": "article", "topic": "rag"}
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors that capture semantic meaning.",
        metadata={"source": "article", "topic": "embeddings"}
    )
]

for index, document in enumerate(documents):
    print(f"\nFirst document {index + 1}:")
    print("="*50)    
    print(f"Document: {document.page_content}")    
    print(f"Metadata: {document.metadata}")

texts = [doc.page_content for doc in documents]
embedding_vectors = embeddings.embed_documents(texts)
print("\n" + "="*50)
print("Embedding Vectors:")
for index, vector in enumerate(embedding_vectors):
    print(f"\nEmbedding Vector for Document {index + 1}:")
    print("="*50)
    print(f"Length of embedding: {len(vector)}")
    print(vector[:10])  # Print the first 10 dimensions of the embedding    