from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
load_dotenv()

#crete three documents with page_content and metadata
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
    )]

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", 
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") 
)

texts = [doc.page_content for doc in documents]

vectors = embeddings.embed_documents(texts)

#create a list of records containing document, metadata, and embedding_vector
recoreds = []
for index, document in enumerate(documents):
    record = {
        "document": document.page_content,
        "metadata": document.metadata,
        "embedding_vector": vectors[index]
    }
    recoreds.append(record)

#print the records with document, metadata, and embedding_vector
for index, record in enumerate(recoreds):
    print(f"\nRecord {index + 1}:")
    print("="*50)
    print(f"Document: {record['document']}")
    print(f"Metadata: {record['metadata']}")
    print(f"Length of embedding: {len(record['embedding_vector'])}")
    print(record['embedding_vector'][:10])  # Print the first 10 dimensions of the embedding        
    