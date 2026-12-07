from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
import math

load_dotenv()

def euclidean_distance(vec1, vec2):

    if(len(vec1) != len(vec2)):
        raise ValueError("Vectors must be of the same length.")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec1, vec2)))

# create three documents with page_content and metadata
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

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks =  splitter.split_documents(documents)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)
texts = [chunk.page_content for chunk in chunks]

vectors = embeddings.embed_documents(texts) 

query = input("Enter your query: ")
query_vector = embeddings.embed_query(query)

distances = []    
for vector in vectors:
    distance = euclidean_distance(query_vector, vector)
    distances.append(distance)

print("\nEuclidean distances between the query and each document chunk:")
for index, (distance, chunk) in enumerate(zip(distances, chunks)):
    print(f"="*50)
    print(f"Chunk {index + 1}")
    print(f"="*50)
    print(f"Document Chunk: {chunk.page_content}")
    print(f"Metadata: {chunk.metadata}")
    print(f"embedding_vector: {vectors[index][:10]}")  # Print the first 10 dimensions of the embedding
    print(f"Length of embedding: {len(vectors[index])}")
    print(f"Euclidean Distance: {distance}")
    

