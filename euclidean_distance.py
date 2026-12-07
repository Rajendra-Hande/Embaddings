from langcahain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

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

def euclidean_distance(vec1, vec2):
    
    return sum((a - b) ** 2 for a, b in zip(vec1, vec2)) ** 0.5

