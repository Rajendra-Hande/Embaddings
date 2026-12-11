from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings   
from dotenv import load_dotenv
import os   

load_dotenv()

embedding = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

documents = [
    Document(
        page_content="Python is a popular programming language.",
        metadata={"source": "python_book"}
    ),
    Document(
        page_content="LangChain helps developers build LLM applications.",
        metadata={"source": "langchain_docs"}
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors.",
        metadata={"source": "ai_notes"}
    )
]

vector_store = InMemoryVectorStore(embedding)

print(vector_store)

# 1.Add documents to the vector store, it will return a list of ids for the added documents
ids = vector_store.add_documents(documents)
print(ids)

# 2. You can also create a vector store directly from documents using the `from_documents` class method
vector_store = InMemoryVectorStore.from_documents(
    documents,
    embeddings
)

# 3. You can also create a vector store directly from texts using the `from_texts` class method
texts = [
    "Python is easy",
    "LangChain supports RAG"
]

vector_store = InMemoryVectorStore.from_texts(
    texts,
    embeddings
)

results = vector_store.similarity_search("What is LangChain?", k=2)
for doc in results:
    print(doc.page_content, doc.metadata)