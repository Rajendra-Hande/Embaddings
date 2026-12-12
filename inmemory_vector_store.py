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
    embedding
)

# 3. You can also create a vector store directly from texts using the `from_texts` class method

texts = [
    "Python is easy",
    "LangChain supports RAG"
]

vector_store = InMemoryVectorStore.from_texts(
    texts,
    embedding
)

# 4. You can perform a similarity search to find documents similar to a query

results = vector_store.similarity_search("What is LangChain?", k=2)
for doc in results:
    print(doc.page_content)

results = vector_store.similarity_search_with_score("What is LangChain?", k=2)
for doc, score in results:
    print(f"Score: {score}, Content: {doc.page_content}")


docs = vector_store.max_marginal_relevance_search(
    "Python",
    k=3
)

retriever = vector_store.as_retriever()

docs = retriever.invoke("Python", k=1)
for doc in docs:
    print(f"Content: {doc.page_content}")
