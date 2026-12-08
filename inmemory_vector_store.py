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

ids = vector_store.add_documents(documents)
print(ids)
