from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv() 

# embeddings = OpenAIEmbeddings(
#     model="text-embedding-3-large",   
# )

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)
embeddings = embeddings.embed_query("Hello world")
print(embeddings)

