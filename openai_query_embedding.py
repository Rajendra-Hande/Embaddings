from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# Using api_key
# embeddings = OpenAIEmbeddings(
#     model="text-embedding-3-large",   
# )

# using Openroueter API key and base_url
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)
embeddings = embeddings.embed_query("Hello world")
print(embeddings)

