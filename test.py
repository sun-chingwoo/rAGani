from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()
client = genai.Client(api_key=os.getenv("GAK"))

class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts):
        pass  # not needed for querying

    def embed_query(self, text):
        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        return result.embeddings[0].values

db = Chroma(persist_directory="chroma", embedding_function=GeminiEmbeddings())
results = db.similarity_search("Who did Luffy fight?", k=3)

for r in results:
    print("-", r.page_content)