import os
from dotenv import load_dotenv

load_dotenv()
COHERE_API_KEY = os.getenv('COHERE_API_KEY')
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./app/chroma")
COHERE_CHAT_MODEL = os.getenv('COHERE_CHAT_MODEL', 'command-a-03-2025')
CHROMA_MODE = os.getenv("CHROMA_MODE", "local")
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8002"))
