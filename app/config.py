import os
from dotenv import load_dotenv

load_dotenv()
COHERE_API_KEY = os.getenv('COHERE_API_KEY')
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./app/chroma")
COHERE_CHAT_MODEL = os.getenv('COHERE_CHAT_MODEL', 'command-a-03-2025')
