"""Settings used by the other backend files."""
import os
from pathlib import Path

import certifi
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).parent.parent
load_dotenv(PROJECT_DIR / ".env")  # makes the keys in .env available

# Python on a Mac can start with an empty list of trusted certificates, and then
# the Neo4j connection fails. certifi is a ready-made list, so tell Python to use it.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# Step 1: scraping
URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
DATA_DIR = PROJECT_DIR / "data"
MD_FILE = DATA_DIR / "schemes.md"

# Step 2: vector search
FAISS_DIR = DATA_DIR / "faiss_index"
EMBEDDING_MODEL = "text-embedding-3-small"

# Step 3: knowledge graph
FACTS_FILE = DATA_DIR / "facts.json"
CHAT_MODEL = "gpt-4o-mini"
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
