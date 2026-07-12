import os
import uuid
from io import BytesIO
from typing import List
import dotenv
import google.generativeai as genai
import chromadb
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


# Load environment variables
dotenv.load_dotenv()


# File parsing imports
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

try:
    import docx
except ImportError:
    docx = None


# -------------------- Configuration --------------------
HF_API_KEY = os.environ.get("HF_API_KEY")
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "gemini-2.5-flash")
CHROMA_DB_HOST = os.environ.get("CHROMA_DB_HOST", "")
CHROMA_DB_PORT = os.environ.get("CHROMA_DB_PORT", "8000")
RAG_DATA_DIR = os.environ.get("RAG_DATA_DIR", "uploaded_data")
CHUNK_LENGTH = int(os.environ.get("CHUNK_LENGTH", 500))
SERVER_PORT = int(os.environ.get("SERVER_PORT", 8000))


# Create the data directory
os.makedirs(RAG_DATA_DIR, exist_ok=True)

# Embedding Model
embedding_model = SentenceTransformer(EMBED_MODEL_NAME)

# Configure the Gemini client SDK
genai.configure(api_key=GEMINI_API_KEY)
llm_model = genai.GenerativeModel(LLM_MODEL_NAME)

# Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path=os.path.join(RAG_DATA_DIR, "chroma_db"))
collection = chroma_client.get_or_create_collection(name="rag_collection")

# FastAPI Setup
app = FastAPI(title="SEMANTIC RAG API")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Schemas
class QueryRequest(BaseModel):
    query: str

# -------------------- Helper Functions --------------------
def chunk_text(text: str, size: int = CHUNK_LENGTH) -> List[str]:
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_length = 0
    
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
            
        # If a paragraph is exceptionally long, split it by sentences
        if len(paragraph) > size:
            sentences = paragraph.replace(". ", ".\n").split("\n")
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if current_length + len(sentence) > size:
                    if current_chunk:
                        chunks.append(" ".join(current_chunk))
                    current_chunk = [sentence]
                    current_length = len(sentence)
                else:
                    current_chunk.append(sentence)
                    current_length += len(sentence) + 1
        else:
            if current_length + len(paragraph) > size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [paragraph]
                current_length = len(paragraph)
            else:
                current_chunk.append(paragraph)
                current_length += len(paragraph) + 1
                
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks


def extract_text(filename: str, content: bytes) -> str:
    """
    Text extractor handling Text, Markdown, PDF, and DOCX.
    """
    lower = filename.lower()
    
    if lower.endswith(".txt") or lower.endswith(".md"):
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="ignore")

    if lower.endswith(".pdf"):
        if PyPDF2 is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="PyPDF2 is not installed. PDF processing is unavailable."
            )
        reader = PyPDF2.PdfReader(BytesIO(content))
        txt = []
        for p in reader.pages:
            try:
                extracted = p.extract_text()
                if extracted:
                    txt.append(extracted)
            except Exception:
                continue
        return "\n".join(txt)

    if lower.endswith(".docx"):
        if docx is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="python-docx is not installed. DOCX processing is unavailable."
            )
        d = docx.Document(BytesIO(content))
        return "\n".join([p.text for p in d.paragraphs])

    # Fallback to general string decoding
    try:
        return content.decode("utf-8")
    except Exception:
        return content.decode("latin-1", errors="ignore")


# -------------------- Endpoint Definitions --------------------

@app.post("/upload")
def upload_files(file: UploadFile = File(...)):
    """
    POST endpoint to upload a single document (named 'file' to match Swagger configuration).
    Builds embeddings locally via sentence-transformers and upserts them to ChromaDB.
    """
    content = file.file.read()
    text = extract_text(file.filename, content)
    chunks = chunk_text(text, size=CHUNK_LENGTH)
    
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file contains no extractable text."
        )
        
    # Save raw file to RAG Data Directory for verification/archiving
    dest_path = os.path.join(RAG_DATA_DIR, file.filename)
    with open(dest_path, "wb") as out:
        out.write(content)
        
    # Generate custom vectors and structure data payloads for ChromaDB
    embeddings = embedding_model.encode(chunks).tolist()
    ids = [f"{uuid.uuid4().hex}" for _ in chunks]
    metadatas = [{"filename": file.filename} for _ in chunks]
    
    # Clean upsert payload to ChromaDB collection
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=chunks
    )

    return {
        "status": "success", 
        "uploaded_files": [file.filename], 
        "total_chunks": len(chunks)
    }


@app.post("/prompt")
def prompt_rag(payload: QueryRequest):
    # 1. Embed user query using same embedding model
    q_embedding = embedding_model.encode(payload.query).tolist()
    
    # 2. Retrieve top matching items from ChromaDB
    query_results = collection.query(
        query_embeddings=[q_embedding],
        n_results=5
    )
    
    # Flatten documents list retrieved
    retrieved_contexts = []
    if query_results.get("documents") and len(query_results["documents"]) > 0:
        retrieved_contexts = query_results["documents"][0]
        
    context_block = "\n---\n".join(retrieved_contexts)
    
    # 3. Create context-aware prompt for the Gemini LLM
    generation_prompt = f"""You are a helpful, professional assistant answering a user query.

You must base your answer strictly and entirely on the Context block provided below. If the Context block does not contain information to answer the question, state politely that the provided context does not have sufficient information to answer.

Context:
{context_block}

Question: {payload.query}

Please generate a succinct, structured, and informative answer.
"""
    
    try:
        # Submit the prompt payload to Gemini LLM
        response = llm_model.generate_content(generation_prompt)
        answer = response.text
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate completion from Gemini LLM: {str(e)}"
        )
        
    return {
        "answer": answer,
        "retrieved_context": retrieved_contexts
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "SEMANTIC RAG API"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=SERVER_PORT, reload=True)
