# SEMANTIC RAG API System with FastAPI

A simple, clean **Retrieval-Augmented Generation (RAG)** system built with FastAPI,  featuring semantic chunking, vector embeddings, and AI-powered responses.

## Features

- Semantic chunking of documents (configurable chunk size)
- Embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Vector storage with **ChromaDB**
- Generation using **Google Gemini 2.5 Flash**
- Support for PDF, DOCX, and TXT files
- No LangChain - built from scratch
- Configurable: Environment-based configuration
- RESTful API: FastAPI endpoints for upload, query, and re-chunking

## Setup Instructions
1. Install Dependencies
```
pip install -r requirements.txt
```
2. Configure Environment Variables
```
Create a .env file in the project root (use .env.example as a template):
```
cp .env.example .env
```
Edit the .env file and add your API keys:
```
GEMINI_API_KEY=your_actual_gemini_api_key
HF_API_KEY=your_huggingface_key
```
Required Variables:

- GEMINI_API_KEY: Get from Google AI Studio
- HF_API_KEY: Get from [HuggingFace Token] (https://huggingface.co/settings/tokens)
- EMBED_MODEL_NAME: sentence-transformers/all-MiniLM-L6-v2
- LLM_MODEL_NAME: gemini-2.0-flash-exp
- CHROMA_DB_HOST: localhost
- RAG_DATA_DIR: ./uploaded_data
- CHUNK_LENGTH: 500
- PORT: 8000

3. **Run the Server**
uvicorn main:app 
The API will be available at http://localhost:8000

## Endpoints

| Method | Endpoint   | Description                    |
|--------|------------|--------------------------------|
| POST   | `/upload`  | Upload document (multipart)    |
| POST   | `/prompt`  | Ask questions (JSON)           |
| GET    | `/health`  | Health check                   |

## How It Works

### Semantic Chunking
The system splits documents into chunks based on:
- Paragraph and Sentence boundaries (using punctuation detection)
- Target chunk length (configurable via `CHUNK_LENGTH`)
- Semantic coherence (sentences stay together)

### RAG Pipeline
1. **Upload**: Document is chunked and embedded
2. **Storage**: Chunks and embeddings stored in ChromaDB
3. **Query**: User query is embedded using the same model
4. **Retrieval**: Most similar chunks retrieved via cosine similarity
5. **Generation**: Gemini generates answer using retrieved context

## Troubleshooting

### Issue: "Gemini API not initialized"
- Ensure `GEMINI_API_KEY` is set in `.env`
- Verify your API key is valid

### Issue: "No relevant documents found"
- Upload documents first using `/upload` endpoint
- Ensure documents contain text content

### Issue: Import errors
- Run `pip install -r requirements.txt`
- Ensure you're using Python 3.8+

## Testing the System

1. **Upload a document:**
```bash
echo "Artificial intelligence is transforming the world. Machine learning enables computers to learn from data." > test.txt
curl -X POST "http://localhost:8000/upload" -F "file=@test.txt"
```

2. **Query the system:**
```bash
curl -X POST "http://localhost:8000/prompt" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is AI?"}'
```

## License

MIT License
