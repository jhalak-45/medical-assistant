# MediMind AI – Medical Knowledge Assistant Using RAG and LLMs

MediMind AI is an AI-powered medical knowledge assistant built using **Retrieval-Augmented Generation (RAG)**. It retrieves relevant information from medical documents and uses a Large Language Model (LLM) to generate context-aware answers to user questions.

The project combines semantic search, vector databases, and generative AI to make medical information easier to access and understand.

## Features

- **PDF-based Knowledge Retrieval:** Extracts and processes information from medical PDF documents.
- **Semantic Search:** Uses Sentence Transformers to find relevant document content based on user queries.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **LLM-powered Responses:** Uses the Groq API to generate natural-language answers.
- **Source References:** Returns relevant source information alongside generated answers.
- **Modern Web Interface:** React-based frontend for interacting with the assistant.
- **REST API:** FastAPI backend connects the frontend with the RAG pipeline.

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | React, JavaScript, Vite |
| Backend | Python, FastAPI |
| LLM Provider | Groq API |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| PDF Processing | Python PDF processing libraries |
| Environment Management | Python virtual environment |

## System Architecture

```text
             User
              |
              v
       React Frontend
              |
              v
        FastAPI Backend
              |
              v
       User's Question
              |
              v
       Question Embedding
              |
              v
         ChromaDB
              |
              v
      Relevant Documents
              |
              v
       Context + Question
              |
              v
          Groq LLM
              |
              v
       Generated Answer
              |
              v
       React Frontend
```

## Project Structure

```text
medical-rag-assistant/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── .env.example
│
├── src/
│   ├── retriever.py
│   ├── generator.py
│   └── vector_store.py
│
├── database/
│   └── ChromaDB files
│
├── data/
│   └── Medical PDF documents
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*The structure above represents the main project components; filenames may vary depending on your implementation.*

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/ASIM-ARGHAULE/medical-rag-assistant.git

cd medical-rag-assistant
```

### 2. Create a Python Virtual Environment

```bash
python -m venv .venv
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Get your API key from [Groq Console](https://console.groq.com/).

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Start the FastAPI Backend

From the project root:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
uvicorn main:app --reload --host 127.0.0.1 --port 8000

```

Backend API:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

### 6. Configure and Start the React Frontend

Open another terminal:

```bash
cd frontend
npm install
```

Create `frontend/.env.local`:

```env
VITE_API_URL=http://localhost:8000
```

Start the development server:

```bash
npm run dev
```

Open the frontend in your browser:

```text
http://localhost:5173
```

## How It Works

1. **Document Processing:** Medical PDF documents are extracted and divided into smaller text chunks.
2. **Embedding Generation:** Sentence Transformers converts text chunks into numerical vector representations.
3. **Vector Storage:** ChromaDB stores the embeddings and associated document metadata.
4. **Question Processing:** The user's question is converted into an embedding.
5. **Semantic Retrieval:** ChromaDB retrieves the most relevant document chunks.
6. **Context Generation:** Retrieved content is provided to the LLM as context.
7. **Answer Generation:** Groq generates a response based on the retrieved information.
8. **Response Delivery:** FastAPI returns the answer and source information to the React frontend.

## API Endpoint

### POST `/api/chat`

Example request:

```json
{
  "question": "What are the common symptoms of diabetes?"
}
```

Example response:

```json
{
  "answer": "Diabetes may cause symptoms such as increased thirst, frequent urination, and fatigue...",
  "sources": []
}
```

*The response's `sources` field contains the source references returned by the backend.*

## Future Improvements

- Conversation history and contextual follow-up questions.
- Support for multiple medical PDF documents.
- Improved retrieval using hybrid search.
- Reranking retrieved document chunks.
- User authentication and chat history.
- Better source citation and document-page references.
- Evaluation of retrieval accuracy and answer quality.
- Cloud deployment and production monitoring.

## Disclaimer

MediMind AI is an educational and research project developed to demonstrate Retrieval-Augmented Generation and Large Language Models.

It provides informational responses based on its available document collection. It is **not a medical diagnostic system** and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

Always consult a qualified healthcare professional for medical concerns.

## Author

**Asim Arghaule**



⭐ If you find this project interesting, consider giving the repository a star!
