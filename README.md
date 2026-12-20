# Intelligent Document Q&A Assistant (RAG)

A Retrieval-Augmented Generation (RAG) application where you upload a PDF and ask questions about it. The answers are generated only from the content of the uploaded document, and each answer shows the page numbers it came from.

## Features

- Upload a PDF through a simple web page
- Extract text from every page
- Split the text into chunks
- Create embeddings with Sentence Transformers
- Store the embeddings in ChromaDB
- Find the most relevant chunks for each question (semantic search)
- Generate an answer from those chunks using a local LLM
- Show the source pages of the answer

## Tech Stack

- Python
- LangChain
- ChromaDB
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Ollama (`llama3.2`)
- Gradio
- pdfplumber

## How It Works

1. **Upload:** the user uploads a PDF.
2. **Extract:** pdfplumber reads the text of each page.
3. **Chunk:** the text is split into chunks of about 800 characters with a small overlap.
4. **Embed:** each chunk is converted into an embedding with Sentence Transformers.
5. **Store:** the embeddings are saved in ChromaDB along with the page number.
6. **Retrieve:** for a question, the 5 chunks closest in meaning are found.
7. **Answer:** the chunks and the question are sent to the LLM in a prompt that says to answer only from the context. If the answer is not in the document, it replies "Not found in document."
8. **Source:** the page numbers of the retrieved chunks are shown with the answer.

## Setup

1. Install [Ollama](https://ollama.com/) and download the model:

   ```bash
   ollama pull llama3.2
   ```

2. Install the Python packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   python app.py
   ```

4. Open the link shown in the terminal, upload a PDF, click **Process PDF**, and ask your questions.

The first run downloads the embedding model (about 90 MB), so it needs an internet connection.

## Project Structure

```
document-qa-rag-assistant/
├── app.py
├── requirements.txt
└── README.md
```
