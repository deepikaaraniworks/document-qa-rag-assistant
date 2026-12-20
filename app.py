import pdfplumber
import gradio as gr

from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # Sentence Transformers embeddings
from langchain_chroma import Chroma                       # ChromaDB vector database
from langchain_ollama import ChatOllama                   # local LLM that writes the answer

# ---------- Settings ----------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # turns text into numbers
LLM_MODEL = "llama3.2"                                       # make sure it is installed in Ollama

db = None  # the ChromaDB vector database for the current PDF

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
llm = ChatOllama(model=LLM_MODEL, temperature=0)


# ---------- Step 1: extract text from the PDF ----------
def extract_pages(pdf_file):
    """Read every page and return a list of (page_number, text)."""
    pages = []
    with pdfplumber.open(pdf_file) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text()
            if page_text:
                pages.append((page_number, page_text))
    return pages


# ---------- Step 2, 3, 4: split into chunks, create embeddings, store in ChromaDB ----------
def create_db(pages):
    global db

    if not pages:
        return "No readable text found in the PDF."

    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=800,      # each chunk is about 800 characters
        chunk_overlap=150,   # neighbouring chunks share 150 characters
        length_function=len,
    )

    # Split each page and remember the page number of every chunk.
    texts = []
    metadatas = []
    for page_number, page_text in pages:
        for chunk in splitter.split_text(page_text):
            texts.append(chunk)
            metadatas.append({"page": page_number})

    if not texts:
        return "No chunks were generated from the PDF."

    # Chroma creates the embeddings with Sentence Transformers and stores them.
    db = Chroma.from_texts(texts, embeddings, metadatas=metadatas)
    return f"Successfully stored {len(texts)} chunks in ChromaDB."


def clear_db():
    """Remove the previous PDF's data so old and new PDFs do not get mixed."""
    global db
    if db is not None:
        db.delete_collection()
        db = None


def process_file(file_path):
    clear_db()

    if not file_path:
        return "Please upload a PDF first."

    try:
        pages = extract_pages(file_path)
        return create_db(pages)
    except Exception as exc:
        return f"Error processing PDF: {exc}"


# ---------- Step 5, 6, 7: retrieve, generate the answer, show the source ----------
def ask_ai(question):
    if db is None:
        return "Please upload and process a PDF first."

    if not question or not question.strip():
        return "Please enter a question."

    try:
        # Find the 5 chunks whose meaning is closest to the question.
        retrieved_docs = db.similarity_search(question, k=5)
        context = "\n\n".join(doc.page_content for doc in retrieved_docs)

        prompt = f"""You are a helpful PDF assistant.
Answer using only the context below.
If the answer is not present in the context, say:
"Not found in document."

Context:
{context}

Question:
{question}

Answer:"""

        response = llm.invoke(prompt)

        # Show which pages the answer came from.
        source_pages = sorted({doc.metadata["page"] for doc in retrieved_docs})
        sources = ", ".join(str(page) for page in source_pages)
        return f"{response.content}\n\nSource: page(s) {sources}"
    except Exception as exc:
        return (
            f"Error: {exc}\n\n"
            "Check that Ollama is running and that the model is installed using `ollama list`."
        )


# ---------- Simple web page ----------
with gr.Blocks(title="Document Q&A Assistant (RAG)") as app:
    gr.Markdown("# Intelligent Document Q&A Assistant (RAG)")
    gr.Markdown(
        f"**Embeddings:** `{EMBEDDING_MODEL}` | **Vector database:** ChromaDB | **LLM:** `{LLM_MODEL}`"
    )

    pdf = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
    process_btn = gr.Button("Process PDF", variant="primary")
    status = gr.Textbox(label="Processing status", interactive=False)

    question = gr.Textbox(label="Ask a question", placeholder="Ask something about the uploaded PDF...")
    ask_btn = gr.Button("Ask AI")
    answer = gr.Textbox(label="Answer", lines=10, interactive=False)

    process_btn.click(process_file, inputs=pdf, outputs=status)
    ask_btn.click(ask_ai, inputs=question, outputs=answer)
    question.submit(ask_ai, inputs=question, outputs=answer)


if __name__ == "__main__":
    app.launch()
