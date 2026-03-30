import os
import whisper
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.schema import Document

# 1. Setup Environment
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("Please set OPENAI_API_KEY in your .env file")

def run_rag_pipeline(pdf_path, audio_path):
    print("--- Phase 1: Loading & Processing Data ---")
    
    # Extract PDF Text
    loader = PyPDFLoader(pdf_path)
    pdf_docs = loader.load()
    print(f"Extracted {len(pdf_docs)} pages from PDF.")

    # Transcribe Audio using Whisper
    print("Transcribing audio (this may take a minute)...")
    model = whisper.load_model("base") # Use "small" or "medium" for better accuracy
    audio_result = model.transcribe(audio_path)
    audio_document = Document(
        page_content=audio_result["text"], 
        metadata={"source": "lecture_audio"}
    )
    
    all_docs = pdf_docs + [audio_document]

    print("--- Phase 2: Chunking Text ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(all_docs)
    print(f"Created {len(chunks)} semantically meaningful chunks.")

    print("--- Phase 3: Embedding & Storing in Vector DB ---")
    # This creates a local folder called 'chroma_db' to store your data
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(),
        persist_directory="./chroma_db"
    )

    print("--- Phase 4: Retrieval & Generation ---")
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(search_kwargs={"k": 3})
    )

    # Test Questions
    questions = [
        "What are the production 'Do's' for RAG?",
        "What is the difference between standard retrieval and the ColPali approach?",
        "Why is hybrid search better than vector-only search?"
    ]

    print("\n--- Testing & Results ---")
    with open("output_log.txt", "w") as log_file:
        for q in questions:
            print(f"\nQuestion: {q}")
            answer = qa_chain.invoke(q)["result"]
            print(f"Answer: {answer}")
            
            # Save to log for deliverable
            log_file.write(f"Question: {q}\nAnswer: {answer}\n\n")

if __name__ == "__main__":
    # Ensure these files are in your folder!
    PDF_FILE = "Databases for GenAI.pdf" 
    AUDIO_FILE = "2 part Databases for GenAI.mp4" 
    
    run_rag_pipeline(PDF_FILE, AUDIO_FILE)