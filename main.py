import os
from PyPDF2 import PdfReader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA


# =========================
# 1. PDF Parsing
# =========================
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


# =========================
# 2. Main
# =========================
if __name__ == "__main__":
    PDF_PATH = "Input Docs/1003.pdf"
    FAISS_DIR = "faiss_index"

    print("📄 Loading PDF...")
    raw_text = load_pdf(PDF_PATH)

    # =========================
    # 3. Text Chunking
    # =========================
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    documents = splitter.create_documents([raw_text])

    # =========================
    # 4. Embeddings
    # =========================
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # =========================
    # 5. FAISS (persisted)
    # =========================
    if os.path.exists(FAISS_DIR):
        print("📦 Loading existing FAISS index...")
        vectorstore = FAISS.load_local(
            FAISS_DIR, embeddings, allow_dangerous_deserialization=True
        )
    else:
        print("📦 Creating FAISS index...")
        vectorstore = FAISS.from_documents(documents, embeddings)
        vectorstore.save_local(FAISS_DIR)

    # =========================
    # 6. Gemini LLM
    # =========================
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-pro-preview",
        temperature=0.5,
    )

    # =========================
    # 7. RAG Chain
    # =========================
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )

    print("\n✅ System Ready (LangChain + Gemini)\n")

    while True:
        query = input("Ask a question (or type 'exit'): ")
        if query.lower() == "exit":
            break

        result = qa_chain.invoke({"query": query})

        print("\nAnswer:")
        print(result["result"])

        print("\nSources:")
        for doc in result["source_documents"]:
            print("-", doc.page_content[:120], "...")
