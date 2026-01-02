# PDF RAG

A Retrieval-Augmented Generation (RAG) system for querying PDF documents using LangChain, FAISS vector database, and Google's Gemini LLM.

## Features

- **PDF Parsing**: Extracts text from PDF files using PyPDF2
- **Text Chunking**: Splits documents into manageable chunks with overlap for better context retention
- **Embeddings**: Uses HuggingFace sentence transformers for generating vector embeddings
- **Vector Storage**: Persists FAISS index for efficient similarity search
- **LLM Integration**: Leverages Google Gemini for generating responses
- **Interactive Querying**: Command-line interface for asking questions and getting answers with source references

## Requirements

- Python 3.7+
- Google Gemini API key (set as environment variable `GOOGLE_API_KEY`)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Ashutoshpanchal/pdf_rag.git
   cd pdf_rag
   ```

2. Install dependencies:
   ```bash
   pip install PyPDF2 langchain langchain-community langchain-google-genai
   ```

3. Set up your Google Gemini API key:
   ```bash
   export GOOGLE_API_KEY="your_api_key_here"
   ```

## Usage

1. Place your PDF files in the `Input Docs/` directory.

2. Run the main script:
   ```bash
   python main.py
   ```

3. The system will:
   - Load the PDF specified in the script (currently `Input Docs/1003.pdf`)
   - Create or load the FAISS vector index
   - Enter an interactive prompt

4. Ask questions in natural language. Type 'exit' to quit.

Example interaction:
```
Ask a question (or type 'exit'): What is the main topic of the document?

Answer:
[The generated answer from Gemini]

Sources:
- [Snippet from relevant document chunk]...
```

## How It Works

1. **PDF Loading**: Extracts text from all pages of the specified PDF
2. **Text Splitting**: Breaks the text into 500-character chunks with 100-character overlap
3. **Embedding Creation**: Converts text chunks into vector embeddings using a pre-trained model
4. **Vector Storage**: Stores embeddings in FAISS for fast similarity search
5. **Retrieval**: Finds the top 3 most relevant document chunks for a given query
6. **Generation**: Uses Gemini LLM to generate a coherent answer based on the retrieved context

## Configuration

- **PDF Path**: Modify `PDF_PATH` in `main.py` to change the input PDF
- **Chunk Size**: Adjust `chunk_size` and `chunk_overlap` in the text splitter
- **Model**: Change the embedding model or LLM in the respective sections
- **Search Parameters**: Modify `k` in the retriever for more/less source documents

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License.
