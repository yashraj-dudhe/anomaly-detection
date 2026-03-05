import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load environment variables (for GROQ_API_KEY)
dotenv_path_top = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(dotenv_path=dotenv_path_top, override=True)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents") # Folder containing operational documents
DB_FAISS_PATH = os.path.join(BASE_DIR, "vectorstores", "db_faiss")

def create_vector_db():
    """
    Loads documents, creates embeddings and stores them in a FAISS vector database.
    """
    # Create the documents directory if it doesn't exist
    if not os.path.exists(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR)
        print(f"Created '{DOCUMENTS_DIR}' directory. Please add your PDF operational documents and fault knowledge here.")
        return

    # Load all PDFs from the documents directory
    loader = DirectoryLoader(DOCUMENTS_DIR, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    if not documents:
        print(f"No documents found in the '{DOCUMENTS_DIR}' directory.")
        return

    # Split documents into parts
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)

    # Convert text to embeddings using Hugging Face models
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Store the embeddings in a FAISS vector database locally
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print("Vector database created successfully.")

_cached_retriever = None
_cached_llm = None

def get_rag_chain():
    """
    Sets up the RAG chain components using the local FAISS database and the Groq LLM API.
    """
    global _cached_retriever, _cached_llm

    # Use cached components if they already exist
    if _cached_retriever is not None and _cached_llm is not None:
        return _cached_retriever, _cached_llm

    print("    [⚙️] Initializing RAG Pipeline and Loading Models into memory (First run only)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Load the vector database
    if not os.path.exists(DB_FAISS_PATH):
        print("Vector database not found. Creating a new one...")
        create_vector_db()
        if not os.path.exists(DB_FAISS_PATH):
            print("Failed to load or create vector database. Please ensure documents are available.")
            return None, None

    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # Configure retriever
    # Search for top 3 most relevant context chunks
    _cached_retriever = db.as_retriever(search_kwargs={"k": 3})

    # Setup the ChatGroq model
    _cached_llm = ChatGroq(temperature=0.2, model_name="llama-3.3-70b-versatile")

    return _cached_retriever, _cached_llm

def explain_anomaly(anomaly_context):
    """
    Generates an explanation and corrective actions for an anomaly using RAG.
    
    Args:
        anomaly_context (dict or str): Context retrieved from the knowledge graph.
    Returns:
        dict: The response from the LLM or an error dictionary.
    """
    # Force load from .env file explicitly, using abspath to be safe and override=True
    dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    load_dotenv(dotenv_path=dotenv_path, override=True)
    
    if not os.environ.get("GROQ_API_KEY"):
         return {"error": f"GROQ_API_KEY not found in environment variables. Path checked: {dotenv_path}"}

    retriever, llm = get_rag_chain()
    if not retriever or not llm:
         return {"error": "RAG components could not be initialized."}

    # Format the knowledge graph context payload into a string
    if isinstance(anomaly_context, dict):
        query = "\n".join([f"{key.capitalize()}: {value}" for key, value in anomaly_context.items()])
    else:
        query = str(anomaly_context)

    # Perform the RAG query manually
    docs = retriever.invoke(query)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
    You are an expert satellite operations engineer. Use the following operational documents and fault knowledge to provide an explanation and recommended corrective actions for the detected hardware anomaly.

    Context regarding fault knowledge:
    {context_text}

    Anomaly Details from Knowledge Graph:
    {query}

    Provide a structured response containing:
    1. Explanation of the anomaly based on the context.
    2. Potential impact on the subsystem.
    3. Recommended corrective actions based on operational guidelines.
    
    Answer:
    """

    # Get the response from the LLM
    response = llm.invoke(prompt)
    
    # Return a structured format similar to previous chain outputs
    return {"result": response.content, "source_documents": docs}

if __name__ == "__main__":
    # When running directly, just try to build the vector database
    print("Initializing RAG Module...")
    create_vector_db()
