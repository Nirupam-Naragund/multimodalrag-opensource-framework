import fitz  # PyMuPDF
from langchain_core.documents import Document
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import numpy as np
from groq import Groq
from sklearn.metrics.pairwise import cosine_similarity
import os
import base64
import io
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# SETUP GROQ CLIENT (FREE API - MUCH FASTER THAN OPENAI)
# ============================================================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

groq_client = Groq(api_key=GROQ_API_KEY)

# Available Groq models (free & fast):
# - mixtral-8x7b-32768 (fast, good quality)
# - llama2-70b-4096 (good reasoning)
# - gemma-7b-it (small, fast)

GROQ_MODEL = "llama-3.1-8b-instant"

# ============================================================================
# INITIALIZE CLIP MODEL FOR UNIFIED EMBEDDINGS
# ============================================================================
print("Loading CLIP model for embeddings...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()
print("✓ CLIP model loaded")


# ============================================================================
# EMBEDDING FUNCTIONS
# ============================================================================
def embed_image(image_data):
    """Embed image using CLIP"""
    if isinstance(image_data, str):  # If path
        image = Image.open(image_data).convert("RGB")
    else:  # If PIL Image
        image = image_data
    
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().numpy()

    
def embed_text(text):
    """Embed text using CLIP"""
    inputs = clip_processor(
        text=text, 
        return_tensors="pt", 
        padding=True,
        truncation=True,
        max_length=77
    )
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().numpy()


# ============================================================================
# PDF PROCESSING
# ============================================================================
def process_pdf(pdf_path):
    """Process PDF and extract text + images with CLIP embeddings"""
    
    doc = fitz.open(pdf_path)
    all_docs = []
    all_embeddings = []
    image_data_store = {}
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    
    print(f"\nProcessing PDF: {pdf_path}")
    
    for page_num, page in enumerate(doc):
        # ====== PROCESS TEXT ======
        text = page.get_text()
        if text.strip():
            temp_doc = Document(
                page_content=text,
                metadata={"page": page_num, "type": "text"}
            )
            text_chunks = splitter.split_documents([temp_doc])
            
            for chunk in text_chunks:
                embedding = embed_text(chunk.page_content)
                all_embeddings.append(embedding)
                all_docs.append(chunk)
        
        # ====== PROCESS IMAGES ======
        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                image_id = f"page_{page_num}_img_{img_index}"
                
                # Store as base64 (for future multimodal LLM support)
                buffered = io.BytesIO()
                pil_image.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode()
                image_data_store[image_id] = img_base64
                
                # Embed image using CLIP
                embedding = embed_image(pil_image)
                all_embeddings.append(embedding)
                
                image_doc = Document(
                    page_content=f"[Image: {image_id}]",
                    metadata={"page": page_num, "type": "image", "image_id": image_id}
                )
                all_docs.append(image_doc)
                print(f"  ✓ Extracted image from page {page_num}")
                
            except Exception as e:
                print(f"  ✗ Error processing image {img_index} on page {page_num}: {e}")
                continue
    
    doc.close()
    print(f"✓ Processed {len(all_docs)} documents (text + images)")
    
    return all_docs, np.array(all_embeddings), image_data_store


# ============================================================================
# CREATE VECTOR STORE
# ============================================================================
def create_vector_store(docs, embeddings):
    """Create FAISS vector store from documents and embeddings"""
    vector_store = FAISS.from_embeddings(
        text_embeddings=[(doc.page_content, emb) for doc, emb in zip(docs, embeddings)],
        embedding=None,
        metadatas=[doc.metadata for doc in docs]
    )
    print(f"✓ Created FAISS vector store with {len(docs)} documents")
    return vector_store


# ============================================================================
# RETRIEVAL
# ============================================================================
def retrieve_multimodal(query, vector_store, k=5):
    """Retrieve relevant documents using CLIP embeddings"""
    query_embedding = embed_text(query)
    results = vector_store.similarity_search_by_vector(
        embedding=query_embedding,
        k=k
    )
    return results


# ============================================================================
# GROQ LLM INFERENCE (NO MULTIMODAL YET - TEXT ONLY)
# ============================================================================
def call_groq_llm(query, retrieved_docs):
    """Call Groq LLaMA model with retrieved context"""
    
    # Separate text and image documents
    text_docs = [doc for doc in retrieved_docs if doc.metadata.get("type") == "text"]
    image_docs = [doc for doc in retrieved_docs if doc.metadata.get("type") == "image"]
    
    # Build context string
    context = ""
    
    if text_docs:
        context += "TEXT CONTEXT:\n"
        for doc in text_docs:
            context += f"[Page {doc.metadata['page']}]: {doc.page_content}\n\n"
    
    if image_docs:
        context += "IMAGES:\n"
        for doc in image_docs:
            context += f"[Image on page {doc.metadata['page']}]\n"
    
    # Build prompt
    system_prompt = """You are a helpful AI assistant that answers questions based on 
provided documents. You have access to both text and image information. 
Be concise, accurate, and cite the page numbers when relevant."""
    
    user_message = f"""Answer the following question based on the provided context:

QUESTION: {query}

{context}

ANSWER:"""
    
    # Call Groq API
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=0.7,
        max_tokens=1024,
        top_p=1
    )
    
    return response.choices[0].message.content


# ============================================================================
# MAIN RAG PIPELINE
# ============================================================================
def multimodal_rag_pipeline(query, vector_store, image_data_store=None):
    """Main RAG pipeline"""
    
    print(f"\n{'='*70}")
    print(f"QUERY: {query}")
    print(f"{'='*70}")
    
    # Retrieve relevant documents
    retrieved_docs = retrieve_multimodal(query, vector_store, k=5)
    
    # Print what was retrieved
    print(f"\nRetrieved {len(retrieved_docs)} relevant documents:")
    for i, doc in enumerate(retrieved_docs, 1):
        doc_type = doc.metadata.get("type", "unknown")
        page = doc.metadata.get("page", "?")
        similarity_info = f" (similarity: {doc.metadata.get('similarity', 'N/A')})"
        
        if doc_type == "text":
            preview = doc.page_content[:80] + "..." if len(doc.page_content) > 80 else doc.page_content
            print(f"  {i}. TEXT from page {page}: {preview}{similarity_info}")
        else:
            print(f"  {i}. IMAGE from page {page}{similarity_info}")
    
    # Call Groq LLM with context
    print("\n🔄 Calling Groq LLaMA model...")
    answer = call_groq_llm(query, retrieved_docs)
    
    print(f"\n📝 ANSWER:")
    print("-" * 70)
    print(answer)
    print("-" * 70)
    
    return answer


# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    # Process PDF
    pdf_path = "./multimodal_sample.pdf"  # Change to your PDF path
    
    if not os.path.exists(pdf_path):
        print(f"❌ PDF not found: {pdf_path}")
        print("Please provide a valid PDF file path")
        exit(1)
    
    # Process PDF and create vector store
    docs, embeddings, image_store = process_pdf(pdf_path)
    vector_store = create_vector_store(docs, embeddings)
    
    # Example queries
    queries = [
        "What does the chart on page 1 show about revenue trends?",
        "Summarize the main findings from the document",
        "What visual elements are present in the document?"
    ]
    
    # Run RAG pipeline for each query
    for query in queries:
        multimodal_rag_pipeline(query, vector_store, image_store)
        print("\n")
