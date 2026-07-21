import os
import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Setup OpenAI Client
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost:5432/postgres")

def get_embedding(text: str, model="text-embedding-3-small"):
    """
    Generates a 1536-dimensional vector embedding for a given text chunk using OpenAI.
    """
    text = text.replace("\n", " ")
    response = openai_client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def ingest_document(content: str, source_name: str):
    """
    Splits text into chunks, generates vector embeddings, and saves them
    into our PostgreSQL database.
    """
    # Quick chunker: Splits by paragraphs (or feel free to use LangChain's RecursiveCharacterTextSplitter later)
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
    
    print(f"[Ingestion] Processing {len(paragraphs)} chunks from '{source_name}'...")
    
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()
    
    for chunk in paragraphs:
        # Generate embedding vector
        embedding = get_embedding(chunk)
        
        # Insert chunk data, embedding vector, and let PostgreSQL trigger build the tsvector
        insert_query = """
        INSERT INTO document_chunks (content, source_file, embedding)
        VALUES (%s, %s, %s);
        """
        cur.execute(insert_query, (chunk, source_name, embedding))
        
    conn.commit()
    cur.close()
    conn.close()
    print("[Ingestion] Completed successfully!")

def hybrid_search(query: str, limit: int = 3):
    """
    Performs a high-performance hybrid search inside PostgreSQL.
    Combines:
      1. Semantic Vector Similarity (Cosine distance)
      2. Keyword Full-Text Search (BM25-style Match)
    Using Reciprocal Rank Fusion (RRF) to merge and rank results.
    """
    query_vector = get_embedding(query)
    
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()
    
    # Reciprocal Rank Fusion (RRF) SQL Query
    # Merges vector search rank with keyword search rank for robust production retrieval
    rrf_query = """
    WITH vector_search AS (
        SELECT id, content, source_file,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) as rank
        FROM document_chunks
        LIMIT 50
    ),
    text_search AS (
        SELECT id, content, source_file,
               ROW_NUMBER() OVER (ORDER BY ts_rank_cd(ts_content, plainto_tsquery('english', %s)) DESC) as rank
        FROM document_chunks
        WHERE ts_content @@ plainto_tsquery('english', %s)
        LIMIT 50
    )
    SELECT 
        COALESCE(v.id, t.id) AS id,
        COALESCE(v.content, t.content) AS content,
        COALESCE(v.source_file, t.source_file) AS source_file,
        (1.0 / (60 + COALESCE(v.rank, 100))) + (1.0 / (60 + COALESCE(t.rank, 100))) AS rrf_score
    FROM vector_search v
    FULL OUTER JOIN text_search t ON v.id = t.id
    ORDER BY rrf_score DESC
    LIMIT %s;
    """
    
    cur.execute(rrf_query, (query_vector, query, query, limit))
    results = cur.fetchall()
    
    cur.close()
    conn.close()
    return results

if __name__ == "__main__":
    # Feel free to run this file directly to test the ingestion flow manually once OpenAI key is in!
    print("RAG Pipeline backend structured.")
    