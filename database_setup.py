import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables from our .env file
load_dotenv()

# Mac Homebrew defaults to using your computer username (e.g., 'thor') with no password
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost:5432/postgres")

def initialize_database():
    """
    Connects to local PostgreSQL, enables the pgvector extension,
    and sets up our database schema to support hybrid search.
    """
    print("[Database] Connecting to PostgreSQL...")
    try:
        conn = psycopg2.connect(DATABASE_URL)
        conn.autocommit = True
        cur = conn.cursor()
    except Exception as e:
        print(f"[Database Error] Connection failed! \nDetails: {e}")
        print("\n👉 Check that your postgres background service is running: 'brew services start postgresql@14'")
        return

    try:
        # Step 1: Enable the pgvector extension inside the database
        print("[Database] Enabling the pgvector extension...")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # Step 2: Create our document chunks table
        print("[Database] Structuring the 'document_chunks' table...")
        create_table_query = """
        CREATE TABLE IF NOT EXISTS document_chunks (
            id SERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            source_file VARCHAR(255) NOT NULL,
            embedding vector(1536), -- Designed for 1536-dimensional OpenAI embeddings
            ts_content tsvector     -- Handles high-performance keyword indexing
        );
        """
        cur.execute(create_table_query)

        # Step 3: Setup automatic updates for keyword search
        print("[Database] Creating automated trigger for keyword index indexing...")
        trigger_query = """
        CREATE OR REPLACE FUNCTION document_chunks_tsvector_trigger() 
        RETURNS trigger AS $$
        BEGIN
            new.ts_content := to_tsvector('english', new.content);
            RETURN new;
        END
        $$ LANGUAGE plpgsql;
        
        DROP TRIGGER IF EXISTS tsvectorupdate ON document_chunks;
        CREATE TRIGGER tsvectorupdate BEFORE INSERT OR UPDATE
        ON document_chunks FOR EACH ROW EXECUTE FUNCTION document_chunks_tsvector_trigger();
        """
        cur.execute(trigger_query)

        # Step 4: Add indexes for super-fast production retrieval
        print("[Database] Creating high-performance vector and text indexes...")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_vector ON document_chunks USING hnsw (embedding vector_cosine_ops);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_tsvector ON document_chunks USING gin(ts_content);")

        print("[Database] Done! Database is initialized and ready.")

    except Exception as e:
        print(f"[Database Error] Failed to structure tables: {e}")
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    initialize_database()