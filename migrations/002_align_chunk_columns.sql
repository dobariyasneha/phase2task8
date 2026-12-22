-- Rename columns to the names used in the project, and add a metadata column.
ALTER TABLE document_chunks RENAME COLUMN id TO chunk_id;
ALTER TABLE document_chunks RENAME COLUMN source TO source_url;

-- Anything else from chunks.json (extra fields, embedding model name) goes here.
ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS document_chunks_source_url_idx
    ON document_chunks (source_url);
