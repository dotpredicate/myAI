-- Drops the semantic search index: document chunks, documents and the
-- per-repository indexing switch. Files on disk are not touched.

DROP TABLE IF EXISTS document_chunks;
DROP TABLE IF EXISTS documents;
ALTER TABLE repositories DROP COLUMN index_enabled;
