-- ============================================================
--  DocScanner — PostgreSQL Schema
-- ============================================================

CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- ── Documents ────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS documents (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    filename    TEXT        NOT NULL,
    file_size   INTEGER,                        -- bytes
    mime_type   TEXT,
    category    TEXT        NOT NULL DEFAULT 'uncategorized',
    confidence  FLOAT,                          -- OCR confidence 0–100
    page_count  INTEGER     NOT NULL DEFAULT 1,
    language    TEXT        NOT NULL DEFAULT 'eng',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Extracted Text  (one row per page) ──────────────────────
CREATE TABLE IF NOT EXISTS extracted_text (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_num    INTEGER     NOT NULL DEFAULT 1,
    raw_text    TEXT,
    word_count  INTEGER,
    char_count  INTEGER,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Auto-extracted Key-Value Metadata ───────────────────────
CREATE TABLE IF NOT EXISTS document_metadata (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    key         TEXT        NOT NULL,   -- e.g. 'email', 'date', 'amount'
    value       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Classification Rules (editable at runtime) ──────────────
CREATE TABLE IF NOT EXISTS classification_rules (
    id          SERIAL      PRIMARY KEY,
    category    TEXT        NOT NULL UNIQUE,
    pattern     TEXT        NOT NULL,           -- regex
    priority    INTEGER     NOT NULL DEFAULT 0,
    is_active   BOOLEAN     NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Search History ───────────────────────────────────────────
CREATE TABLE IF NOT EXISTS search_log (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    query       TEXT        NOT NULL,
    result_count INTEGER,
    searched_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Indexes ──────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_doc_category   ON documents(category);
CREATE INDEX IF NOT EXISTS idx_doc_created    ON documents(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_doc_language   ON documents(language);

CREATE INDEX IF NOT EXISTS idx_text_doc       ON extracted_text(document_id);
CREATE INDEX IF NOT EXISTS idx_text_page      ON extracted_text(document_id, page_num);
-- Full-text trigram index for fuzzy search
CREATE INDEX IF NOT EXISTS idx_text_trgm      ON extracted_text USING gin(raw_text gin_trgm_ops);
-- Full-text search vector index
CREATE INDEX IF NOT EXISTS idx_text_fts       ON extracted_text
    USING gin(to_tsvector('english', coalesce(raw_text, '')));

CREATE INDEX IF NOT EXISTS idx_meta_doc       ON document_metadata(document_id);
CREATE INDEX IF NOT EXISTS idx_meta_key       ON document_metadata(key);

-- ── Seed Classification Rules ────────────────────────────────
INSERT INTO classification_rules (category, pattern, priority) VALUES
  ('invoice',     '\b(invoice|bill|payment due|amount due|total due)\b',   10),
  ('receipt',     '\b(receipt|thank you for your purchase|subtotal)\b',     9),
  ('contract',    '\b(agreement|contract|terms and conditions|whereas)\b',  8),
  ('id_document', '\b(passport|driver.?s? licen[cs]e|national id)\b',       8),
  ('resume',      '\b(curriculum vitae|resume|work experience|skills)\b',   7),
  ('letter',      '\b(dear |sincerely|yours truly|best regards)\b',         6),
  ('report',      '\b(executive summary|findings|recommendations)\b',       6),
  ('form',        '\b(please fill|form no|application form)\b',             5),
  ('medical',     '\b(patient|diagnosis|prescription|physician)\b',         9),
  ('legal',       '\b(plaintiff|defendant|court|jurisdiction)\b',           9)
ON CONFLICT (category) DO NOTHING;

-- ── Utility Views ─────────────────────────────────────────────

CREATE OR REPLACE VIEW v_document_summary AS
SELECT
    d.id,
    d.filename,
    d.category,
    d.confidence,
    d.page_count,
    d.language,
    d.created_at,
    et.word_count,
    LEFT(et.raw_text, 300) AS preview
FROM documents d
LEFT JOIN extracted_text et
    ON et.document_id = d.id AND et.page_num = 1;

CREATE OR REPLACE VIEW v_category_stats AS
SELECT
    category,
    COUNT(*)                      AS document_count,
    ROUND(AVG(confidence)::numeric, 1) AS avg_confidence,
    SUM(page_count)               AS total_pages,
    MIN(created_at)               AS first_seen,
    MAX(created_at)               AS last_seen
FROM documents
GROUP BY category
ORDER BY document_count DESC;

-- ── Auto-update updated_at ───────────────────────────────────
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN NEW.updated_at = NOW(); RETURN NEW; END;
$$;

DROP TRIGGER IF EXISTS trg_doc_updated_at ON documents;
CREATE TRIGGER trg_doc_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();