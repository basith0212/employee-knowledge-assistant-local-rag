-- 1. Flagged documents have NO chunks, so they cannot be searched.
--    Expected: every 'Pending Review' document shows 0 chunks
--    (legacy documents from Phase 2 are the exception: they keep their old chunks
--    but are not retrievable because their status is not 'Approved').
SELECT d.id, d.document_name, d.department, d.status, COUNT(c.id) AS chunks
FROM documents d
LEFT JOIN document_chunks c ON c.document_id = d.id
GROUP BY d.id
ORDER BY d.id;

-- 2. What the retrieval filter lets an HR user see (same WHERE as the app).
SELECT d.document_name, d.department, d.status, COUNT(*) AS chunks
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE d.status = 'Approved'
  AND d.department = ANY(ARRAY['HR', 'General'])
GROUP BY d.id
ORDER BY d.document_name;

-- 3. The same for an Employee. Expected: only General documents.
SELECT d.document_name, d.department, d.status, COUNT(*) AS chunks
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE d.status = 'Approved'
  AND d.department = ANY(ARRAY['General'])
GROUP BY d.id
ORDER BY d.document_name;

-- 4. The database itself rejects invalid values (CHECK constraints).
--    Both statements are EXPECTED TO FAIL with a "violates check constraint" error.
INSERT INTO documents (document_name, department, uploaded_by)
VALUES ('bad_department.txt', 'Finance', 'tester');

INSERT INTO documents (document_name, department, uploaded_by, status)
VALUES ('bad_status.txt', 'HR', 'tester', 'Aproved');

-- 5. No chunk may exist without a document. Expected: 0
SELECT COUNT(*) FROM document_chunks WHERE document_id IS NULL;