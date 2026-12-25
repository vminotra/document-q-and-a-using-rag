import { useEffect, useState } from 'react'
import { deleteDocument, getDocuments, type DocumentSummary } from './api'

function DocumentList({ collection }: { collection: string }) {
  const [documents, setDocuments] = useState<DocumentSummary[]>([])
  const [error, setError] = useState('')
  const [selectedId, setSelectedId] = useState('')

  useEffect(() => {
    getDocuments(collection)
      .then(setDocuments)
      .catch((err: Error) => setError(err.message))
  }, [collection])

async function removeSelected() {
    if (!window.confirm(`Delete "${selectedId}"? This can't be undone.`)) return
    setError('')
    try {
      await deleteDocument(collection, selectedId)
      setDocuments((current) => current.filter((d) => d.document_id !== selectedId))
      setSelectedId('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong')
    }
} 

  return (
    <section>
      <h2>Documents</h2>
      {error && <p role="alert">{error}</p>}
            <ul style={{ listStyle: 'none', padding: 0 }}>
        {documents.map((doc) => (
          <li key={doc.document_id}>
            <label>
              <input
                type="radio"
                name="document"
                checked={selectedId === doc.document_id}
                onChange={() => setSelectedId(doc.document_id)}
              />{' '}
              {doc.document_id} ({doc.document_name}, {doc.chunk_count} chunks)
            </label>
          </li>
        ))}
      </ul>
      <button type="button" onClick={removeSelected} disabled={!selectedId} className="danger">
        Delete selected document
      </button>
    </section>
  )
}

export default DocumentList