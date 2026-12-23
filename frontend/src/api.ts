export async function getCollections(): Promise<string[]> {
  const response = await fetch('/api/ingestion/collections')

  if (!response.ok) {
    throw new Error(`Could not load collections (${response.status})`)
  }

  const data: { collections: string[] } = await response.json()
  return data.collections
}

export type Source = {
  document_id: string | null
  document_name: string | null
  page_number: number | null
  chunk_id: string | null
  passages: string[]
}

export type QAResponse = {
  question: string
  answer: string
  sources: Source[]
}

export async function askQuestion(collection: string, question: string): Promise<QAResponse> {
  const response = await fetch('/api/qa/qa', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ collection_name: collection, question }),
  })

  if (!response.ok) {
    throw new Error(`Could not get an answer (${response.status})`)
  }

  return response.json()
}

export type DocumentSummary = {
  document_id: string
  document_name: string
  chunk_count: number
}

export async function getDocuments(collection: string): Promise<DocumentSummary[]> {
  const params = new URLSearchParams({ collection_name: collection })
  const response = await fetch(`/api/ingestion/documents?${params}`)

  // A new collection doesn't exist until its first upload
  if (response.status === 404) return []

  if (!response.ok) {
    throw new Error(`Could not load documents (${response.status})`)
  }
  return response.json()
}

export async function deleteDocument(collection: string, documentId: string): Promise<void> {
  const params = new URLSearchParams({ collection_name: collection })
  const response = await fetch(
    `/api/ingestion/documents/${encodeURIComponent(documentId)}?${params}`,
    { method: 'DELETE' },
  )

  if (!response.ok) {
    throw new Error(`Could not delete the document (${response.status})`)
  }
}

export async function uploadDocument(form: FormData): Promise<void> {
  // Don't set Content-Type: the browser adds it for file uploads
  const response = await fetch('/api/ingestion/documents/ingest', {
    method: 'POST',
    body: form,
  })

  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(
      typeof body?.detail === 'string' ? body.detail : `Upload failed (${response.status})`,
    )
  }
}