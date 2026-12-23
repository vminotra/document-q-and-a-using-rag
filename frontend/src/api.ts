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