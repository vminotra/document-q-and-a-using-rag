import { useState } from 'react'
import { getDocuments, uploadDocument } from './api'

type Props = { collection: string; onUploaded: () => void }

function UploadForm({ collection, onUploaded }: Props) {
  const [uploading, setUploading] = useState(false)
  const [message, setMessage] = useState('')

  async function upload(form: HTMLFormElement) {
    const data = new FormData(form)
    const file = data.get('file') as File
    const documentId = file.name.replace(/\.pdf$/i, '')
    data.set('document_id', documentId)
    data.set('collection_name', collection)

    setUploading(true)
    setMessage('')
    try {
      const existing = await getDocuments(collection)
      if (
        existing.some((d) => d.document_id === documentId) &&
        !window.confirm(`"${documentId}" already exists. Replace it?`)
      ) {
        return
      }
      await uploadDocument(data)
      setMessage(`Uploaded ${file.name}`)
      form.reset()
      onUploaded()
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setUploading(false)
    }
  }

  return (
    <section>
      <h2>Upload a PDF</h2>
      <form onSubmit={(e) => { e.preventDefault(); upload(e.currentTarget) }}>
        <input type="file" name="file" accept=".pdf" aria-label="PDF file" required />{' '}
        <select name="strategy" aria-label="Chunking strategy">
          <option value="fixed_token">Fixed token</option>
          <option value="sentence">Sentence</option>
        </select>{' '}
        <button type="submit" disabled={uploading}>
          {uploading ? 'Uploading...' : 'Upload'}
        </button>
      </form>
      {message && <p role="status">{message}</p>}
    </section>
  )
}

export default UploadForm