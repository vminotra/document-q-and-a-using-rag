import { useEffect, useState } from 'react'
import { getCollections } from './api'
import AskForm from './AskForm'
import DocumentList from './DocumentList'
import UploadForm from './UploadForm'

function App() {
  const [collections, setCollections] = useState<string[]>([])
  const [selected, setSelected] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [version, setVersion] = useState(0)

  useEffect(() => {
    getCollections()
      .then((names) => {
        setCollections(names)
        setSelected(names[0] ?? '')
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <p>Loading collections...</p>
  if (error) return <p role="alert">{error}</p>
  if (collections.length === 0) return <p>No collections yet.</p>

  return (
    <main>
      <h1>Document Q&A</h1>
      <label>
        Collection{' '}
        <select value={selected} onChange={(e) => setSelected(e.target.value)}>
          {collections.map((name) => (
            <option key={name} value={name}>{name}</option>
          ))}
        </select>
      </label>
      <div key={selected}>
        <AskForm collection={selected} />
        <UploadForm collection={selected} onUploaded={() => setVersion((v) => v + 1)} />
        <DocumentList key={version} collection={selected} />
      </div>

    </main>
  )
}

export default App