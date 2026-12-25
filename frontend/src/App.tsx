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
  
  function addCollection(form: HTMLFormElement) {
    const name = String(new FormData(form).get('name'))
    setCollections((current) => (current.includes(name) ? current : [...current, name]))
    setSelected(name)
    form.reset()
  }

  if (loading) return <p>Loading collections...</p>
  if (error) return <p role="alert">{error}</p>

  return (
    <main>
      <h1>Document Q&A. Woohoo!!</h1>
      <label>
        Collection{' '}
        <select value={selected} onChange={(e) => setSelected(e.target.value)}>
          {collections.map((name) => (
            <option key={name} value={name}>{name}</option>
          ))}
        </select>
      </label>
      <form onSubmit={(e) => { e.preventDefault(); addCollection(e.currentTarget) }}>
        <input
          name="name"
          aria-label="New collection name"
          placeholder="New collection name"
          pattern="[a-zA-Z0-9][a-zA-Z0-9._\-]+[a-zA-Z0-9]"
          title="At least 3 characters: letters, numbers, dots, underscores or hyphens. Start and end with a letter or number."
          required
        />{' '}
        <button type="submit">New collection</button>
      </form>

      {selected && <div key={selected}>
        <AskForm collection={selected} />
        <UploadForm collection={selected} onUploaded={() => setVersion((v) => v + 1)} />
        <DocumentList key={version} collection={selected} />
      </div>}
      
    </main>
  )
}

export default App