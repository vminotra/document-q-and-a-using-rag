import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router'
import { getCollections } from './api'
import AskPage from './AskPage'
import DocumentsPage from './DocumentsPage'

function App() {
  const [collections, setCollections] = useState<string[]>([])
  const [selected, setSelected] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    getCollections()
      .then((names) => {
        setCollections(names)
        setSelected(names[0] ?? '')
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  function addCollection(name: string) {
    setCollections((current) => (current.includes(name) ? current : [...current, name]))
    setSelected(name)
  }

  if (loading) return <p>Loading collections...</p>
  if (error) return <p role="alert">{error}</p>

  return (
    <BrowserRouter>
      <main>
        <h1>Document Q&A</h1>
        <nav>
          <NavLink to="/">Ask</NavLink> | <NavLink to="/documents">Documents</NavLink>
        </nav>

        {collections.length > 0 && (
          <p>
            <label>
              Collection{' '}
              <select value={selected} onChange={(e) => setSelected(e.target.value)}>
                {collections.map((name) => (
                  <option key={name} value={name}>{name}</option>
                ))}
              </select>
            </label>
          </p>
        )}

        <Routes>
          <Route path="/" element={<AskPage collection={selected} />} />
          <Route
            path="/documents"
            element={<DocumentsPage collection={selected} onAddCollection={addCollection} />}
          />
        </Routes>
      </main>
    </BrowserRouter>
  )
}

export default App