import { useState } from 'react'
import DocumentList from './DocumentList'
import UploadForm from './UploadForm'

type Props = { collection: string; onAddCollection: (name: string) => void }

function DocumentsPage({ collection, onAddCollection }: Props) {
  const [version, setVersion] = useState(0)

  function createCollection(form: HTMLFormElement) {
    onAddCollection(String(new FormData(form).get('name')))
    form.reset()
  }

  return (
    <>
      <form onSubmit={(e) => { e.preventDefault(); createCollection(e.currentTarget) }}>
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

      {collection && (
        <div key={collection}>
          <UploadForm collection={collection} onUploaded={() => setVersion((v) => v + 1)} />
          <DocumentList key={version} collection={collection} />
        </div>
      )}
    </>
  )
}

export default DocumentsPage