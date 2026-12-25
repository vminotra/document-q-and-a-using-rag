import AskForm from './AskForm'

function AskPage({ collection }: { collection: string }) {
  if (!collection) return <p>No collections yet. Create one on the Documents page.</p>
  return <AskForm key={collection} collection={collection} />
}

export default AskPage