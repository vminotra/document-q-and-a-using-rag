import { useState } from 'react'
import { askQuestion, type QAResponse } from './api'

function AskForm({ collection }: { collection: string }) {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<QAResponse | null>(null)
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState('')

  async function ask() {
    setAsking(true)
    setError('')
    setResult(null)
    try {
      setResult(await askQuestion(collection, question))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setAsking(false)
    }
  }

  return (
    <section>
      <form onSubmit={(e) => { e.preventDefault(); ask() }}>
        <textarea
          aria-label="Question"
          placeholder="Ask a question about your documents..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={2000}
          rows={3}
          cols={60}
        />
        <br />
        <button type="submit" disabled={asking || !question.trim()}>
          {asking ? 'Thinking...' : 'Ask'}
        </button>
      </form>

      {error && <p role="alert">{error}</p>}

      {result && (
        <>
          <h2>Answer</h2>
          <p className="answer">{result.answer}</p>
          {/* <p style={{ whiteSpace: 'pre-wrap' }}>{result.answer}</p> */}

          {result.sources.length > 0 && <h3>Sources</h3>}
          {result.sources.map((source) => (
            <details key={`${source.document_id}-${source.page_number}`}>
              <summary>{source.document_name}, page {source.page_number}</summary>
              {source.passages.map((passage, index) => (
                <blockquote key={index}>{passage}</blockquote>
              ))}
            </details>
          ))}
        </>
      )}
    </section>
  )
}

export default AskForm