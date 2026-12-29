import { useEffect, useState } from 'react'

// One photo picker. It shows the photo as soon as you choose it.
function PhotoInput({ label, url, onPick }) {
  function handleChange(e) {
    const file = e.target.files[0]
    if (file) onPick({ file, url: URL.createObjectURL(file) })
  }

  return (
    <div>
      <label>
        {label}{' '}
        <input type="file" accept="image/*" onChange={handleChange} />
      </label>
      {url && <img src={url} alt={label} width="300" />}
    </div>
  )
}

// Talks to the Python server. Vite passes every /api address on to it.
async function callServer(path, options) {
  const res = await fetch(path, options)
  const body = await res.json().catch(() => null)
  if (!res.ok || !body) {
    const detail = typeof body?.detail === 'string' ? body.detail : null
    throw new Error(detail || 'The server is not answering. Is python web/server.py running?')
  }
  return body
}

export default function App() {
  // null until a photo is chosen, then { file, url }
  const [photo, setPhoto] = useState(null)
  const [reference, setReference] = useState(null)
  const [mode, setMode] = useState('fast')
  const [job, setJob] = useState(null) // what the server says about this fill
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')

  const working = job?.status === 'queued' || job?.status === 'running'

  async function handleFill() {
    setError('')
    setJob(null)
    setSending(true)
    const form = new FormData()
    form.append('image', photo.file)
    form.append('reference', reference.file)
    form.append('mode', mode)
    try {
      setJob(await callServer('/api/jobs', { method: 'POST', body: form }))
    } catch (err) {
      setError(err.message)
    } finally {
      setSending(false)
    }
  }

  // While a fill is running, ask the server how it is going every 2 seconds.
  useEffect(() => {
    if (!working) return
    const timer = setInterval(async () => {
      try {
        setJob(await callServer(`/api/jobs/${job.id}`))
        setError('')
      } catch (err) {
        setError(err.message)
      }
    }, 2000)
    return () => clearInterval(timer)
  }, [working, job?.id])

  return (
    <main>
      <h1>FaithFill</h1>
      <p>
        Restore the hidden part of an object. Choose the photo to fix, then
        another photo of the same object with that part showing.
      </p>
      <PhotoInput label="Photo to fix" url={photo?.url} onPick={setPhoto} />
      <PhotoInput label="Reference photo" url={reference?.url} onPick={setReference} />
      <fieldset disabled={sending || working}>
        <legend>How should it fill?</legend>
        <label>
          <input type="radio" name="mode" checked={mode === 'fast'} onChange={() => setMode('fast')} />
          Fast: a quick guess
        </label>
        <label>
          <input type="radio" name="mode" checked={mode === 'faithful'} onChange={() => setMode('faithful')} />
          Faithful: learns your object first, can take over an hour
        </label>
      </fieldset>
      <button disabled={!photo || !reference || sending || working} onClick={handleFill}>
        {sending || working ? 'Filling…' : 'Fill'}
      </button>

      {working && (
        <p>
          {job.stage}…
          {job.stage === 'Training' && job.steps > 0 && (
            <>
              {' '}step {job.step} of {job.steps}
              <progress value={job.step} max={job.steps} />
            </>
          )}
        </p>
      )}
      {(error || job?.error) && <p>{error || job.error}</p>}
      {job?.results.map((name) => (
        <img key={name} src={`/api/jobs/${job.id}/files/${name}`} alt="Filled result" />
      ))}
    </main>
  )
}
