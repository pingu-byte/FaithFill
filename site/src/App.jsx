import { useEffect, useState } from 'react'

// True on the public website, false with npm run dev. The model only runs on your Mac.
const ONLINE = import.meta.env.PROD

// A box you click to choose a photo. It shows the photo once chosen.
function PhotoBox({ label, photo, onPick, disabled }) {
  function handleChange(e) {
    const file = e.target.files[0]
    if (file) onPick({ file, url: URL.createObjectURL(file) })
  }

  return (
    <label className="photo-box">
      <span>{label}</span>
      {photo ? <img src={photo.url} alt={label} /> : <b>+ Upload</b>}
      <input type="file" accept="image/*" onChange={handleChange} disabled={disabled} />
    </label>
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
  const [photo, setPhoto] = useState(null) // null, then { file, url }
  const [reference, setReference] = useState(null)
  const [mode, setMode] = useState('fast')
  const [job, setJob] = useState(null) // what the server says about this fill
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState(0) // which result is showing
  const [reveal, setReveal] = useState(100) // how much of the result shows, in %

  const busy = sending || job?.status === 'queued' || job?.status === 'running'
  const results = job?.status === 'done' ? job.results : []
  const resultUrl = (name) => `/api/jobs/${job.id}/files/${name}`

  // A new photo makes the old result out of date, so clear it.
  function pickPhoto(set) {
    return (newPhoto) => {
      set(newPhoto)
      setJob(null)
      setError('')
    }
  }

  async function handleFill(e) {
    e.preventDefault() // stops the browser from reloading the page
    setError('')
    setJob(null)
    setPicked(0)
    setReveal(100)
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
  const waiting = job?.status === 'queued' || job?.status === 'running'
  useEffect(() => {
    if (!waiting) return
    const timer = setInterval(async () => {
      try {
        setJob(await callServer(`/api/jobs/${job.id}`))
        setError('')
      } catch (err) {
        setError(err.message)
      }
    }, 2000)
    return () => clearInterval(timer)
  }, [waiting, job?.id])

  return (
    <div className="app">
      <header>
        <h1>FAITHFILL</h1>
      </header>

      <aside>
        <h2>Fill in what’s missing</h2>
        <p>Cover the hidden part with a black box, then add another photo of the same object.</p>
        {ONLINE && (
          <p className="notice">
            <strong>Interface preview:</strong> the model needs a GPU, so Fill is off here.{' '}
            <a href="https://github.com/pingu-byte/FaithFill">See the project on GitHub</a>.
          </p>
        )}
        <form onSubmit={handleFill}>
          <PhotoBox label="Photo to fix" photo={photo} onPick={pickPhoto(setPhoto)} disabled={busy} />
          <PhotoBox label="Reference photo" photo={reference} onPick={pickPhoto(setReference)} disabled={busy} />

          <fieldset disabled={busy}>
            <label>
              <input type="radio" name="mode" checked={mode === 'fast'} onChange={() => setMode('fast')} />
              Fast: a quick guess
            </label>
            <label>
              <input type="radio" name="mode" checked={mode === 'faithful'} onChange={() => setMode('faithful')} />
              Faithful: closer, 1 hour or more
            </label>
          </fieldset>

          <button disabled={ONLINE || !photo || !reference || busy}>{busy ? 'Filling…' : 'Fill'}</button>
        </form>
      </aside>

      <main>
        {results.length > 0 && (
          <div className="compare">
            <img src={photo.url} alt="Your photo" />
            {results.length > 0 && (
              <>
                <img
                  src={resultUrl(results[picked])}
                  alt="Your photo, filled in"
                  style={{ clipPath: `inset(0 ${100 - reveal}% 0 0)` }}
                />
                <div className="line" style={{ left: `${reveal}%` }} />
              </>
            )}
          </div>
        )}

        {results.length > 0 && (
          <>
            <label className="slider">
              Before
              <input type="range" value={reveal} onChange={(e) => setReveal(Number(e.target.value))} />
              After
            </label>
            <div className="choices">
              {results.map((name, i) => (
                <button key={name} className={i === picked ? 'chosen' : ''} onClick={() => setPicked(i)}>
                  <img src={resultUrl(name)} alt={`Result ${i + 1}`} />
                </button>
              ))}
            </div>
          </>
        )}

        {busy && (
          <p role="status">
            {job?.stage || 'Sending'}…
            {job?.stage === 'Training' && job.steps > 0 && (
              <>
                {' '}step {job.step} of {job.steps}
                <progress value={job.step} max={job.steps} />
              </>
            )}
          </p>
        )}
        {(error || job?.error) && <p role="alert">{error || job.error}</p>}
      </main>
    </div>
  )
}
