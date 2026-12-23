import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowUpIcon,
  CheckIcon,
  CloseIcon,
  ColumnsIcon,
  CopyIcon,
  DownloadIcon,
  EditIcon,
  ImageIcon,
  MoonIcon,
  PanelIcon,
  PaperclipIcon,
  PlusIcon,
  RefreshIcon,
  SearchIcon,
  SlidersIcon,
  StarIcon,
  SunIcon,
} from './components/Icons.jsx'
import { downloadPrintAsPng } from './utils/exportPrint.js'

const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')
const HEALTH_ENDPOINT = `${API_BASE}/health`
const CAPTIONS_ENDPOINT = `${API_BASE}/captions`
const FEEDBACK_ENDPOINT = `${API_BASE}/feedback`

const MAX_FILE_BYTES = 5 * 1024 * 1024
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp'])
const ALLOWED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp'])
const MAX_HISTORY_ITEMS = 20

// Internal engine identifiers mapped to user-facing labels
const VERSION_META = {
  v1: {
    id: 'v1',
    apiEngine: 'ours',
    label: 'Version 1',
    shortLabel: 'V1',
    description: 'Compact personal caption model. Fast on CPU.',
  },
  v2: {
    id: 'v2',
    apiEngine: 'blip',
    label: 'Version 2',
    shortLabel: 'V2',
    description: 'Larger general-purpose caption engine. Slower on CPU.',
  },
}

function createEmptyResult() {
  return {
    status: 'idle', // 'idle' | 'loading' | 'success' | 'error'
    candidates: [],
    selectedIdx: 0,
    seenAltTexts: [],
    timeSeconds: null,
    warnings: [],
    error: '',
    isOffline: false,
    loadingMore: false,
    revealKey: 0,
  }
}

function getExtension(filename = '') {
  const dot = filename.lastIndexOf('.')
  return dot >= 0 ? filename.slice(dot).toLowerCase() : ''
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function validateImageFile(file) {
  if (!file) return 'No file was selected.'
  const ext = getExtension(file.name)
  const mime = (file.type || '').toLowerCase()
  const mimeAllowed = ALLOWED_MIME_TYPES.has(mime)
  const extAllowed = ALLOWED_EXTENSIONS.has(ext)
  if (!mimeAllowed && !extAllowed) {
    return 'Please choose a JPG, PNG, or WEBP image.'
  }
  if (mime && !mimeAllowed && !mime.startsWith('application/octet-stream')) {
    return 'Unsupported image format. Please choose a JPG, PNG, or WEBP image.'
  }
  if (file.size === 0) return 'That file is empty. Please choose another image.'
  if (file.size > MAX_FILE_BYTES) {
    return `This file is ${formatBytes(file.size)}. Maximum allowed size is 5 MB.`
  }
  return null
}

function methodTag(cand) {
  if (cand?.edited) return 'Edited'
  if (cand?.method === 'best_guess') return 'Best guess'
  return 'Alternative'
}

function ResultCard({
  versionKey,
  result,
  isCompare,
  previewUrl,
  fileName,
  v2Warm,
  onSelectCandidate,
  onToggleFavorite,
  onEditCaption,
  onMoreCaptions,
  onCompareClick,
  onRetry,
  onNotifyError,
  canSaveTraining,
  onSaveForTraining,
}) {
  const meta = VERSION_META[versionKey]
  const [copied, setCopied] = useState(false)
  const [editing, setEditing] = useState(false)
  const [savingPng, setSavingPng] = useState(false)
  const [savingTraining, setSavingTraining] = useState(false)
  const [trainingState, setTrainingState] = useState('') // '' | 'saved' | 'updated'
  const copyTimerRef = useRef(null)
  const trainingTimerRef = useRef(null)

  useEffect(() => {
    return () => {
      clearTimeout(copyTimerRef.current)
      clearTimeout(trainingTimerRef.current)
    }
  }, [])

  const activeCandidate = result.candidates[result.selectedIdx] || null
  const activeText = activeCandidate?.text || ''

  const handleCopy = async () => {
    if (!activeText) return
    try {
      await navigator.clipboard.writeText(activeText)
    } catch {
      const textarea = document.createElement('textarea')
      textarea.value = activeText
      textarea.setAttribute('readonly', '')
      textarea.style.position = 'fixed'
      textarea.style.opacity = '0'
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      document.body.removeChild(textarea)
    }
    setCopied(true)
    clearTimeout(copyTimerRef.current)
    copyTimerRef.current = setTimeout(() => setCopied(false), 1800)
  }

  const handleDownload = async () => {
    if (!previewUrl || !activeText || savingPng) return
    setSavingPng(true)
    try {
      await downloadPrintAsPng({
        imageUrl: previewUrl,
        caption: activeText,
        fileName: `${fileName}-${meta.shortLabel.toLowerCase()}`,
      })
    } catch {
      onNotifyError?.('Could not export the print as PNG.')
    } finally {
      setSavingPng(false)
    }
  }

  const handleSaveTraining = async () => {
    if (!activeText.trim() || savingTraining || !onSaveForTraining) return
    setSavingTraining(true)
    const outcome = await onSaveForTraining(activeText.trim())
    setSavingTraining(false)
    if (outcome) {
      setTrainingState(outcome)
      clearTimeout(trainingTimerRef.current)
      trainingTimerRef.current = setTimeout(() => setTrainingState(''), 2000)
    }
  }

  const isV2ColdLoading = versionKey === 'v2' && !v2Warm && result.status === 'loading'

  return (
    <article
      className="rounded-2xl bg-surface border border-line studio-shadow overflow-hidden flex flex-col"
      aria-label={`${meta.label} captions`}
    >
      {/* Card header */}
      <div className="px-4 py-3 border-b border-line flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <span
            aria-hidden="true"
            className={`w-2.5 h-2.5 rounded-full shrink-0 ${
              versionKey === 'v1' ? 'bg-accent' : 'bg-teal'
            } ${result.status === 'loading' ? 'dot-pulse' : ''}`}
          />
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-ink truncate">{meta.label}</h2>
            <p className="text-[11px] text-muted line-clamp-2 sm:truncate">
              {result.status === 'loading'
                ? isV2ColdLoading
                  ? 'Loading Version 2 engine for first use…'
                  : 'Developing captions…'
                : meta.description}
            </p>
          </div>
        </div>
        {result.status === 'success' && result.timeSeconds !== null && (
          <span className="shrink-0 text-[11px] font-medium px-2 py-0.5 rounded-full bg-elevated text-muted tabular-nums">
            {result.timeSeconds.toFixed(2)}s
          </span>
        )}
      </div>

      {/* Body */}
      <div className="p-4 flex-1 flex flex-col gap-3">
        {result.status === 'loading' && (
          <div className="space-y-3" aria-live="polite" aria-label={`Loading ${meta.label} captions`}>
            <div className="h-16 rounded-xl shimmer-bar" />
            <div className="h-12 rounded-xl shimmer-bar" />
            <div className="h-12 rounded-xl shimmer-bar" />
            <div className="h-12 rounded-xl shimmer-bar" />
          </div>
        )}

        {result.status === 'idle' && (
          <div className="py-10 text-center space-y-2">
            <p className="text-sm text-muted">Waiting to run {meta.label}…</p>
          </div>
        )}

        {result.status === 'error' && (
          <div
            role="alert"
            className="rounded-xl border border-accent/40 bg-accent-soft p-4 space-y-2.5"
          >
            <p className="text-sm font-semibold text-accent">
              {result.isOffline ? 'Caption server offline' : `Could not run ${meta.label}`}
            </p>
            <p className="text-xs sm:text-sm text-ink/85 leading-relaxed">{result.error}</p>
            <button
              type="button"
              onClick={() => onRetry(versionKey)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-accent/50 text-accent hover:bg-accent hover:text-white transition-colors cursor-pointer"
            >
              <RefreshIcon className="w-3.5 h-3.5" />
              Try again
            </button>
          </div>
        )}

        {result.status === 'success' && activeCandidate && (
          <>
            {/* Highlighted active handwritten caption */}
            <div className="rounded-xl bg-paper text-paper-ink px-4 py-3 border border-line/60">
              <div className="flex items-center justify-between gap-2 mb-1">
                <span
                  className={`text-[10px] font-semibold uppercase tracking-[0.14em] ${
                    activeCandidate.method === 'best_guess' && !activeCandidate.edited
                      ? 'text-accent'
                      : 'text-teal'
                  }`}
                >
                  {methodTag(activeCandidate)}
                </span>
                <button
                  type="button"
                  onClick={(e) => onToggleFavorite(versionKey, result.selectedIdx, e)}
                  aria-pressed={activeCandidate.favorite}
                  aria-label={activeCandidate.favorite ? 'Remove from favorites' : 'Save to favorites'}
                  className={`p-1 rounded-md transition-colors cursor-pointer ${
                    activeCandidate.favorite
                      ? 'text-accent'
                      : 'text-paper-ink/40 hover:text-accent'
                  }`}
                >
                  <StarIcon filled={activeCandidate.favorite} className="w-4 h-4" />
                </button>
              </div>
              <p
                key={`${result.revealKey}-${result.selectedIdx}`}
                aria-live="polite"
                className="font-caption text-[1.55rem] sm:text-[1.75rem] leading-tight font-semibold text-paper-ink text-balance caption-typing"
              >
                {activeText || 'Empty caption'}
              </p>
            </div>

            {/* 4 selectable captions */}
            <div
              className="space-y-1.5"
              role="radiogroup"
              aria-label={`${meta.label} caption choices`}
            >
              {result.candidates.map((cand, idx) => {
                const isSelected = idx === result.selectedIdx
                const isBest = cand.method === 'best_guess' && !cand.edited
                return (
                  <div
                    key={cand.id}
                    role="radio"
                    tabIndex={0}
                    aria-checked={isSelected}
                    onClick={() => onSelectCandidate(versionKey, idx)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        onSelectCandidate(versionKey, idx)
                      }
                    }}
                    className={`group flex items-center justify-between gap-2.5 px-3 py-2 rounded-xl border transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                      isSelected
                        ? 'bg-accent-soft border-accent/60 text-ink'
                        : 'bg-elevated/60 border-line hover:border-ink/25 hover:bg-elevated text-ink/90'
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <p className="text-[13px] leading-snug">{cand.text}</p>
                      <span
                        className={`inline-block mt-0.5 text-[10px] uppercase tracking-[0.12em] font-medium ${
                          isBest ? 'text-accent' : 'text-muted'
                        }`}
                      >
                        {methodTag(cand)}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => onToggleFavorite(versionKey, idx, e)}
                      aria-label={cand.favorite ? 'Remove favorite' : 'Mark as favorite'}
                      aria-pressed={cand.favorite}
                      className={`p-1 rounded-lg shrink-0 transition-colors cursor-pointer ${
                        cand.favorite
                          ? 'text-accent'
                          : 'text-muted/60 hover:text-accent'
                      }`}
                    >
                      <StarIcon filled={cand.favorite} className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )
              })}
            </div>

            {/* Inline manual edit */}
            {editing && (
              <div className="space-y-1.5">
                <label
                  htmlFor={`edit-${versionKey}`}
                  className="block text-[11px] uppercase tracking-[0.12em] text-muted"
                >
                  Edit selected caption
                </label>
                <textarea
                  id={`edit-${versionKey}`}
                  rows={2}
                  value={activeText}
                  onChange={(e) => onEditCaption(versionKey, e.target.value)}
                  placeholder="Refine the wording…"
                  className="w-full px-3.5 py-2.5 text-sm rounded-xl bg-bg border border-line text-ink placeholder:text-muted/60 resize-none focus:outline-none focus:border-teal focus:ring-1 focus:ring-teal"
                />
              </div>
            )}

            {/* Vocabulary or exhaustion notices */}
            {result.warnings.length > 0 && (
              <div
                role="status"
                className="px-3.5 py-2.5 rounded-xl border border-teal/40 bg-teal-soft text-xs text-ink/90 space-y-1"
              >
                {result.warnings.map((w, i) => (
                  <p key={i}>{w}</p>
                ))}
              </div>
            )}

            {/* Action error */}
            {result.error && (
              <p role="alert" className="text-xs text-accent">
                {result.error}
              </p>
            )}

            {/* Action icon bar */}
            <div className="pt-2 border-t border-line flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1">
                <button
                  type="button"
                  onClick={handleCopy}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg transition-colors cursor-pointer ${
                    copied
                      ? 'bg-teal-soft text-teal'
                      : 'text-muted hover:text-ink hover:bg-elevated'
                  }`}
                >
                  {copied ? <CheckIcon className="w-3.5 h-3.5" /> : <CopyIcon className="w-3.5 h-3.5" />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>

                <button
                  type="button"
                  onClick={() => setEditing((v) => !v)}
                  aria-pressed={editing}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg transition-colors cursor-pointer ${
                    editing
                      ? 'bg-elevated text-ink'
                      : 'text-muted hover:text-ink hover:bg-elevated'
                  }`}
                >
                  <EditIcon className="w-3.5 h-3.5" />
                  <span>{editing ? 'Done' : 'Edit'}</span>
                </button>

                <button
                  type="button"
                  onClick={handleDownload}
                  disabled={savingPng}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg text-muted hover:text-ink hover:bg-elevated disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <DownloadIcon className="w-3.5 h-3.5" />
                  <span>{savingPng ? 'Saving…' : 'PNG'}</span>
                </button>

                <button
                  type="button"
                  onClick={() => onMoreCaptions(versionKey)}
                  disabled={result.loadingMore}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg text-muted hover:text-ink hover:bg-elevated disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <RefreshIcon className={`w-3.5 h-3.5 ${result.loadingMore ? 'animate-spin' : ''}`} />
                  <span>{result.loadingMore ? 'Finding…' : 'More captions'}</span>
                </button>
              </div>

              {!isCompare && (
                <button
                  type="button"
                  onClick={onCompareClick}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-line text-ink/85 hover:border-teal hover:text-teal transition-colors cursor-pointer"
                >
                  <ColumnsIcon className="w-3.5 h-3.5" />
                  <span>Compare</span>
                </button>
              )}
            </div>

            {versionKey === 'v2' && canSaveTraining && (
              <div className="pt-2 border-t border-line flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-muted">
                  Clicking stores this photo and caption locally on your laptop.
                </span>
                <button
                  type="button"
                  onClick={handleSaveTraining}
                  disabled={savingTraining || !activeText.trim()}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors cursor-pointer disabled:opacity-50 ${
                    trainingState
                      ? 'border-teal bg-teal-soft text-teal'
                      : 'border-accent/60 text-accent hover:bg-accent-soft'
                  }`}
                >
                  {trainingState ? <CheckIcon className="w-3.5 h-3.5" /> : <PlusIcon className="w-3.5 h-3.5" />}
                  <span>
                    {savingTraining
                      ? 'Saving…'
                      : trainingState === 'updated'
                        ? 'Updated'
                        : trainingState === 'saved'
                          ? 'Saved'
                          : 'Save for training'}
                  </span>
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </article>
  )
}

function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('darkroom-theme') === 'light' ? 'light' : 'dark'
    } catch {
      return 'dark'
    }
  })

  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [sidebarTab, setSidebarTab] = useState('all') // 'all' | 'favorites'

  const [selectedVersion, setSelectedVersion] = useState('v1') // 'v1' | 'v2'
  const [viewMode, setViewMode] = useState('single') // 'single' | 'compare'
  const [v2Warm, setV2Warm] = useState(false)

  const [activeEntryId, setActiveEntryId] = useState(null)
  const [activeFile, setActiveFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [fileName, setFileName] = useState('')

  const [resultsByVersion, setResultsByVersion] = useState({
    v1: createEmptyResult(),
    v2: createEmptyResult(),
  })

  const [startWith, setStartWith] = useState('')
  const [avoidWords, setAvoidWords] = useState('')
  const [showSteerDrawer, setShowSteerDrawer] = useState(false)

  const [globalError, setGlobalError] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [history, setHistory] = useState([])
  const [feedbackAllowed, setFeedbackAllowed] = useState(false)
  const [feedbackItems, setFeedbackItems] = useState([])
  const [editingFeedbackImage, setEditingFeedbackImage] = useState(null)
  const [editingFeedbackText, setEditingFeedbackText] = useState('')

  const fileInputRef = useRef(null)
  const pendingCompareRef = useRef(false)
  const dragDepthRef = useRef(0)
  const objectUrlsRef = useRef(new Set())
  const activeRunIdRef = useRef(0)
  const abortControllerRef = useRef(null)

  useEffect(() => {
    if (theme === 'light') {
      document.documentElement.setAttribute('data-theme', 'light')
    } else {
      document.documentElement.removeAttribute('data-theme')
    }
    try {
      localStorage.setItem('darkroom-theme', theme)
    } catch {}
  }, [theme])

  useEffect(() => {
    fetch(HEALTH_ENDPOINT)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && typeof data.blip_loaded === 'boolean') {
          setV2Warm(data.blip_loaded)
        }
      })
      .catch(() => {})
  }, [])

  const loadFeedback = useCallback(async () => {
    try {
      const res = await fetch(FEEDBACK_ENDPOINT)
      if (res.status === 403) {
        setFeedbackAllowed(false)
        setFeedbackItems([])
        return
      }
      if (!res.ok) return
      const data = await res.json()
      setFeedbackAllowed(true)
      setFeedbackItems(Array.isArray(data.items) ? data.items : [])
    } catch {
      setFeedbackAllowed(false)
    }
  }, [])

  useEffect(() => {
    let active = true
    fetch(FEEDBACK_ENDPOINT)
      .then(async (res) => {
        if (!active) return
        if (res.status === 403) {
          setFeedbackAllowed(false)
          setFeedbackItems([])
          return
        }
        if (!res.ok) return
        const data = await res.json()
        if (!active) return
        setFeedbackAllowed(true)
        setFeedbackItems(Array.isArray(data.items) ? data.items : [])
      })
      .catch(() => {
        if (active) setFeedbackAllowed(false)
      })
    return () => {
      active = false
    }
  }, [])

  const handleSaveForTraining = useCallback(
    async (captionText) => {
      if (!activeFile || !captionText) return ''
      setGlobalError('')
      const formData = new FormData()
      formData.append('file', activeFile, activeFile.name || 'image.png')
      formData.append('caption', captionText)
      try {
        const res = await fetch(FEEDBACK_ENDPOINT, {
          method: 'POST',
          body: formData,
        })
        if (!res.ok) {
          let detail = `Could not save training example (${res.status}).`
          try {
            const payload = await res.json()
            if (typeof payload?.detail === 'string') detail = payload.detail
          } catch {}
          setGlobalError(detail)
          return ''
        }
        const data = await res.json()
        await loadFeedback()
        return data.updated ? 'updated' : 'saved'
      } catch {
        setGlobalError('Could not reach the local server to save this training example.')
        return ''
      }
    },
    [activeFile, loadFeedback]
  )

  const handleUpdateFeedback = useCallback(
    async (imageName) => {
      const trimmed = editingFeedbackText.trim()
      if (!trimmed) return
      setGlobalError('')
      const formData = new FormData()
      formData.append('caption', trimmed)
      try {
        const res = await fetch(`${FEEDBACK_ENDPOINT}/${encodeURIComponent(imageName)}`, {
          method: 'PATCH',
          body: formData,
        })
        if (!res.ok) {
          let detail = `Could not update training example (${res.status}).`
          try {
            const payload = await res.json()
            if (typeof payload?.detail === 'string') detail = payload.detail
          } catch {}
          setGlobalError(detail)
          return
        }
        setEditingFeedbackImage(null)
        setEditingFeedbackText('')
        await loadFeedback()
      } catch {
        setGlobalError('Could not reach the local server to update this training example.')
      }
    },
    [editingFeedbackText, loadFeedback]
  )

  const handleDeleteFeedback = useCallback(
    async (imageName) => {
      setGlobalError('')
      try {
        const res = await fetch(`${FEEDBACK_ENDPOINT}/${encodeURIComponent(imageName)}`, {
          method: 'DELETE',
        })
        if (!res.ok) {
          let detail = `Could not delete training example (${res.status}).`
          try {
            const payload = await res.json()
            if (typeof payload?.detail === 'string') detail = payload.detail
          } catch {}
          setGlobalError(detail)
          return
        }
        if (editingFeedbackImage === imageName) {
          setEditingFeedbackImage(null)
          setEditingFeedbackText('')
        }
        await loadFeedback()
      } catch {
        setGlobalError('Could not reach the local server to delete this training example.')
      }
    },
    [editingFeedbackImage, loadFeedback]
  )

  useEffect(() => {
    const urls = objectUrlsRef.current
    return () => {
      abortControllerRef.current?.abort()
      urls.forEach((url) => URL.revokeObjectURL(url))
      urls.clear()
    }
  }, [])

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setMobileMenuOpen(false)
        setShowSteerDrawer(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const updateHistory = useCallback((entryId, updater) => {
    if (!entryId) return
    setHistory((prev) => prev.map((item) => (item.id === entryId ? updater(item) : item)))
  }, [])

  const runSingleVersion = useCallback(
    async ({
      entryId,
      file,
      url,
      versionKey,
      startWithVal,
      avoidVal,
      excludeAltList = [],
      isMore = false,
      runId,
    }) => {
      const apiEngine = VERSION_META[versionKey].apiEngine

      setResultsByVersion((prev) => ({
        ...prev,
        [versionKey]: isMore
          ? { ...prev[versionKey], loadingMore: true, error: '' }
          : { ...createEmptyResult(), status: 'loading' },
      }))

      const formData = new FormData()
      formData.append('file', file, file.name || 'image.png')
      formData.append('engine', apiEngine)
      formData.append('start_with', startWithVal)
      formData.append('avoid', avoidVal)
      formData.append('exclude', JSON.stringify(excludeAltList))

      try {
        const controller = new AbortController()
        abortControllerRef.current = controller
        const response = await fetch(CAPTIONS_ENDPOINT, {
          method: 'POST',
          body: formData,
          signal: controller.signal,
        })

        if (runId !== activeRunIdRef.current) return false

        if (!response.ok) {
          let detail = `Server returned an error (${response.status}).`
          try {
            const payload = await response.json()
            if (typeof payload?.detail === 'string') detail = payload.detail
          } catch {}
          setResultsByVersion((prev) => ({
            ...prev,
            [versionKey]: isMore
              ? { ...prev[versionKey], loadingMore: false, error: detail }
              : { ...createEmptyResult(), status: 'error', error: detail },
          }))
          return false
        }

        const data = await response.json()
        if (runId !== activeRunIdRef.current) return false
        if (versionKey === 'v2') setV2Warm(true)

        const rawList = Array.isArray(data.captions) ? data.captions : []
        const mapped = rawList.map((item, idx) => ({
          id: `${Date.now()}-${versionKey}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
          text: (item.text || '').trim(),
          method: item.method || (idx === 0 ? 'best_guess' : 'beam_alt'),
          edited: false,
          favorite: false,
        }))

        const newAltTexts = mapped
          .filter((m) => m.method !== 'best_guess')
          .map((m) => m.text)
          .filter(Boolean)
        const updatedSeenAlts = Array.from(new Set([...excludeAltList, ...newAltTexts]))
        const warnings = Array.isArray(data.warnings) ? [...data.warnings] : []
        if (isMore && mapped.length <= 1) {
          warnings.push('No more distinct alternatives available for this photo. Showing Best guess.')
        }

        const nextVersionResult = {
          status: 'success',
          candidates: mapped,
          selectedIdx: 0,
          seenAltTexts: updatedSeenAlts,
          timeSeconds: typeof data.time_seconds === 'number' ? data.time_seconds : null,
          warnings,
          error: '',
          isOffline: false,
          loadingMore: false,
          revealKey: Date.now(),
        }

        setResultsByVersion((prev) => ({
          ...prev,
          [versionKey]: nextVersionResult,
        }))

        setHistory((prev) => {
          const exists = prev.some((item) => item.id === entryId)
          if (exists) {
            return prev.map((item) =>
              item.id === entryId
                ? {
                    ...item,
                    startWith: startWithVal,
                    avoidWords: avoidVal,
                    results: { ...item.results, [versionKey]: nextVersionResult },
                  }
                : item
            )
          }
          const created = {
            id: entryId,
            file,
            url,
            name: file.name || 'pasted-image.png',
            startWith: startWithVal,
            avoidWords: avoidVal,
            results: {
              v1: versionKey === 'v1' ? nextVersionResult : createEmptyResult(),
              v2: versionKey === 'v2' ? nextVersionResult : createEmptyResult(),
            },
          }
          const next = [created, ...prev]
          if (next.length > MAX_HISTORY_ITEMS) {
            const removed = next.splice(MAX_HISTORY_ITEMS)
            removed.forEach((item) => {
              if (item.url !== url) {
                URL.revokeObjectURL(item.url)
                objectUrlsRef.current.delete(item.url)
              }
            })
          }
          return next
        })

        return true
      } catch (err) {
        if (err?.name === 'AbortError' || runId !== activeRunIdRef.current) return false
        const msg = `Can't reach the caption server. Make sure the local server is running${
          API_BASE ? ` at ${API_BASE}` : ''
        }.`
        setResultsByVersion((prev) => ({
          ...prev,
          [versionKey]: isMore
            ? { ...prev[versionKey], loadingMore: false, error: msg }
            : { ...createEmptyResult(), status: 'error', error: msg, isOffline: true },
        }))
        return false
      }
    },
    []
  )

  const runCompareSequence = useCallback(
    async ({ entryId, file, url, startWithVal, avoidVal }) => {
      abortControllerRef.current?.abort()
      const runId = ++activeRunIdRef.current
      setViewMode('compare')
      setResultsByVersion({
        v1: { ...createEmptyResult(), status: 'loading' },
        v2: createEmptyResult(),
      })

      // Sequential calls respect the backend's one-job-at-a-time safety lock
      await runSingleVersion({
        entryId,
        file,
        url,
        versionKey: 'v1',
        startWithVal,
        avoidVal,
        runId,
      })
      if (runId !== activeRunIdRef.current) return
      await runSingleVersion({
        entryId,
        file,
        url,
        versionKey: 'v2',
        startWithVal,
        avoidVal,
        runId,
      })
    },
    [runSingleVersion]
  )

  const processFile = useCallback(
    (rawFile, { forceCompare = false } = {}) => {
      if (!rawFile) return
      const validationError = validateImageFile(rawFile)
      if (validationError) {
        setGlobalError(validationError)
        return
      }

      setGlobalError('')
      setMobileMenuOpen(false)
      abortControllerRef.current?.abort()

      const url = URL.createObjectURL(rawFile)
      objectUrlsRef.current.add(url)
      const entryId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`

      setActiveEntryId(entryId)
      setActiveFile(rawFile)
      setPreviewUrl(url)
      setFileName(rawFile.name || 'pasted-image.png')
      setStartWith('')
      setAvoidWords('')

      if (forceCompare || pendingCompareRef.current) {
        pendingCompareRef.current = false
        runCompareSequence({
          entryId,
          file: rawFile,
          url,
          startWithVal: '',
          avoidVal: '',
        })
      } else {
        setViewMode('single')
        const runId = ++activeRunIdRef.current
        setResultsByVersion({
          v1: createEmptyResult(),
          v2: createEmptyResult(),
        })
        runSingleVersion({
          entryId,
          file: rawFile,
          url,
          versionKey: selectedVersion,
          startWithVal: '',
          avoidVal: '',
          runId,
        })
      }
    },
    [runCompareSequence, runSingleVersion, selectedVersion]
  )

  useEffect(() => {
    const handlePaste = (event) => {
      const target = event.target
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable
      ) {
        return
      }
      const items = event.clipboardData?.items
      if (!items) return
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile()
          if (file) {
            event.preventDefault()
            processFile(file)
            return
          }
        }
      }
    }
    window.addEventListener('paste', handlePaste)
    return () => window.removeEventListener('paste', handlePaste)
  }, [processFile])

  const openFilePicker = (compareAfter = false) => {
    pendingCompareRef.current = compareAfter
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
      fileInputRef.current.click()
    }
  }

  const handleFileChange = (e) => {
    const file = e.target.files?.[0]
    if (file) processFile(file)
  }

  const handleDragEnter = (e) => {
    e.preventDefault()
    dragDepthRef.current += 1
    setIsDragging(true)
  }
  const handleDragOver = (e) => e.preventDefault()
  const handleDragLeave = (e) => {
    e.preventDefault()
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1)
    if (dragDepthRef.current === 0) setIsDragging(false)
  }
  const handleDrop = (e) => {
    e.preventDefault()
    dragDepthRef.current = 0
    setIsDragging(false)
    const file = e.dataTransfer?.files?.[0]
    if (file) processFile(file)
  }

  const handleNewPhoto = () => {
    abortControllerRef.current?.abort()
    activeRunIdRef.current += 1
    setActiveEntryId(null)
    setActiveFile(null)
    setPreviewUrl(null)
    setFileName('')
    setResultsByVersion({ v1: createEmptyResult(), v2: createEmptyResult() })
    setStartWith('')
    setAvoidWords('')
    setGlobalError('')
    setViewMode('single')
    setMobileMenuOpen(false)
  }

  const handleSelectVersion = (ver) => {
    setSelectedVersion(ver)
    if (activeFile && previewUrl && activeEntryId) {
      setViewMode('single')
      const existing = resultsByVersion[ver]
      if (existing.status === 'success') return
      const runId = ++activeRunIdRef.current
      runSingleVersion({
        entryId: activeEntryId,
        file: activeFile,
        url: previewUrl,
        versionKey: ver,
        startWithVal: startWith.trim(),
        avoidVal: avoidWords.trim(),
        runId,
      })
    }
  }

  const handleStartCompare = () => {
    if (!activeFile || !previewUrl || !activeEntryId) {
      openFilePicker(true)
      return
    }
    setViewMode('compare')
    const needV1 = resultsByVersion.v1.status !== 'success'
    const needV2 = resultsByVersion.v2.status !== 'success'
    if (!needV1 && !needV2) return
    const runId = ++activeRunIdRef.current
    ;(async () => {
      if (needV1) {
        await runSingleVersion({
          entryId: activeEntryId,
          file: activeFile,
          url: previewUrl,
          versionKey: 'v1',
          startWithVal: startWith.trim(),
          avoidVal: avoidWords.trim(),
          runId,
        })
      }
      if (runId !== activeRunIdRef.current) return
      if (needV2) {
        await runSingleVersion({
          entryId: activeEntryId,
          file: activeFile,
          url: previewUrl,
          versionKey: 'v2',
          startWithVal: startWith.trim(),
          avoidVal: avoidWords.trim(),
          runId,
        })
      }
    })()
  }

  const handleSend = (e) => {
    e?.preventDefault()
    if (!activeFile || !previewUrl || !activeEntryId) {
      openFilePicker(false)
      return
    }
    if (viewMode === 'compare') {
      runCompareSequence({
        entryId: activeEntryId,
        file: activeFile,
        url: previewUrl,
        startWithVal: startWith.trim(),
        avoidVal: avoidWords.trim(),
      })
    } else {
      const runId = ++activeRunIdRef.current
      runSingleVersion({
        entryId: activeEntryId,
        file: activeFile,
        url: previewUrl,
        versionKey: selectedVersion,
        startWithVal: startWith.trim(),
        avoidVal: avoidWords.trim(),
        runId,
      })
    }
  }

  const handleMoreCaptions = (versionKey) => {
    if (!activeFile || !previewUrl || !activeEntryId) return
    const runId = ++activeRunIdRef.current
    runSingleVersion({
      entryId: activeEntryId,
      file: activeFile,
      url: previewUrl,
      versionKey,
      startWithVal: startWith.trim(),
      avoidVal: avoidWords.trim(),
      excludeAltList: resultsByVersion[versionKey].seenAltTexts,
      isMore: true,
      runId,
    })
  }

  const handleRetry = (versionKey) => {
    if (!activeFile || !previewUrl || !activeEntryId) return
    const runId = ++activeRunIdRef.current
    runSingleVersion({
      entryId: activeEntryId,
      file: activeFile,
      url: previewUrl,
      versionKey,
      startWithVal: startWith.trim(),
      avoidVal: avoidWords.trim(),
      runId,
    })
  }

  const handleSelectCandidate = (versionKey, idx) => {
    setResultsByVersion((prev) => {
      const nextVer = { ...prev[versionKey], selectedIdx: idx, revealKey: Date.now() }
      updateHistory(activeEntryId, (item) => ({
        ...item,
        results: { ...item.results, [versionKey]: nextVer },
      }))
      return { ...prev, [versionKey]: nextVer }
    })
  }

  const handleToggleFavorite = (versionKey, idx, e) => {
    e?.stopPropagation()
    setResultsByVersion((prev) => {
      const nextCandidates = prev[versionKey].candidates.map((cand, i) =>
        i === idx ? { ...cand, favorite: !cand.favorite } : cand
      )
      const nextVer = { ...prev[versionKey], candidates: nextCandidates }
      updateHistory(activeEntryId, (item) => ({
        ...item,
        results: { ...item.results, [versionKey]: nextVer },
      }))
      return { ...prev, [versionKey]: nextVer }
    })
  }

  const handleEditCaption = (versionKey, value) => {
    setResultsByVersion((prev) => {
      const nextCandidates = prev[versionKey].candidates.map((cand, i) =>
        i === prev[versionKey].selectedIdx ? { ...cand, text: value, edited: true } : cand
      )
      const nextVer = { ...prev[versionKey], candidates: nextCandidates }
      updateHistory(activeEntryId, (item) => ({
        ...item,
        results: { ...item.results, [versionKey]: nextVer },
      }))
      return { ...prev, [versionKey]: nextVer }
    })
  }

  const handleOpenHistoryItem = (item) => {
    abortControllerRef.current?.abort()
    activeRunIdRef.current += 1
    setActiveEntryId(item.id)
    setActiveFile(item.file)
    setPreviewUrl(item.url)
    setFileName(item.name)
    setStartWith(item.startWith || '')
    setAvoidWords(item.avoidWords || '')
    setResultsByVersion(item.results)
    setGlobalError('')

    const hasV1 = item.results.v1.status === 'success'
    const hasV2 = item.results.v2.status === 'success'
    if (hasV1 && hasV2) {
      setViewMode('compare')
    } else if (hasV2) {
      setViewMode('single')
      setSelectedVersion('v2')
    } else {
      setViewMode('single')
      setSelectedVersion('v1')
    }
    setMobileMenuOpen(false)
  }

  const filteredHistory = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    return history.filter((item) => {
      const allCands = [...(item.results.v1?.candidates || []), ...(item.results.v2?.candidates || [])]
      if (sidebarTab === 'favorites' && !allCands.some((c) => c.favorite)) {
        return false
      }
      if (!q) return true
      if (item.name.toLowerCase().includes(q)) return true
      return allCands.some((c) => c.text.toLowerCase().includes(q))
    })
  }, [history, searchQuery, sidebarTab])

  const favoritesCount = useMemo(
    () =>
      history.filter((item) =>
        [...(item.results.v1?.candidates || []), ...(item.results.v2?.candidates || [])].some(
          (c) => c.favorite
        )
      ).length,
    [history]
  )

  const sidebarContent = (
    <div className="h-full flex flex-col p-3.5 gap-3">
      {/* Brand + close on mobile */}
      <div className="flex items-center justify-between px-1 py-1">
        <button
          type="button"
          onClick={handleNewPhoto}
          className="flex items-center gap-2 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded-md"
        >
          <span
            aria-hidden="true"
            className="w-2.5 h-2.5 rounded-full bg-accent"
            style={{ boxShadow: '0 0 10px var(--dr-accent)' }}
          />
          <span className="text-base font-semibold tracking-tight text-ink">Darkroom</span>
        </button>
        <button
          type="button"
          onClick={() => setMobileMenuOpen(false)}
          aria-label="Close sidebar"
          className="lg:hidden p-1.5 rounded-lg text-muted hover:text-ink hover:bg-elevated cursor-pointer"
        >
          <CloseIcon />
        </button>
      </div>

      {/* New photo button */}
      <button
        type="button"
        onClick={handleNewPhoto}
        className="w-full flex items-center gap-2 px-3 py-2.5 rounded-xl bg-surface border border-line hover:border-accent/60 hover:bg-elevated text-sm font-medium text-ink transition-colors cursor-pointer"
      >
        <PlusIcon className="w-4 h-4 text-accent" />
        <span>New photo</span>
      </button>

      {/* Search */}
      <div className="relative">
        <SearchIcon className="w-3.5 h-3.5 text-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
        <input
          type="search"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Search captions…"
          aria-label="Search session history"
          className="w-full pl-8 pr-3 py-2 text-xs rounded-xl bg-bg/70 border border-line text-ink placeholder:text-muted/70 focus:outline-none focus:border-accent"
        />
      </div>

      {/* All / Favorites filter */}
      <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-bg/60 border border-line text-[11px]">
        <button
          type="button"
          onClick={() => setSidebarTab('all')}
          className={`py-1.5 rounded-lg font-medium whitespace-nowrap transition-colors cursor-pointer ${
            sidebarTab === 'all' ? 'bg-surface text-ink shadow-sm' : 'text-muted hover:text-ink'
          }`}
        >
          History ({history.length})
        </button>
        <button
          type="button"
          onClick={() => setSidebarTab('favorites')}
          className={`py-1.5 rounded-lg font-medium whitespace-nowrap transition-colors cursor-pointer inline-flex items-center justify-center gap-1 ${
            sidebarTab === 'favorites' ? 'bg-surface text-accent shadow-sm' : 'text-muted hover:text-ink'
          }`}
        >
          <StarIcon filled={sidebarTab === 'favorites'} className="w-3 h-3" />
          <span>Favorites ({favoritesCount})</span>
        </button>
      </div>

      {/* History list */}
      <div className="flex-1 overflow-y-auto thin-scroll space-y-1.5 pr-0.5">
        {filteredHistory.length === 0 ? (
          <div className="px-2 py-8 text-center text-xs text-muted leading-relaxed">
            {history.length === 0
              ? 'Photos you caption appear here during this session.'
              : sidebarTab === 'favorites'
                ? 'No favorites yet. Tap a star on any caption to save it.'
                : 'No captions match your search.'}
          </div>
        ) : (
          filteredHistory.map((item) => {
            const isActive = item.id === activeEntryId
            const hasV1 = item.results.v1.status === 'success'
            const hasV2 = item.results.v2.status === 'success'
            const badge = hasV1 && hasV2 ? 'V1 · V2' : hasV2 ? 'V2' : 'V1'
            const hasFav = [
              ...(item.results.v1?.candidates || []),
              ...(item.results.v2?.candidates || []),
            ].some((c) => c.favorite)
            const previewText =
              item.results.v1?.candidates?.[item.results.v1.selectedIdx]?.text ||
              item.results.v2?.candidates?.[item.results.v2.selectedIdx]?.text ||
              item.name

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleOpenHistoryItem(item)}
                className={`w-full flex items-center gap-2.5 p-2 rounded-xl border text-left transition-colors cursor-pointer ${
                  isActive
                    ? 'bg-elevated border-accent/45 text-ink'
                    : 'border-transparent hover:bg-surface/80 text-ink/85'
                }`}
              >
                <img
                  src={item.url}
                  alt={item.name}
                  className="w-11 h-11 rounded-lg object-cover shrink-0 bg-bg border border-line"
                />
                <div className="min-w-0 flex-1">
                  <p className="text-xs font-medium truncate">{previewText}</p>
                  <div className="flex items-center gap-1.5 mt-0.5 text-[10px] text-muted">
                    <span>{badge}</span>
                    {hasFav && <StarIcon filled className="w-2.5 h-2.5 text-accent" />}
                  </div>
                </div>
              </button>
            )
          })
        )}
      </div>

      {/* Training examples panel (localhost only) */}
      {feedbackAllowed && (
        <div className="pt-2 border-t border-line space-y-2">
          <div className="flex items-center justify-between px-1">
            <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted">
              Training examples
            </span>
            <span className="text-[11px] text-muted tabular-nums">
              {feedbackItems.length}
            </span>
          </div>
          {feedbackItems.length === 0 ? (
            <p className="px-1 text-[11px] text-muted/80">
              No saved examples yet.
            </p>
          ) : (
            <div className="max-h-44 overflow-y-auto thin-scroll space-y-1.5 pr-0.5">
              {feedbackItems.map((item) => {
                const isEditingItem = editingFeedbackImage === item.image
                return (
                  <div
                    key={item.image}
                    className="p-2 rounded-xl bg-surface/80 border border-line space-y-1.5"
                  >
                    <div className="flex items-start gap-2">
                      <img
                        src={`${FEEDBACK_ENDPOINT}/images/${encodeURIComponent(item.image)}`}
                        alt={item.caption}
                        className="w-10 h-10 rounded-lg object-cover shrink-0 bg-bg border border-line"
                      />
                      <div className="min-w-0 flex-1">
                        {isEditingItem ? (
                          <div className="space-y-1">
                            <textarea
                              rows={2}
                              value={editingFeedbackText}
                              onChange={(e) => setEditingFeedbackText(e.target.value)}
                              aria-label="Edit saved training caption"
                              className="w-full px-2 py-1 text-[11px] rounded-lg bg-bg border border-line text-ink resize-none focus:outline-none focus:border-teal"
                            />
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() => handleUpdateFeedback(item.image)}
                                className="px-2 py-0.5 text-[10px] font-medium rounded bg-teal text-[#182220] cursor-pointer"
                              >
                                Save
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setEditingFeedbackImage(null)
                                  setEditingFeedbackText('')
                                }}
                                className="px-2 py-0.5 text-[10px] font-medium rounded border border-line text-muted hover:text-ink cursor-pointer"
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
                        ) : (
                          <>
                            <p className="text-[11px] text-ink leading-snug line-clamp-2">
                              {item.caption}
                            </p>
                            <div className="flex items-center gap-2 mt-1">
                              <button
                                type="button"
                                onClick={() => {
                                  setEditingFeedbackImage(item.image)
                                  setEditingFeedbackText(item.caption)
                                }}
                                className="text-[10px] text-muted hover:text-ink cursor-pointer"
                              >
                                Edit
                              </button>
                              <button
                                type="button"
                                onClick={() => handleDeleteFeedback(item.image)}
                                className="text-[10px] text-muted hover:text-accent cursor-pointer"
                              >
                                Delete
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* Theme toggle footer */}
      <div className="pt-2 border-t border-line flex items-center justify-between px-1">
        <span className="text-xs text-muted">{theme === 'dark' ? 'Darkroom' : 'Light paper'}</span>
        <button
          type="button"
          onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-line bg-surface hover:bg-elevated text-ink transition-colors cursor-pointer"
        >
          {theme === 'dark' ? <SunIcon className="w-3.5 h-3.5" /> : <MoonIcon className="w-3.5 h-3.5" />}
          <span>{theme === 'dark' ? 'Light' : 'Dark'}</span>
        </button>
      </div>
    </div>
  )

  return (
    <div
      className="h-svh flex overflow-hidden bg-bg text-ink"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        className="sr-only"
        onChange={handleFileChange}
        aria-label="Upload an image file"
      />

      {/* Desktop collapsible sidebar */}
      <aside
        className={`hidden lg:block shrink-0 bg-sidebar border-r border-line transition-[width] duration-200 overflow-hidden ${
          sidebarOpen ? 'w-64' : 'w-0 border-r-0'
        }`}
      >
        <div className="w-64 h-full">{sidebarContent}</div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/55 backdrop-blur-[2px]"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-72 max-w-[85vw] h-full bg-sidebar border-r border-line shadow-2xl">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Drag overlay */}
      {isDragging && (
        <div className="fixed inset-0 z-50 bg-bg/85 backdrop-blur-sm flex items-center justify-center p-6 pointer-events-none">
          <div className="max-w-md w-full rounded-3xl border-2 border-dashed border-accent bg-accent-soft px-8 py-14 text-center space-y-2">
            <ImageIcon className="w-10 h-10 text-accent mx-auto" />
            <p className="text-xl font-semibold text-ink">Drop photo to caption</p>
            <p className="text-sm text-muted">JPG, PNG, or WEBP · max 5 MB</p>
          </div>
        </div>
      )}

      {/* Main pane */}
      <div className="flex-1 min-w-0 flex flex-col h-full">
        {/* Top bar */}
        <header className="shrink-0 h-14 px-4 sm:px-6 border-b border-line/70 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                if (window.innerWidth < 1024) setMobileMenuOpen(true)
                else setSidebarOpen((v) => !v)
              }}
              aria-label="Toggle sidebar"
              className="p-2 rounded-lg text-muted hover:text-ink hover:bg-surface transition-colors cursor-pointer"
            >
              <PanelIcon />
            </button>
            {(!sidebarOpen || typeof window !== 'undefined') && (
              <span className={`text-sm font-semibold tracking-tight text-ink ${sidebarOpen ? 'lg:hidden' : ''}`}>
                Darkroom
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {activeFile && (
              <div className="inline-flex rounded-xl border border-line bg-surface p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setViewMode('single')}
                  className={`px-3 py-1 rounded-lg font-medium transition-colors cursor-pointer ${
                    viewMode === 'single' ? 'bg-elevated text-ink' : 'text-muted hover:text-ink'
                  }`}
                >
                  Single
                </button>
                <button
                  type="button"
                  onClick={handleStartCompare}
                  className={`px-3 py-1 rounded-lg font-medium transition-colors cursor-pointer inline-flex items-center gap-1 ${
                    viewMode === 'compare' ? 'bg-teal-soft text-teal' : 'text-muted hover:text-ink'
                  }`}
                >
                  <ColumnsIcon className="w-3.5 h-3.5" />
                  <span>Compare</span>
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              className="p-2 rounded-lg text-muted hover:text-ink hover:bg-surface transition-colors cursor-pointer"
            >
              {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
            </button>
          </div>
        </header>

        {/* Scrollable center area */}
        <main className="flex-1 overflow-y-auto thin-scroll px-4 sm:px-6 lg:px-10 py-6 pb-8">
          {!activeFile ? (
            /* Centered welcome screen */
            <div className="max-w-3xl mx-auto min-h-full flex flex-col justify-center gap-5 sm:gap-8 py-2 sm:py-4">
              <div className="text-center space-y-2.5 sm:space-y-3">
                <h1 className="text-3xl sm:text-5xl font-bold tracking-tight leading-[1.08] text-ink">
                  Turn any photo into{' '}
                  <span className="font-caption font-semibold text-accent text-[1.18em] leading-none">
                    words.
                  </span>
                </h1>
                <p className="text-sm sm:text-base text-muted max-w-lg mx-auto">
                  Upload, drag, or paste a photo below to develop four handwritten captions you can edit, star, and download.
                </p>
              </div>

              {/* Caption models main card */}
              <section
                aria-label="Caption models"
                className="rounded-2xl bg-surface border border-line p-4 sm:p-5 studio-shadow space-y-3"
              >
                <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 px-0.5">
                  <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-muted whitespace-nowrap">
                    Caption models
                  </h2>
                  <span className="text-xs text-muted">Choose before uploading or switch anytime</span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {(['v1', 'v2']).map((key) => {
                    const meta = VERSION_META[key]
                    const isSelected = selectedVersion === key
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setSelectedVersion(key)}
                        aria-pressed={isSelected}
                        className={`text-left p-4 rounded-xl border transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                          isSelected
                            ? key === 'v1'
                              ? 'bg-accent-soft border-accent ring-1 ring-accent/40'
                              : 'bg-teal-soft border-teal ring-1 ring-teal/40'
                            : 'bg-elevated/55 border-line hover:border-ink/25 hover:bg-elevated'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 mb-1.5">
                          <span className="text-sm font-semibold text-ink">{meta.label}</span>
                          {isSelected && (
                            <span
                              className={`inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full ${
                                key === 'v1'
                                  ? 'bg-accent text-white'
                                  : 'bg-teal text-[#182220]'
                              }`}
                            >
                              <CheckIcon className="w-3 h-3" />
                              Selected
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-muted leading-relaxed">{meta.description}</p>
                      </button>
                    )
                  })}
                </div>
              </section>

            {/* 3 Suggestion cards */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 sm:gap-3">
                <button
                  type="button"
                  onClick={() => openFilePicker(false)}
                  className="group text-left p-4 rounded-2xl bg-surface border border-line hover:border-accent/55 hover:bg-elevated transition-all cursor-pointer space-y-2"
                >
                  <div className="w-8 h-8 rounded-lg bg-accent-soft text-accent flex items-center justify-center">
                    <ImageIcon className="w-4 h-4" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-ink">Upload a photo</p>
                    <p className="text-xs text-muted mt-0.5">Get 4 beam-search captions</p>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => openFilePicker(true)}
                  className="group text-left p-4 rounded-2xl bg-surface border border-line hover:border-teal/65 hover:bg-elevated transition-all cursor-pointer space-y-2"
                >
                  <div className="w-8 h-8 rounded-lg bg-teal-soft text-teal flex items-center justify-center">
                    <ColumnsIcon className="w-4 h-4" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-ink">Compare versions</p>
                    <p className="text-xs text-muted mt-0.5">Version 1 &amp; 2 side by side</p>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setSidebarTab('favorites')
                    setSidebarOpen(true)
                    if (window.innerWidth < 1024) setMobileMenuOpen(true)
                  }}
                  className="group text-left p-4 rounded-2xl bg-surface border border-line hover:border-accent/55 hover:bg-elevated transition-all cursor-pointer space-y-2"
                >
                  <div className="w-8 h-8 rounded-lg bg-accent-soft text-accent flex items-center justify-center">
                    <StarIcon filled className="w-4 h-4" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-ink">My favorites</p>
                    <p className="text-xs text-muted mt-0.5">
                      {favoritesCount > 0 ? `${favoritesCount} saved this session` : 'Star captions to keep them'}
                    </p>
                  </div>
                </button>
              </div>

              {globalError && (
                <div
                  role="alert"
                  className="rounded-xl border border-accent/45 bg-accent-soft px-4 py-3 text-sm text-ink text-center"
                >
                  {globalError}
                </div>
              )}
            </div>
          ) : (
            /* Conversation view */
            <div className={`${viewMode === 'compare' ? 'max-w-5xl' : 'max-w-3xl'} mx-auto space-y-4`}>
              {/* User turn: uploaded photo */}
              <div className="flex justify-end">
                <div className="max-w-[18rem] sm:max-w-sm w-full rounded-2xl bg-paper p-2 pb-2.5 border border-line studio-shadow">
                  <img
                    src={previewUrl}
                    alt={fileName}
                    className="w-full max-h-48 sm:max-h-52 object-contain rounded-xl bg-paper photo-develop"
                  />
                  <div className="px-1.5 pt-1.5 flex items-center justify-between gap-2 text-[11px] text-paper-ink/65">
                    <span className="truncate font-medium">{fileName}</span>
                    <span className="shrink-0 uppercase tracking-wider">
                      {viewMode === 'compare' ? 'V1 vs V2' : VERSION_META[selectedVersion].label}
                    </span>
                  </div>
                </div>
              </div>

              {/* Assistant reply card(s) */}
              {viewMode === 'single' ? (
                <ResultCard
                  versionKey={selectedVersion}
                  result={resultsByVersion[selectedVersion]}
                  isCompare={false}
                  previewUrl={previewUrl}
                  fileName={fileName}
                  v2Warm={v2Warm}
                  onSelectCandidate={handleSelectCandidate}
                  onToggleFavorite={handleToggleFavorite}
                  onEditCaption={handleEditCaption}
                  onMoreCaptions={handleMoreCaptions}
                  onCompareClick={handleStartCompare}
                  onRetry={handleRetry}
                  onNotifyError={setGlobalError}
                  canSaveTraining={feedbackAllowed}
                  onSaveForTraining={handleSaveForTraining}
                />
              ) : (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 items-stretch">
                  <ResultCard
                    versionKey="v1"
                    result={resultsByVersion.v1}
                    isCompare
                    previewUrl={previewUrl}
                    fileName={fileName}
                    v2Warm={v2Warm}
                    onSelectCandidate={handleSelectCandidate}
                    onToggleFavorite={handleToggleFavorite}
                    onEditCaption={handleEditCaption}
                    onMoreCaptions={handleMoreCaptions}
                    onCompareClick={handleStartCompare}
                    onRetry={handleRetry}
                    onNotifyError={setGlobalError}
                    canSaveTraining={feedbackAllowed}
                    onSaveForTraining={handleSaveForTraining}
                  />
                  <ResultCard
                    versionKey="v2"
                    result={resultsByVersion.v2}
                    isCompare
                    previewUrl={previewUrl}
                    fileName={fileName}
                    v2Warm={v2Warm}
                    onSelectCandidate={handleSelectCandidate}
                    onToggleFavorite={handleToggleFavorite}
                    onEditCaption={handleEditCaption}
                    onMoreCaptions={handleMoreCaptions}
                    onCompareClick={handleStartCompare}
                    onRetry={handleRetry}
                    onNotifyError={setGlobalError}
                    canSaveTraining={feedbackAllowed}
                    onSaveForTraining={handleSaveForTraining}
                  />
                </div>
              )}

              {globalError && (
                <div
                  role="alert"
                  className="rounded-xl border border-accent/45 bg-accent-soft px-4 py-3 text-xs sm:text-sm text-ink"
                >
                  {globalError}
                </div>
              )}
            </div>
          )}
        </main>

        {/* Fixed rounded input bar at the bottom */}
        <div className="shrink-0 px-4 sm:px-6 pb-4 pt-2 bg-gradient-to-t from-bg via-bg to-transparent">
          <div className="max-w-3xl mx-auto space-y-2">
            {/* Optional expandable avoid-words drawer */}
            {showSteerDrawer && (
              <div className="rounded-2xl bg-surface border border-line p-3.5 studio-shadow grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label htmlFor="steer-start-with" className="block text-[11px] uppercase tracking-wider text-muted">
                    Start with
                  </label>
                  <input
                    id="steer-start-with"
                    type="text"
                    value={startWith}
                    onChange={(e) => setStartWith(e.target.value)}
                    placeholder="e.g. a golden dog"
                    className="w-full px-3 py-2 text-xs sm:text-sm rounded-xl bg-bg border border-line text-ink placeholder:text-muted/60 focus:outline-none focus:border-accent"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="steer-avoid-words" className="block text-[11px] uppercase tracking-wider text-muted">
                    Avoid words
                  </label>
                  <input
                    id="steer-avoid-words"
                    type="text"
                    value={avoidWords}
                    onChange={(e) => setAvoidWords(e.target.value)}
                    placeholder="e.g. red, ball"
                    className="w-full px-3 py-2 text-xs sm:text-sm rounded-xl bg-bg border border-line text-ink placeholder:text-muted/60 focus:outline-none focus:border-accent"
                  />
                </div>
              </div>
            )}

            <form
              onSubmit={handleSend}
              className="rounded-2xl bg-surface border border-line px-2.5 py-2 studio-shadow flex items-center gap-2"
            >
              <button
                type="button"
                onClick={() => openFilePicker(false)}
                aria-label="Attach photo"
                title="Attach photo (JPG, PNG, WEBP up to 5 MB)"
                className="p-2 rounded-xl text-muted hover:text-ink hover:bg-elevated transition-colors cursor-pointer shrink-0"
              >
                <PaperclipIcon />
              </button>

              <input
                type="text"
                value={startWith}
                onChange={(e) => setStartWith(e.target.value)}
                placeholder={activeFile ? 'Start with…' : 'Attach or paste a photo…'}
                aria-label="Optional words to start caption with"
                className="flex-1 min-w-0 bg-transparent text-sm text-ink placeholder:text-muted/65 focus:outline-none px-1"
              />

              <button
                type="button"
                onClick={() => setShowSteerDrawer((v) => !v)}
                aria-expanded={showSteerDrawer}
                aria-label="Start with and avoid words options"
                title="Steer options (start with / avoid words)"
                className={`p-2 rounded-xl transition-colors cursor-pointer shrink-0 ${
                  showSteerDrawer || avoidWords.trim()
                    ? 'bg-teal-soft text-teal'
                    : 'text-muted hover:text-ink hover:bg-elevated'
                }`}
              >
                <SlidersIcon />
              </button>

              {/* Compact Version selector */}
              <div
                role="group"
                aria-label="Select caption model version"
                className="inline-flex rounded-xl bg-bg/75 border border-line p-0.5 shrink-0"
              >
                {(['v1', 'v2']).map((key) => {
                  const active = selectedVersion === key && viewMode === 'single'
                  return (
                    <button
                      key={key}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleSelectVersion(key)}
                      className={`px-2 sm:px-2.5 py-1 text-[11px] font-semibold rounded-lg transition-colors cursor-pointer whitespace-nowrap ${
                        active
                          ? key === 'v1'
                            ? 'bg-accent text-white'
                            : 'bg-teal text-[#182220]'
                          : 'text-muted hover:text-ink'
                      }`}
                    >
                      <span className="hidden sm:inline">{VERSION_META[key].label}</span>
                      <span className="sm:hidden">{VERSION_META[key].shortLabel}</span>
                    </button>
                  )
                })}
              </div>

              <button
                type="submit"
                aria-label={activeFile ? 'Generate captions' : 'Upload a photo'}
                title={activeFile ? 'Generate captions' : 'Upload a photo'}
                className="w-9 h-9 rounded-xl bg-accent text-white flex items-center justify-center shrink-0 hover:opacity-90 active:scale-95 transition-all cursor-pointer"
              >
                <ArrowUpIcon />
              </button>
            </form>

            <p className="text-[11px] text-center text-muted/75">
              Drag, drop, or paste a photo anytime (max 5 MB). Captions can be wrong — review before sharing.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

export default App
