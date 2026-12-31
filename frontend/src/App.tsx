
import { useEffect, useRef, useState } from "react"
import type { ChangeEvent } from "react"
import "./App.css"

// =====================================================
// 1. TYPES
// =====================================================

type Source = {
  filename: string
  page: number | string
  url: string
}

type Message = {
  role: "user" | "assistant"
  content: string
  sources?: Source[]
}

type DocumentInfo = {
  filename: string
  pages_indexed: number
}

type ChatResponse = {
  question: string
  answer: string
  sources: Source[]
  retrieval_mode?: string
  requested_pages?: number[]
}

// =====================================================
// 2. API CONFIGURATION
// =====================================================

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"

// =====================================================
// 3. MAIN APP
// =====================================================

function App() {
  const [question, setQuestion] = useState("")
  const [messages, setMessages] = useState<Message[]>([])
  const [documents, setDocuments] = useState<DocumentInfo[]>([])

  // Empty string means search across all documents.
  const [selectedDocument, setSelectedDocument] = useState("")

  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [documentLoading, setDocumentLoading] = useState(false)
  const [error, setError] = useState("")

  const chatAreaRef = useRef<HTMLDivElement>(null)

  // =====================================================
  // 4. LOAD DOCUMENTS
  // =====================================================

  const loadDocuments = async () => {
    setDocumentLoading(true)

    try {
      const response = await fetch(`${API_URL}/documents`)

      if (!response.ok) {
        throw new Error(
          `Document listing failed: ${response.status}`
        )
      }

      const data = await response.json()

      const fetchedDocuments: DocumentInfo[] =
        data.documents || []

      setDocuments(fetchedDocuments)

      // Keep current selection if it still exists.
      // Otherwise, default to All Documents.
      setSelectedDocument((current) => {
        if (
          current &&
          fetchedDocuments.some(
            (document) => document.filename === current
          )
        ) {
          return current
        }

        return ""
      })

    } catch (err) {
      console.error("Document loading error:", err)

      setError(
        err instanceof Error
          ? err.message
          : "Unable to load documents."
      )

    } finally {
      setDocumentLoading(false)
    }
  }

  // =====================================================
  // 5. INITIAL DOCUMENT LOAD
  // =====================================================

  useEffect(() => {
    loadDocuments()
  }, [])

  // =====================================================
  // 6. AUTOMATIC CHAT SCROLLING
  // =====================================================

  useEffect(() => {
    const chatArea = chatAreaRef.current

    if (chatArea) {
      chatArea.scrollTo({
        top: chatArea.scrollHeight,
        behavior: "smooth",
      })
    }
  }, [messages, loading])

  // =====================================================
  // 7. UPLOAD PDF
  // =====================================================

  const uploadDocument = async (
    event: ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0]

    if (!file) return

    setUploading(true)
    setError("")

    const formData = new FormData()
    formData.append("file", file)

    try {
      const response = await fetch(
        `${API_URL}/upload`,
        {
          method: "POST",
          body: formData,
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || "Document upload failed."
        )
      }

      await loadDocuments()

      // Automatically select newly uploaded document.
      setSelectedDocument(data.filename)

      // Clear previous conversation to avoid mixing contexts.
      setMessages([])

      setMessages([
        {
          role: "assistant",
          content:
            `Document uploaded successfully: ${data.filename}\n` +
            `Total pages: ${data.total_pages}\n` +
            `Pages indexed: ${data.pages_indexed}\n` +
            `Chunks created: ${data.chunks_created}`,
        },
      ])

    } catch (err) {
      console.error("Upload error:", err)

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content:
            err instanceof Error
              ? `Upload failed: ${err.message}`
              : "Document upload failed.",
        },
      ])

    } finally {
      setUploading(false)
      event.target.value = ""
    }
  }

  // =====================================================
  // 8. ASK QUESTION
  // =====================================================

  const askQuestion = async () => {
    if (!question.trim() || loading) return

    if (documents.length === 0) {
      setError("Please upload a PDF, TXT, or Markdown document first.")
      return
    }

    const currentQuestion = question.trim()

    // Capture previous conversation before adding new question.
    const previousHistory = messages
      .slice(-10)
      .map((message) => ({
        role: message.role,
        content: message.content,
      }))

    setMessages((previous) => [
      ...previous,
      {
        role: "user",
        content: currentQuestion,
      },
    ])

    setQuestion("")
    setLoading(true)
    setError("")

    try {
      const response = await fetch(
        `${API_URL}/chat`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: currentQuestion,

            // Empty string tells backend to search all PDFs.
            selected_document: selectedDocument || null,

            // Send previous conversation for follow-up questions.
            history: previousHistory,
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || `Chat failed: ${response.status}`
        )
      }

      const chatData = data as ChatResponse

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: chatData.answer,
          sources: chatData.sources || [],
        },
      ])

    } catch (err) {
      console.error("Chat error:", err)

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content:
            err instanceof Error
              ? `Error: ${err.message}`
              : "Unable to connect to the backend.",
        },
      ])

    } finally {
      setLoading(false)
    }
  }

  // =====================================================
  // 9. DOCUMENT SELECTION
  // =====================================================

  const handleDocumentChange = (
    event: ChangeEvent<HTMLSelectElement>
  ) => {
    setSelectedDocument(event.target.value)

    // Start a fresh conversation when changing scope.
    setMessages([])
    setQuestion("")
    setError("")
  }

  // =====================================================
  // 10. CLEAR CHAT
  // =====================================================

  const clearChat = () => {
    setMessages([])
    setQuestion("")
    setError("")
  }

  // =====================================================
  // 11. RENDER APPLICATION
  // =====================================================

  return (
    <div className="app">
      <div className="chat-container">

        {/* HEADER */}

        <header className="header">
          <h1>Enterprise AI Knowledge Assistant</h1>

          <p>
            Ask questions about your documents
          </p>

          <label className="upload-button">
            {uploading ? "Uploading..." : "Upload Document"}

            <input
              type="file"
              accept=".pdf,.txt,.md,.markdown,application/pdf,text/plain,text/markdown"
              onChange={uploadDocument}
              disabled={uploading}
              hidden
            />
          </label>

          {messages.length > 0 && (
            <button
              className="clear-chat-button"
              onClick={clearChat}
              disabled={loading}
            >
              Clear Chat
            </button>
          )}
        </header>

        {/* DOCUMENT SELECTOR */}

        <div className="document-selector">
          <label htmlFor="document-select">
            Select document:
          </label>

          <select
            id="document-select"
            value={selectedDocument}
            onChange={handleDocumentChange}
            disabled={
              documentLoading ||
              documents.length === 0
            }
          >
            {documents.length === 0 ? (
              <option value="">
                {documentLoading
                  ? "Loading documents..."
                  : "No documents uploaded"}
              </option>
            ) : (
              <>
                <option value="">
                  All Documents ({documents.length} documents)
                </option>

                {documents.map((document) => (
                  <option
                    key={document.filename}
                    value={document.filename}
                  >
                    {document.filename} (
                    {document.pages_indexed} pages indexed)
                  </option>
                ))}
              </>
            )}
          </select>
        </div>

        {/* CHAT AREA */}

        <div className="chat-area" ref={chatAreaRef}>
          {messages.length === 0 && (
            <div className="welcome">
              <h2>How can I help you?</h2>

              <p>
                Upload PDF, TXT, or Markdown documents, select a document
                or All Documents, and ask questions about their contents.
              </p>
            </div>
          )}

          {/* DISPLAY MESSAGES */}

          {messages.map((message, index) => (
            <div
              key={index}
              className={`message ${
                message.role === "user"
                  ? "user-message"
                  : "assistant-message"
              }`}
            >
              <div className="message-label">
                {message.role === "user"
                  ? "You"
                  : "AI Assistant"}
              </div>

              <div className="message-content">
                {message.content}
              </div>

              {/* CLICKABLE SOURCE CITATIONS */}

              {message.role === "assistant" &&
                message.sources &&
                message.sources.length > 0 && (
                  <div className="sources">
                    <strong>Sources:</strong>

                    {message.sources.map(
                      (source, sourceIndex) => (
                        <div
                          key={sourceIndex}
                          className="source-item"
                        >
                          <span>📄</span>

                          <a
                            href={`${API_URL}${source.url}`}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="source-link"
                          >
                            {source.filename} — Page {source.page}
                          </a>

                          <span className="source-open">
                            ↗
                          </span>
                        </div>
                      )
                    )}
                  </div>
                )}
            </div>
          ))}

          {/* LOADING INDICATOR */}

          {loading && (
            <div className="message assistant-message">
              <div className="message-label">
                AI Assistant
              </div>

              <div className="message-content">
                Thinking...
              </div>
            </div>
          )}
        </div>

        {/* ERROR MESSAGE */}

        {error && (
          <div className="error-message">
            {error}
          </div>
        )}

        {/* QUESTION INPUT */}

        <div className="input-area">
          <input
            type="text"
            placeholder={
              documents.length === 0
                ? "Upload a document first..."
                : selectedDocument
                  ? "Ask a question about the selected PDF..."
                  : "Ask a question across all uploaded PDFs..."
            }
            value={question}
            onChange={(event) =>
              setQuestion(event.target.value)
            }
            onKeyDown={(event) => {
              if (
                event.key === "Enter" &&
                !event.shiftKey
              ) {
                event.preventDefault()
                askQuestion()
              }
            }}
            disabled={documents.length === 0 || loading}
          />

          <button
            onClick={askQuestion}
            disabled={
              loading ||
              !question.trim() ||
              documents.length === 0
            }
          >
            {loading ? "Thinking..." : "Send"}
          </button>
        </div>

      </div>
    </div>
  )
}

export default App
