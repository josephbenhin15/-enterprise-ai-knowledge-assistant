import { useState } from "react"
import "./App.css"

type Message = {
  role: "user" | "assistant"
  content: string
  sources?: string[]
}

function App() {
  const [question, setQuestion] = useState("")
  const [messages, setMessages] = useState<Message[]>([])
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)

  const askQuestion = async () => {
    if (!question.trim() || loading) return

    const currentQuestion = question

    setMessages((prev) => [
      ...prev,
      {
        role: "user",
        content: currentQuestion,
      },
    ])

    setQuestion("")
    setLoading(true)

    try {
      const response = await fetch("http://127.0.0.1:8000/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: currentQuestion,
        }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error("Request failed")
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          sources: data.sources,
        },
      ])
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: "Unable to connect to the backend.",
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  const uploadDocument = async (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0]

    if (!file) return

    setUploading(true)

    const formData = new FormData()
    formData.append("file", file)

    try {
      const response = await fetch(
        "http://127.0.0.1:8000/upload",
        {
          method: "POST",
          body: formData,
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error("Upload failed")
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Document uploaded successfully: ${data.filename}`,
        },
      ])
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: "Document upload failed.",
        },
      ])
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="app">
      <div className="chat-container">

        <header className="header">
          <h1>Enterprise AI Knowledge Assistant</h1>
          <p>Ask questions about your documents</p>

          <label className="upload-button">
            {uploading ? "Uploading..." : "Upload PDF"}

            <input
              type="file"
              accept=".pdf"
              onChange={uploadDocument}
              disabled={uploading}
              hidden
            />
          </label>
        </header>

        <div className="chat-area">

          {messages.length === 0 && (
            <div className="welcome">
              <h2>How can I help you?</h2>
              <p>
                Upload a PDF and ask questions about it.
              </p>
            </div>
          )}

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

              {message.role === "assistant" &&
                message.sources &&
                message.sources.length > 0 && (
                  <div className="sources">
                    <strong>Sources:</strong>

                    {message.sources.map((source, sourceIndex) => (
                      <div key={sourceIndex}>
                        📄 {source}
                      </div>
                    ))}
                  </div>
                )}
            </div>
          ))}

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

        <div className="input-area">

          <input
            type="text"
            placeholder="Ask a question..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                askQuestion()
              }
            }}
          />

          <button
            onClick={askQuestion}
            disabled={loading}
          >
            {loading ? "..." : "Send"}
          </button>

        </div>

      </div>
    </div>
  )
}

export default App