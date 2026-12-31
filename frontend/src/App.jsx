import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  Activity,
  Plus,
  MessageSquare,
  Send,
  Bot,
  User,
  Stethoscope,
  Menu,
  Trash2,
  FileText,
  Sparkles,
  ShieldCheck,
} from "lucide-react";

import "./App.css";

// ==========================================
// CONFIGURATION
// ==========================================

const API_URL = "https://medical-assistant1.vercel.app//api/chat";
const MOBILE_BREAKPOINT = 767;

const suggestions = [
  "What are the common symptoms of diabetes?",
  "Explain the causes of hypertension.",
  "What are the symptoms of anemia?",
  "How can dehydration be prevented?",
];

// ==========================================
// UTILITY FUNCTIONS
// ==========================================

function createMessage(role, content, sources = []) {
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
    role,
    content,
    sources,
  };
}

function getErrorMessage(error) {
  if (error instanceof Error) {
    return error.message;
  }

  return "An unexpected error occurred.";
}

function formatSource(source, index) {
  if (typeof source === "string") {
    return source;
  }

  if (!source || typeof source !== "object") {
    return `Source ${index + 1}`;
  }

  const name =
    source.source ||
    source.document ||
    source.filename ||
    `Source ${index + 1}`;

  return [name, source.page ? `Page ${source.page}` : null]
    .filter(Boolean)
    .join(" | ");
}

// ==========================================
// MARKDOWN RENDERER
// ==========================================

function MarkdownRenderer({ content = "" }) {
  // const cleanedContent = cleanResponse(content);

  return (
    <div className="markdown-content">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          table: ({ children }) => (
            <div className="markdown-table-wrapper">
              <table>{children}</table>
            </div>
          ),

          a: ({ children, href }) => (
            <a href={href} target="_blank" rel="noopener noreferrer">
              {children}
            </a>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

// ==========================================
// MAIN APPLICATION
// ==========================================

function App() {
  // ----------------------------------------
  // STATE MANAGEMENT
  // ----------------------------------------

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  const [isMobile, setIsMobile] = useState(
    () =>
      typeof window !== "undefined" && window.innerWidth <= MOBILE_BREAKPOINT,
  );

  const [sidebarOpen, setSidebarOpen] = useState(
    () =>
      typeof window !== "undefined" && window.innerWidth > MOBILE_BREAKPOINT,
  );

  useEffect(() => {
    const handleShortcut = (event) => {
      // Ignore shortcuts while typing in another input
      const target = event.target;
      const isTyping =
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.isContentEditable;

      if (event.key === "/" && !isTyping) {
        event.preventDefault();
        inputRef.current?.focus();
      }
    };

    window.addEventListener("keydown", handleShortcut);

    return () => {
      window.removeEventListener("keydown", handleShortcut);
    };
  }, []);
  // ----------------------------------------
  // REFERENCES
  // ----------------------------------------

  const chatContainerRef = useRef(null);
  const inputRef = useRef(null);
  const abortControllerRef = useRef(null);

  // ----------------------------------------
  // RESPONSIVE SIDEBAR
  // ----------------------------------------

  useEffect(() => {
    const mediaQuery = window.matchMedia(`(max-width: ${MOBILE_BREAKPOINT}px)`);

    const handleScreenChange = (event) => {
      setIsMobile(event.matches);
      setSidebarOpen(!event.matches);
    };

    mediaQuery.addEventListener("change", handleScreenChange);

    return () => {
      mediaQuery.removeEventListener("change", handleScreenChange);
    };
  }, []);

  // ----------------------------------------
  // CLOSE SIDEBAR WITH ESCAPE
  // ----------------------------------------

  useEffect(() => {
    if (!sidebarOpen || !isMobile) return;

    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        setSidebarOpen(false);
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [sidebarOpen, isMobile]);

  // ----------------------------------------
  // AUTO SCROLL TO LATEST MESSAGE
  // ----------------------------------------

  useEffect(() => {
    const container = chatContainerRef.current;

    if (!container) return;

    container.scrollTo({
      top: container.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, loading]);

  // ----------------------------------------
  // CLEANUP PENDING REQUEST
  // ----------------------------------------

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  // ========================================
  // CHAT FUNCTIONS
  // ========================================

  // ----------------------------------------
  // SEND MESSAGE
  // ----------------------------------------

  const handleSendMessage = async (textOverride) => {
    if (loading) return;

    const question = (
      typeof textOverride === "string" ? textOverride : input
    ).trim();

    if (!question) return;

    // Add user message immediately.

    setMessages((previousMessages) => [
      ...previousMessages,
      createMessage("user", question),
    ]);

    setInput("");
    setLoading(true);

    const controller = new AbortController();

    abortControllerRef.current = controller;

    try {
      const response = await fetch(API_URL, {
        method: "POST",

        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },

        body: JSON.stringify({
          question,
        }),

        signal: controller.signal,
      });

      // Parse API response.

      let data;

      try {
        data = await response.json();
      } catch {
        throw new Error("Invalid JSON response from server.");
      }

      // Validate HTTP response.

      if (!response.ok) {
        const errorMessage =
          typeof data?.detail === "string"
            ? data.detail
            : typeof data?.message === "string"
              ? data.message
              : `Request failed with status ${response.status}.`;

        throw new Error(errorMessage);
      }

      // Validate successful API response.

      if (!data || typeof data.answer !== "string" || !data.answer.trim()) {
        throw new Error("The server returned an invalid or empty answer.");
      }

      // Add assistant response.

      setMessages((previousMessages) => [
        ...previousMessages,
        createMessage(
          "assistant",
          data.answer,
          Array.isArray(data.sources) ? data.sources : [],
        ),
      ]);
    } catch (error) {
      // Ignore intentionally cancelled requests.

      if (error.name === "AbortError") {
        return;
      }

      console.error("Chat API error:", error);

      setMessages((previousMessages) => [
        ...previousMessages,
        createMessage(
          "assistant",
          `**Connection error:** ${getErrorMessage(error)}`,
        ),
      ]);
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
        setLoading(false);
      }
    }
  };

  // ----------------------------------------
  // NEW CONVERSATION
  // ----------------------------------------

  const newChat = () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;

    setMessages([]);
    setInput("");
    setLoading(false);

    if (isMobile) {
      setSidebarOpen(false);
    }

    inputRef.current?.focus();
  };

  // ----------------------------------------
  // TOGGLE SIDEBAR
  // ----------------------------------------

  const toggleSidebar = () => {
    setSidebarOpen((previousState) => !previousState);
  };

  // ========================================
  // RENDER APPLICATION
  // ========================================

  return (
    <div className="app">
      {/* ==================================
          SIDEBAR
      ================================== */}

      <aside
        id="app-sidebar"
        className={`sidebar ${sidebarOpen ? "" : "closed"}`}
        aria-label="Main navigation"
        aria-hidden={!sidebarOpen}
        inert={!sidebarOpen}
      >
        <div className="brand">
          <div className="brand-icon">
            <Activity size={25} />
          </div>

          <div>
            <h2>MediMind AI</h2>
            <span>Medical Knowledge Assistant</span>
          </div>
        </div>

        <button type="button" className="new-chat" onClick={newChat}>
          <Plus size={19} />
          New conversation
        </button>

        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>

          <div className="sidebar-item active">
            <MessageSquare size={18} />
            AI Assistant
          </div>

          <div className="sidebar-item">
            <FileText size={18} />
            Medical Knowledge
          </div>
        </div>

        <div className="sidebar-bottom">
          <ShieldCheck size={18} />
          <span>Knowledge-based AI assistant</span>
        </div>
      </aside>

      {/* Mobile sidebar overlay */}

      {sidebarOpen && isMobile && (
        <div
          className="sidebar-overlay"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* ==================================
          MAIN CONTENT
      ================================== */}

      <main className="main">
        {/* Topbar */}

        <header className="topbar">
          <button
            type="button"
            className="icon-button"
            onClick={toggleSidebar}
            aria-label={sidebarOpen ? "Close sidebar" : "Open sidebar"}
            aria-expanded={sidebarOpen}
            aria-controls="app-sidebar"
          >
            <Menu size={21} />
          </button>

          <div className="topbar-title">
            <span>Medical Assistant</span>

            <div className="online-status">
              <span className="status-dot"></span>
              AI Assistant
            </div>
          </div>

          <button
            type="button"
            className="icon-button"
            onClick={newChat}
            disabled={messages.length === 0 && !loading}
            aria-label="Clear conversation"
            title="New conversation"
          >
            <Trash2 size={19} />
          </button>
        </header>

        {/* ==================================
            CHAT CONTAINER
        ================================== */}

        <section
          className="chat-container"
          ref={chatContainerRef}
          aria-label="Chat conversation"
        >
          {/* Welcome Screen */}

          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">
                <Stethoscope size={34} />
              </div>

              <span className="welcome-tag">
                <Sparkles size={14} />
                AI POWERED MEDICAL KNOWLEDGE
              </span>

              <h1>
                Your Medical Knowledge
                <span> Assistant</span>
              </h1>

              <p>
                Ask questions and explore medical information using our
                Retrieval-Augmented Generation system.
              </p>

              <div className="suggestions">
                <h3>Try asking something</h3>

                <div className="suggestion-grid">
                  {suggestions.map((item) => (
                    <button
                      type="button"
                      key={item}
                      className="suggestion-card"
                      onClick={() => handleSendMessage(item)}
                      disabled={loading}
                    >
                      <MessageSquare size={17} />
                      <span>{item}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            /* Message List */

            <div
              className="messages"
              role="log"
              aria-live="polite"
              aria-relevant="additions"
              aria-label="Messages"
            >
              {messages.map((message) => (
                <div className={`message ${message.role}`} key={message.id}>
                  {/* Avatar */}

                  <div className="avatar">
                    {message.role === "user" ? (
                      <User size={19} />
                    ) : (
                      <Bot size={19} />
                    )}
                  </div>

                  {/* Message Content */}

                  <div className="message-content">
                    <strong>
                      {message.role === "user" ? "You" : "MediMind AI"}
                    </strong>

                    {message.role === "assistant" ? (
                      <MarkdownRenderer
                        content={message.content.replace(/^:\s*/, "")}
                      />
                    ) : (
                      <p>{message.content}</p>
                    )}

                    {/* Retrieved Sources */}

                    {message.sources.length > 0 && (
                      <div className="sources">
                        <h4>
                          <FileText size={16} />
                          Retrieved sources
                        </h4>

                        {message.sources.map((source, index) => (
                          <div
                            className="source-item"
                            key={`${message.id}-source-${index}`}
                          >
                            <FileText size={14} />

                            <span>{formatSource(source, index)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))}

              {/* Loading Indicator */}

              {loading && (
                <div className="message assistant">
                  <div className="avatar">
                    <Bot size={19} />
                  </div>

                  <div className="message-content">
                    <strong>MediMind AI</strong>

                    <p className="typing" role="status">
                      Analyzing medical knowledge...
                    </p>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        {/* ==================================
            INPUT AREA
        ================================== */}

        <div className="input-area">
          <form
            className="chat-input"
            onSubmit={(event) => {
              event.preventDefault();
              handleSendMessage();
            }}
          >
            <input
              ref={inputRef}
              type="text"
              name="question"
              placeholder="Ask your medical question..."
              value={input}
              onChange={(event) => setInput(event.target.value)}
              disabled={loading}
              autoComplete="on"
              aria-label="Enter your medical question"
            />

            <button
              type="submit"
              disabled={loading || !input.trim()}
              aria-label="Send message"
              title="Send message"
            >
              <Send size={19} />
            </button>
          </form>

          <p className="disclaimer">
            AI-generated information is for educational purposes and is not a
            substitute for professional medical advice.
          </p>
        </div>
      </main>
    </div>
  );
}

export default App;
