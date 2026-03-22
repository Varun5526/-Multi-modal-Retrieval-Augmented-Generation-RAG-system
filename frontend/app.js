const API_URL = window.RAG_API_URL || window.location.origin || "http://127.0.0.1:8001";

// ── Session Management ──────────────────────────────────
let sessionId = localStorage.getItem('rag_session_id');
if (!sessionId) {
    sessionId = 'sess-' + crypto.randomUUID().slice(0, 12);
    localStorage.setItem('rag_session_id', sessionId);
}

// ── DOM Elements ────────────────────────────────────────
const chatMessages = document.getElementById('chat-messages');
const userInput    = document.getElementById('user-input');
const sendBtn      = document.getElementById('send-btn');

const uploadTxtBtn = document.getElementById('upload-txt-btn');
const uploadPdfBtn = document.getElementById('upload-pdf-btn');
const uploadUrlBtn = document.getElementById('upload-url-btn');
const uploadImgBtn = document.getElementById('upload-img-btn');
const uploadVidBtn = document.getElementById('upload-vid-btn');

const pdfInput  = document.getElementById('pdf-input');
const imgInput  = document.getElementById('img-input');
const vidInput  = document.getElementById('vid-input');

const statusDot   = document.getElementById('status-dot');
const statusLabel = document.getElementById('status-label');
const sidebarDocs = document.getElementById('sidebar-docs');

const docCountEl    = document.getElementById('doc-count');
const avgLatencyEl  = document.getElementById('avg-latency');
const queryCountEl  = document.getElementById('query-count');
const pipeStepsEl   = document.getElementById('pipe-steps');

// Search stats
const vectorHitsEl = document.getElementById('vector-hits');
const bm25HitsEl   = document.getElementById('bm25-hits');
const rerankHitsEl = document.getElementById('rerank-hits');
const vectorBar    = document.getElementById('vector-bar');
const bm25Bar      = document.getElementById('bm25-bar');
const rerankBar    = document.getElementById('rerank-bar');

// Agent dots & latencies
const agentEls = {
    retrieval: { dot: document.getElementById('agent-retrieval-dot'), ms: document.getElementById('agent-retrieval-ms') },
    code:      { dot: document.getElementById('agent-code-dot'),      ms: document.getElementById('agent-code-ms') },
    math:      { dot: document.getElementById('agent-math-dot'),      ms: document.getElementById('agent-math-ms') },
};

// Modal Elements
const modal       = document.getElementById('textInputModal');
const modalTitle  = document.getElementById('textInputTitle');
const modalInput  = document.getElementById('textInputField');
const modalCancel = document.getElementById('textInputCancel');
const modalSubmit = document.getElementById('textInputSubmit');

// ── Stats tracking ──────────────────────────────────────
let totalLatency = 0;
let queryCount   = 0;

// ── Modal handling ──────────────────────────────────────
let modalSubmitCallback = null;

function promptInput(title, placeholder, callback) {
    modalTitle.innerText = title;
    modalInput.placeholder = placeholder;
    modalInput.value = '';
    modalSubmitCallback = callback;
    modal.showModal();
}

modalCancel.addEventListener('click', () => modal.close());
modalSubmit.addEventListener('click', () => {
    const val = modalInput.value.trim();
    if (modalSubmitCallback && val) {
        modalSubmitCallback(val);
        modal.close();
    }
});
// Close modal on Escape
modal.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') modal.close();
});

// ── History ─────────────────────────────────────────────
async function loadHistory() {
    try {
        const res = await fetch(`${API_URL}/history/${sessionId}`);
        if (!res.ok) return;
        const data = await res.json();
        if (data.messages && data.messages.length > 0) {
            chatMessages.innerHTML = '';
            data.messages.forEach(msg => {
                appendMessage(msg.content, msg.role === 'user' ? 'user' : 'assistant');
            });
        } else {
            showWelcome();
        }
    } catch {
        showWelcome();
    }
}

async function loadStats() {
    try {
        const res = await fetch(`${API_URL}/stats`);
        if (!res.ok) return;
        const data = await res.json();
        
        if (docCountEl && data.total_docs !== undefined) {
            docCountEl.innerText = data.total_docs;
        }

        if (sidebarDocs && data.sources) {
            sidebarDocs.innerHTML = '';
            data.sources.forEach(src => {
                const div = document.createElement('div');
                div.className = 'sidebar-doc';
                div.innerHTML = `
                    <div class="doc-icon small">📄</div>
                    <div class="doc-info">
                        <div class="doc-name">${src}</div>
                    </div>
                `;
                sidebarDocs.appendChild(div);
            });
        }
    } catch (e) {
        console.warn('Failed to load stats:', e);
    }
}

function showWelcome() {
    appendMessage(
        "Welcome! I'm your RAG-powered assistant. Upload documents to the knowledge base using the sidebar, then ask me anything about them.",
        'assistant', 'system'
    );
}

// ── Send Message ────────────────────────────────────────
let isSending = false;

async function sendMessage(text) {
    if (isSending) return;
    text = text || userInput.value.trim();
    if (!text) return;

    isSending = true;
    sendBtn.style.opacity = '0.5';
    sendBtn.style.pointerEvents = 'none';
    userInput.value = '';

    appendMessage(text, 'user');

    const loadingId = addLoadingIndicator();
    const startTime = Date.now();

    // Animate pipeline
    animatePipeline('running');

    try {
        const response = await fetch(`${API_URL}/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question: text, session_id: sessionId })
        });

        const data = await response.json();
        const latency = Date.now() - startTime;
        removeLoadingIndicator(loadingId);

        // Update stats
        queryCount++;
        totalLatency += latency;
        if (queryCountEl) queryCountEl.innerText = queryCount;
        if (avgLatencyEl) avgLatencyEl.innerText = `${Math.round(totalLatency / queryCount)}ms`;

        if (data.answer) {
            const agentName = data.agent || "retrieval_agent";
            const agentLabel = agentName.replaceAll("_", " ");
            appendMessage(data.answer, 'assistant', agentLabel, latency, data.sources || []);
            
            // Update agent activity
            const agentKey = agentName.replace('_agent', '');
            activateAgent(agentKey, latency);
            animatePipeline('done', agentKey);

            // Update search pipeline metrics if available
            if (data.metrics) {
                updateSearchPipeline(data.metrics);
            }
        } else {
            appendMessage("Sorry, I encountered an error processing your request.", 'assistant');
            animatePipeline('idle');
        }
    } catch (error) {
        removeLoadingIndicator(loadingId);
        appendMessage("Unable to connect to the backend. Is the API server running?", 'assistant');
        animatePipeline('idle');
    } finally {
        isSending = false;
        sendBtn.style.opacity = '1';
        sendBtn.style.pointerEvents = 'auto';
    }
}

// ── File Upload Handler ─────────────────────────────────
async function handleFileUpload(file, endpoint) {
    if (!file) return;
    showStatus(`Uploading ${file.name}...`, 'processing');
    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch(`${API_URL}/${endpoint}`, { method: 'POST', body: formData });
        const result = await res.json();
        if (res.ok) {
            showStatus(`Processing ${file.name}...`, 'processing');
            if (result.document_id) pollUploadStatus(result.document_id, file.name);
        } else {
            showStatus(result.detail || 'Upload failed', 'error');
        }
    } catch {
        showStatus('Upload failed — is the API running?', 'error');
    }
}

// ── Sidebar Upload Buttons ──────────────────────────────
uploadTxtBtn.addEventListener('click', () => {
    promptInput("Inject Plain Text", "Paste text content to index…", async (content) => {
        showStatus("Injecting text…", 'processing');
        try {
            const res = await fetch(`${API_URL}/upload`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ content })
            });
            const data = await res.json();
            if (res.ok) {
                showStatus("Text queued for processing", 'processing');
                if (data.document_id) pollUploadStatus(data.document_id, "Text Snippet");
            } else { showStatus("Injection failed", 'error'); }
        } catch { showStatus("Connection failed", 'error'); }
    });
});

uploadUrlBtn.addEventListener('click', () => {
    promptInput("Scrape Website URL", "https://example.com/article", async (url) => {
        showStatus("Scraping URL…", 'processing');
        try {
            const res = await fetch(`${API_URL}/upload-url`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url })
            });
            const result = await res.json();
            if (res.ok) {
                showStatus("URL scraped, processing…", 'processing');
                let label;
                try { label = new URL(url).hostname; } catch { label = url.slice(0, 30); }
                if (result.document_id) pollUploadStatus(result.document_id, label);
            } else {
                showStatus(result.detail || "Scrape failed", 'error');
            }
        } catch { showStatus("Connection failed", 'error'); }
    });
});

uploadPdfBtn.addEventListener('click', () => pdfInput.click());
pdfInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFileUpload(e.target.files[0], 'upload-pdf');
    e.target.value = '';
});

uploadImgBtn.addEventListener('click', () => imgInput.click());
imgInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFileUpload(e.target.files[0], 'upload-image');
    e.target.value = '';
});

uploadVidBtn.addEventListener('click', () => vidInput.click());
vidInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFileUpload(e.target.files[0], 'upload-video');
    e.target.value = '';
});

// ── Quick Prompts ───────────────────────────────────────
document.querySelectorAll('.quick-prompt').forEach(chip => {
    chip.addEventListener('click', () => {
        const prompt = chip.getAttribute('data-prompt');
        if (prompt) sendMessage(prompt);
    });
});

// ── Upload Polling ──────────────────────────────────────
async function pollUploadStatus(documentId, filename) {
    const maxAttempts = 40;
    let attempt = 0;

    const poll = async () => {
        attempt++;
        try {
            const res = await fetch(`${API_URL}/upload-status/${documentId}`);
            const data = await res.json();

            if (data.status === "completed") {
                showStatus(`${filename} indexed (${data.chunk_count} chunks)`, 'ready');
                addFileToSidebar(filename, 'ready');
                loadStats();
            } else if (data.status === "failed") {
                showStatus(`Failed: ${data.error || "Unknown error"}`, 'error');
                addFileToSidebar(filename, 'error');
            } else if (attempt < maxAttempts) {
                showStatus(`Processing ${filename}…`, 'processing');
                setTimeout(poll, 3000);
            } else {
                showStatus(`Timeout waiting for ${filename}`, 'error');
            }
        } catch {
            if (attempt < maxAttempts) setTimeout(poll, 3000);
        }
    };
    setTimeout(poll, 2000);
}

// ── UI Helpers ──────────────────────────────────────────
function appendMessage(text, sender, agent = null, latency = null, sources = []) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `msg ${sender}`;

    const avatar = document.createElement('div');
    avatar.className = `avatar avatar-${sender === 'user' ? 'user' : 'ai'}`;
    avatar.innerText = sender === 'user' ? 'V' : 'AI';
    msgDiv.appendChild(avatar);

    const contentDiv = document.createElement('div');
    contentDiv.style.flex = '1';
    contentDiv.style.minWidth = '0';

    const bubble = document.createElement('div');
    bubble.className = `bubble bubble-${sender === 'user' ? 'user' : 'ai'}`;

    // Basic markdown rendering
    let html = text
        .replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>')
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*(.+?)\*\*/g, '<strong style="color:#AFA9EC;font-weight:500;">$1</strong>')
        .replace(/\n\n/g, '<br><br>')
        .replace(/\n/g, '<br>');
    bubble.innerHTML = html;
    contentDiv.appendChild(bubble);

    if (sender === 'assistant' && (agent || sources.length)) {
        if (sources.length > 0) {
            const chips = document.createElement('div');
            chips.className = 'source-chips';
            sources.slice(0, 4).forEach(src => {
                const chip = document.createElement('div');
                chip.className = 'chip';
                chip.innerText = typeof src === 'string' ? src : src.source || 'document';
                chips.appendChild(chip);
            });
            contentDiv.appendChild(chips);
        }

        if (agent && agent !== 'system') {
            const meta = document.createElement('div');
            meta.className = 'meta-tag';
            meta.innerHTML = `<div class="dot"></div>${agent.toLowerCase()}${latency ? ` · ${latency}ms` : ''}`;
            contentDiv.appendChild(meta);
        }
    }

    msgDiv.appendChild(contentDiv);
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addLoadingIndicator() {
    const id = 'load-' + Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.id = id;
    msgDiv.className = 'msg';

    const avatar = document.createElement('div');
    avatar.className = 'avatar avatar-ai';
    avatar.innerText = 'AI';

    const contentDiv = document.createElement('div');
    const bubble = document.createElement('div');
    bubble.className = 'bubble bubble-ai';
    bubble.innerHTML = `
        <div style="font-size:12px;color:rgba(255,255,255,0.4);margin-bottom:6px;">routing query…</div>
        <div class="typing"><span></span><span></span><span></span></div>
    `;

    contentDiv.appendChild(bubble);
    msgDiv.appendChild(avatar);
    msgDiv.appendChild(contentDiv);

    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return id;
}

function removeLoadingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

// ── Status & Sidebar Updates ────────────────────────────
function showStatus(text, type) {
    if (statusLabel) statusLabel.innerText = text;
    if (statusDot) {
        statusDot.className = 'status-dot';
        if (type === 'error')      statusDot.classList.add('offline');
        else if (type === 'ready') statusDot.classList.add('online');
        // 'processing' keeps default yellow
    }
    if (type === 'ready') statusLabel.style.color = '#5DCAA5';
    else if (type === 'error') statusLabel.style.color = '#fc8181';
    else statusLabel.style.color = 'rgba(255,255,255,0.5)';
}

function addFileToSidebar(filename, status) {
    if (!sidebarDocs) return;
    const item = document.createElement('div');
    item.className = 'doc-item';
    const dotClass = status === 'ready' ? 'dot-green' : status === 'error' ? 'dot-amber' : 'dot-blue';
    item.innerHTML = `<div class="doc-dot ${dotClass}"></div><div class="doc-label">${filename}</div><div class="doc-size">NEW</div>`;
    sidebarDocs.appendChild(item);
}

function incrementDocCount() {
    if (!docCountEl) return;
    const current = parseInt(docCountEl.innerText.replace(/\D/g, '')) || 0;
    docCountEl.innerText = current + 1;
}

// ── Agent Activity ──────────────────────────────────────
const AGENT_COLORS = {
    retrieval: '#534AB7',
    code:      '#1D9E75',
    math:      '#378ADD',
};

function activateAgent(agentKey, ms) {
    const el = agentEls[agentKey];
    if (!el || !el.dot || !el.ms) return;

    const color = AGENT_COLORS[agentKey] || '#534AB7';
    el.dot.style.background = color;
    el.dot.style.boxShadow = `0 0 5px ${color}`;
    el.ms.innerText = `${ms}ms`;

    setTimeout(() => {
        el.dot.style.background = 'rgba(255,255,255,0.15)';
        el.dot.style.boxShadow = 'none';
        el.ms.innerText = 'idle';
    }, 8000);
}

// ── Pipeline Animation ──────────────────────────────────
function animatePipeline(state, agentKey = 'retrieval') {
    const steps = pipeStepsEl ? pipeStepsEl.querySelectorAll('.pipe-step') : [];
    if (!steps.length) return;

    const labels = ['Cache check', 'Router', 'Hybrid search', 'Generate', 'Verify'];

    steps.forEach((step, i) => {
        const num = step.querySelector('.pipe-num');
        const ok  = step.querySelector('.pipe-ok');

        if (state === 'running') {
            if (i <= 2) { num.className = 'pipe-num pn-done'; ok.innerText = '✓'; ok.style.color = '#5DCAA5'; }
            else if (i === 3) { num.className = 'pipe-num pn-active'; ok.innerText = '···'; ok.style.color = '#AFA9EC'; }
            else { num.className = 'pipe-num pn-idle'; ok.innerText = '–'; ok.style.color = 'rgba(255,255,255,0.15)'; }
        } else if (state === 'done') {
            num.className = 'pipe-num pn-done';
            if (i === 1) ok.innerText = agentKey;
            else if (i === 2 && agentKey === 'retrieval') ok.innerText = 'RRF';
            else ok.innerText = '✓';
            ok.style.color = '#5DCAA5';
        } else {
            num.className = 'pipe-num pn-idle';
            ok.innerText = '–';
            ok.style.color = 'rgba(255,255,255,0.15)';
        }
    });
}

// ── Search Pipeline Updates ─────────────────────────────
function updateSearchPipeline(metrics) {
    const v = metrics.vector_hits || 0;
    const b = metrics.bm25_hits || 0;
    const r = metrics.rerank_hits || 0;

    if (vectorHitsEl) vectorHitsEl.innerText = v;
    if (bm25HitsEl)   bm25HitsEl.innerText = b;
    if (rerankHitsEl) rerankHitsEl.innerText = r;

    // Bar fills (max 20 for scaling)
    if (vectorBar) vectorBar.style.width = Math.min(100, (v / 20) * 100) + '%';
    if (bm25Bar)   bm25Bar.style.width   = Math.min(100, (b / 15) * 100) + '%';
    if (rerankBar) rerankBar.style.width = Math.min(100, (r / 5) * 100) + '%';
    
    // Fallback status
    const searchHeader = document.querySelector('.card-header h3');
    if (searchHeader) {
        if (v === 0 && b === 0) {
            searchHeader.innerHTML = 'Search pipeline <span style="font-size:0.7em; color:#AFA9EC; margin-left:10px;">(fallback active)</span>';
        } else {
            searchHeader.innerHTML = 'Search pipeline';
        }
    }
}


// ── Health Check ────────────────────────────────────────
async function checkHealth() {
    try {
        const res = await fetch(`${API_URL}/health`);
        if (res.ok) {
            const data = await res.json();
            showStatus('All systems online', 'ready');
        } else {
            showStatus('API degraded', 'error');
        }
    } catch {
        showStatus('API offline', 'error');
    }
}

// ── Event Listeners ─────────────────────────────────────
sendBtn.addEventListener('click', () => sendMessage());
userInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

// Make send button keyboard-accessible
sendBtn.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        sendMessage();
    }
});

// ── Startup ─────────────────────────────────────────────
checkHealth();
loadHistory();
loadStats();
setInterval(checkHealth, 30000);
setInterval(loadStats, 10000);

