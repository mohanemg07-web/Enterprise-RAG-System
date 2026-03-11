/**
 * PaperQuery – ChatGPT-Style Frontend
 */

// ── State ────────────────────────────────────
const state = {
    sessionId: null,
    filename: null,
    isStreaming: false,
    isUploading: false,
    conversations: [],
};

// ── DOM Refs ─────────────────────────────────
const $ = (id) => document.getElementById(id);

const sidebar = $('sidebar');
const sidebarOverlay = $('sidebarOverlay');
const menuToggle = $('menuToggle');
const newSessionBtn = $('newSessionBtn');
const conversationList = $('conversationList');
const fileInput = $('fileInput');
const uploadStatus = $('uploadStatus');
const chatScroll = $('chatScroll');
const welcomeScreen = $('welcomeScreen');
const messagesContainer = $('messagesContainer');
const queryInput = $('queryInput');
const sendBtn = $('sendBtn');
const attachBtn = $('attachBtn');
const uploadModal = $('uploadModal');
const uploadModalText = $('uploadModalText');
const uploadProgressFill = $('uploadProgressFill');

const API_BASE = window.location.origin;

// ── Upload ───────────────────────────────────
attachBtn.addEventListener('click', () => {
    if (!state.isUploading) fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleUpload(e.target.files[0]);
});

// Drag and drop on the whole main area
document.querySelector('.main-content').addEventListener('dragover', (e) => {
    e.preventDefault();
});

document.querySelector('.main-content').addEventListener('drop', (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type === 'application/pdf') {
        handleUpload(file);
    }
});

async function handleUpload(file) {
    if (state.isUploading) return;
    state.isUploading = true;

    // Show modal
    uploadModal.classList.add('active');
    uploadProgressFill.style.width = '0%';
    uploadModalText.textContent = 'Extracting text from PDF...';

    const stages = [
        { pct: 20, text: 'Extracting text from PDF...' },
        { pct: 45, text: 'Creating semantic chunks...' },
        { pct: 70, text: 'Generating embeddings...' },
        { pct: 90, text: 'Building retrieval index...' },
    ];

    let stageIdx = 0;
    const interval = setInterval(() => {
        if (stageIdx < stages.length) {
            uploadProgressFill.style.width = stages[stageIdx].pct + '%';
            uploadModalText.textContent = stages[stageIdx].text;
            stageIdx++;
        }
    }, 900);

    try {
        const formData = new FormData();
        formData.append('file', file);

        const res = await fetch(`${API_BASE}/api/upload`, {
            method: 'POST',
            body: formData,
        });

        clearInterval(interval);

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Upload failed');
        }

        const data = await res.json();
        uploadProgressFill.style.width = '100%';
        uploadModalText.textContent = 'Ready!';

        state.sessionId = data.session_id;
        state.filename = data.filename;

        // Add to conversation list
        addConversation(data.filename);

        setTimeout(() => {
            uploadModal.classList.remove('active');
            uploadStatus.textContent = `✓ ${data.filename}`;
            enableChat();
            addMessage('assistant', `I've processed **${data.filename}** (${data.pages_extracted} pages, ${data.chunks_created} chunks in ${data.processing_time_seconds}s). What would you like to know about this paper?`);
        }, 400);

    } catch (err) {
        clearInterval(interval);
        uploadModalText.textContent = `Error: ${err.message}`;
        uploadProgressFill.style.width = '0%';
        setTimeout(() => {
            uploadModal.classList.remove('active');
        }, 2500);
    } finally {
        state.isUploading = false;
        fileInput.value = '';
    }
}

function addConversation(name) {
    const item = document.createElement('div');
    item.className = 'conversation-item active';

    const textSpan = document.createElement('span');
    textSpan.className = 'conv-text';
    textSpan.textContent = name;

    const deleteBtn = document.createElement('button');
    deleteBtn.className = 'delete-btn';
    deleteBtn.title = 'Delete conversation';
    deleteBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>';
    deleteBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        item.remove();
    });

    item.appendChild(textSpan);
    item.appendChild(deleteBtn);

    // Deactivate others
    conversationList.querySelectorAll('.conversation-item').forEach(el => el.classList.remove('active'));

    // Insert after the section label
    const label = conversationList.querySelector('.sidebar-section-label');
    if (label && label.nextSibling) {
        conversationList.insertBefore(item, label.nextSibling);
    } else {
        conversationList.appendChild(item);
    }
}

function enableChat() {
    queryInput.disabled = false;
    sendBtn.disabled = false;
    queryInput.placeholder = 'Message PaperQuery...';
    queryInput.focus();

    if (welcomeScreen) {
        welcomeScreen.style.display = 'none';
    }
}

// ── Chat ─────────────────────────────────────
sendBtn.addEventListener('click', handleSend);

queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
});

queryInput.addEventListener('input', () => {
    queryInput.style.height = 'auto';
    queryInput.style.height = Math.min(queryInput.scrollHeight, 200) + 'px';

    // Enable/disable send button based on content
    sendBtn.disabled = !queryInput.value.trim() || !state.sessionId;
});

async function handleSend() {
    const question = queryInput.value.trim();
    if (!question || !state.sessionId || state.isStreaming) return;

    addMessage('user', question);
    queryInput.value = '';
    queryInput.style.height = 'auto';
    sendBtn.disabled = true;

    const assistantRow = addMessage('assistant', '', true);

    state.isStreaming = true;
    queryInput.disabled = true;

    try {
        const res = await fetch(`${API_BASE}/api/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: state.sessionId,
                question: question,
            }),
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Query failed');
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let fullContent = '';
        let sources = [];

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    try {
                        const event = JSON.parse(line.slice(6));
                        if (event.type === 'sources') {
                            sources = event.sources || [];
                        } else if (event.type === 'token') {
                            fullContent += event.content;
                            updateMessage(assistantRow, fullContent);
                        } else if (event.type === 'error') {
                            fullContent = `⚠️ ${event.content}`;
                            updateMessage(assistantRow, fullContent);
                        } else if (event.type === 'done') {
                            if (sources.length > 0) {
                                addSources(assistantRow, sources);
                            }
                        }
                    } catch (e) { /* skip */ }
                }
            }
        }

        if (!fullContent) {
            updateMessage(assistantRow, 'No response received. Please try again.');
        }
    } catch (err) {
        updateMessage(assistantRow, `⚠️ ${err.message}`);
    } finally {
        state.isStreaming = false;
        queryInput.disabled = false;
        sendBtn.disabled = !queryInput.value.trim();
        queryInput.focus();

        const typing = assistantRow.querySelector('.typing-indicator');
        if (typing) typing.remove();
    }
}

// ── Message Rendering ────────────────────────
function addMessage(role, content, isStreaming = false) {
    const row = document.createElement('div');
    row.className = `message-row ${role}`;

    if (role === 'assistant') {
        row.innerHTML = `
            <div class="message-inner">
                <div class="message-avatar">PQ</div>
                <div class="message-text">
                    ${isStreaming ? `
                        <div class="typing-indicator">
                            <div class="typing-dot"></div>
                            <div class="typing-dot"></div>
                            <div class="typing-dot"></div>
                        </div>
                    ` : renderMarkdown(content)}
                </div>
            </div>
        `;
    } else {
        row.innerHTML = `
            <div class="message-inner">
                <div class="message-text">${escapeHtml(content)}</div>
            </div>
        `;
    }

    messagesContainer.appendChild(row);
    scrollToBottom();
    return row;
}

function updateMessage(row, content) {
    const textEl = row.querySelector('.message-text');
    const typing = textEl.querySelector('.typing-indicator');
    if (typing) typing.remove();

    const isNotFound = content.toLowerCase().includes('not found in the provided papers');
    textEl.innerHTML = `<div class="${isNotFound ? 'not-found-text' : ''}">${renderMarkdown(content)}</div>`;
    scrollToBottom();
}

function addSources(row, sources) {
    const inner = row.querySelector('.message-inner');
    const wrapper = document.createElement('div');
    wrapper.style.flex = '1';
    wrapper.style.marginLeft = '46px';

    const div = document.createElement('div');
    div.className = 'message-sources';
    sources.forEach(src => {
        const tag = document.createElement('span');
        tag.className = 'source-tag';
        tag.textContent = `📄 ${src.file} · p.${src.page}`;
        div.appendChild(tag);
    });

    wrapper.appendChild(div);
    inner.after(wrapper);
    scrollToBottom();
}

function renderMarkdown(text) {
    if (!text) return '';
    return text
        .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>')
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.+?)\*/g, '<em>$1</em>')
        .replace(/^\s*[-*]\s+(.+)$/gm, '<li>$1</li>')
        .replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>')
        .replace(/\n\n/g, '</p><p>')
        .replace(/\n/g, '<br>')
        .replace(/^(.+)$/, '<p>$1</p>');
}

function escapeHtml(text) {
    const d = document.createElement('div');
    d.textContent = text;
    return d.innerHTML;
}

function scrollToBottom() {
    requestAnimationFrame(() => {
        chatScroll.scrollTop = chatScroll.scrollHeight;
    });
}

// ── Mobile Menu ──────────────────────────────
menuToggle.addEventListener('click', () => {
    sidebar.classList.toggle('open');
    sidebarOverlay.classList.toggle('active', sidebar.classList.contains('open'));
});

sidebarOverlay.addEventListener('click', () => {
    sidebar.classList.remove('open');
    sidebarOverlay.classList.remove('active');
});

// ── New Session ──────────────────────────────
newSessionBtn.addEventListener('click', () => {
    state.sessionId = null;
    state.filename = null;

    messagesContainer.innerHTML = '';
    if (welcomeScreen) welcomeScreen.style.display = '';

    uploadStatus.textContent = '';
    queryInput.disabled = true;
    sendBtn.disabled = true;
    queryInput.value = '';
    queryInput.placeholder = 'Upload a paper first...';
});

// ── Init ─────────────────────────────────────
queryInput.placeholder = 'Upload a paper first...';
