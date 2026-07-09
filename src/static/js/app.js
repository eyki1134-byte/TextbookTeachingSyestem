/**
 * RAG Multi-Agent Teaching System — Frontend Application
 *
 * Handles all client-side logic: chat, evaluation, document management,
 * user profiles, and system status.
 */

// ============================================================
// Config
// ============================================================
const API_BASE = '/api/v1';
let currentAgent = null; // null = auto-routing
let currentSession = 'default';
let isProcessing = false;

// ============================================================
// Init
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
    setupMarked();
    setupEventListeners();
    checkHealth();
    loadIndexStatus();
});

function setupMarked() {
    if (typeof marked !== 'undefined') {
        marked.setOptions({
            breaks: true,
            gfm: true,
        });
        // Setup highlight.js
        if (typeof hljs !== 'undefined') {
            marked.setOptions({
                highlight: function(code, lang) {
                    if (lang && hljs.getLanguage(lang)) {
                        return hljs.highlight(code, { language: lang }).value;
                    }
                    return hljs.highlightAuto(code).value;
                }
            });
        }
    }
}

// ============================================================
// Event Listeners
// ============================================================

function setupEventListeners() {
    // Agent selector (sidebar)
    document.querySelectorAll('.agent-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.agent-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentAgent = btn.dataset.agent;
            document.getElementById('chat-agent-select').value = currentAgent;
        });
    });

    // Chat agent select (input area)
    document.getElementById('chat-agent-select').addEventListener('change', (e) => {
        currentAgent = e.target.value || null;
        document.querySelectorAll('.agent-btn').forEach(b => b.classList.remove('active'));
        if (currentAgent) {
            const btn = document.querySelector(`.agent-btn[data-agent="${currentAgent}"]`);
            if (btn) btn.classList.add('active');
        }
    });

    // Send message
    document.getElementById('btn-send').addEventListener('click', sendMessage);
    document.getElementById('chat-input').addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // New session
    document.getElementById('btn-new-session').addEventListener('click', () => {
        currentSession = 'session_' + Date.now();
        document.getElementById('session-id').value = currentSession;
        document.getElementById('chat-messages').innerHTML = '';
        addWelcomeMessage();
    });

    // Session input
    document.getElementById('session-id').addEventListener('change', (e) => {
        currentSession = e.target.value || 'default';
    });

    // Tab switching
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.getElementById('tab-' + btn.dataset.tab).classList.add('active');

            // Load data for specific tabs
            if (btn.dataset.tab === 'docs') loadIndexStatus();
        });
    });

    // Evaluate button
    document.getElementById('btn-evaluate').addEventListener('click', runEvaluation);

    // Build index button
    document.getElementById('btn-build-index').addEventListener('click', buildIndex);

    // Load profile button
    document.getElementById('btn-load-profile').addEventListener('click', loadUserProfile);
}

// ============================================================
// Health & Status
// ============================================================

async function checkHealth() {
    try {
        const resp = await fetch(`${API_BASE}/health`);
        const data = await resp.json();
        updateStatusDot('status-index', true);
        updateStatusDot('status-redis', data.redis_connected);
        document.getElementById('stat-index').textContent = data.index_loaded ? '✅ 已加载' : '⚠️ 未加载';
        document.getElementById('stat-redis').textContent = data.redis_connected ? '✅ 已连接' : '⚠️ 未连接';
    } catch (e) {
        updateStatusDot('status-index', false);
        updateStatusDot('status-redis', false);
    }
}

function updateStatusDot(id, online) {
    const el = document.getElementById(id);
    if (online) { el.classList.add('online'); }
    else { el.classList.remove('online'); }
}

// ============================================================
// Chat
// ============================================================

async function sendMessage() {
    if (isProcessing) return;

    const input = document.getElementById('chat-input');
    const message = input.value.trim();
    if (!message) return;

    isProcessing = true;
    input.value = '';
    document.getElementById('btn-send').disabled = true;

    // Remove welcome message if present
    const welcome = document.querySelector('.welcome-message');
    if (welcome) welcome.remove();

    // Add user message
    addMessage('user', message);

    // Add loading indicator
    const loadingId = addLoadingIndicator();

    try {
        const agentType = document.getElementById('chat-agent-select').value || undefined;
        const resp = await fetch(`${API_BASE}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: message,
                session_id: currentSession,
                user_id: 'web_user',
                agent_type: agentType || undefined,
            }),
        });
        const data = await resp.json();

        // Remove loading
        removeLoadingIndicator(loadingId);

        if (data.success) {
            addMessage('assistant', data.message, data.retrieved_docs, data.agent_type);
        } else {
            addMessage('assistant', '❌ 出错了：' + (data.detail || '未知错误'), [], null);
        }
    } catch (e) {
        removeLoadingIndicator(loadingId);
        addMessage('assistant', '❌ 网络错误：' + e.message, [], null);
    }

    isProcessing = false;
    document.getElementById('btn-send').disabled = false;
    document.getElementById('chat-input').focus();
}

function sendQuick(question) {
    document.getElementById('chat-input').value = question;
    // Switch to chat tab
    document.querySelector('.tab-btn[data-tab="chat"]').click();
    sendMessage();
}

function addMessage(role, content, retrievedDocs, agentType) {
    const container = document.getElementById('chat-messages');
    const div = document.createElement('div');
    div.className = `message ${role}`;

    const avatarIcon = role === 'user' ? '👤' : (agentType === 'coder' ? '💻' : agentType === 'evaluator' ? '📝' : '🤖');

    let contentHtml = '';
    if (role === 'assistant') {
        // Render markdown
        contentHtml = typeof marked !== 'undefined' ? marked.parse(content) : escapeHtml(content);

        // Add retrieved docs
        if (retrievedDocs && retrievedDocs.length > 0) {
            contentHtml += '<details class="source-list"><summary>📚 检索来源 (' + retrievedDocs.length + ' 篇)</summary>';
            retrievedDocs.forEach((doc, i) => {
                const source = doc.source || (doc.metadata && doc.metadata.file_name) || '未知来源';
                const score = doc.rrf_score || doc.score || 0;
                const text = (doc.content || '').substring(0, 200);
                contentHtml += `<div class="source-item">
                    <span class="source-score">📄 ${source} (相关度: ${(score*100).toFixed(0)}%)</span>
                    <div class="source-content">${escapeHtml(text)}...</div>
                </div>`;
            });
            contentHtml += '</details>';
        }
    } else {
        contentHtml = escapeHtml(content);
    }

    div.innerHTML = `
        <div class="message-avatar">${avatarIcon}</div>
        <div class="message-content">${contentHtml}</div>
    `;
    container.appendChild(div);

    // Scroll to bottom
    container.scrollTop = container.scrollHeight;

    // Highlight code blocks
    if (typeof hljs !== 'undefined' && role === 'assistant') {
        div.querySelectorAll('pre code').forEach(block => hljs.highlightElement(block));
    }
}

function addLoadingIndicator() {
    const container = document.getElementById('chat-messages');
    const div = document.createElement('div');
    const id = 'loading-' + Date.now();
    div.id = id;
    div.className = 'message assistant';
    div.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="typing-indicator">
                <span></span><span></span><span></span>
            </div>
        </div>
    `;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
    return id;
}

function removeLoadingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function addWelcomeMessage() {
    const container = document.getElementById('chat-messages');
    const div = document.createElement('div');
    div.className = 'welcome-message';
    div.innerHTML = `
        <div class="welcome-icon">🎓</div>
        <h2>欢迎使用 RAG 多智能体教学系统</h2>
        <p>基于 LangGraph 构建，集知识检索、内容讲解、代码生成与习题测评于一体</p>
        <div class="quick-actions">
            <span>试试问我：</span>
            <button class="quick-btn" onclick="sendQuick('什么是软件工程？')">什么是软件工程？</button>
            <button class="quick-btn" onclick="sendQuick('请写一个Python排序算法')">Python排序算法</button>
            <button class="quick-btn" onclick="sendQuick('给我出几道软件测试的题目')">出测试题</button>
        </div>
    `;
    container.appendChild(div);
}

// ============================================================
// Evaluation
// ============================================================

async function runEvaluation() {
    const query = document.getElementById('eval-query').value.trim();
    const response = document.getElementById('eval-response').value.trim();
    const agentType = document.getElementById('eval-agent-type').value;

    if (!query || !response) {
        alert('请填写原始问题和 Agent 回答');
        return;
    }

    const btn = document.getElementById('btn-evaluate');
    btn.disabled = true;
    btn.textContent = '评测中...';

    const resultDiv = document.getElementById('eval-result');
    resultDiv.classList.remove('hidden');
    resultDiv.innerHTML = '<div class="loading">正在评测...</div>';

    try {
        const resp = await fetch(`${API_BASE}/evaluate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, response, agent_type: agentType }),
        });
        const data = await resp.json();

        let html = `<div class="eval-overall">${data.normalized_score.toFixed(2)} / 5.0</div>`;
        html += '<div class="eval-dimensions">';
        data.dimension_scores.forEach(ds => {
            const pct = (ds.score / ds.max_score * 100).toFixed(0);
            html += `
                <div class="eval-dim">
                    <span class="eval-dim-name">${ds.dimension}</span>
                    <div class="eval-dim-bar"><div class="eval-dim-fill" style="width:${pct}%"></div></div>
                    <span class="eval-dim-score">${ds.score.toFixed(1)}/${ds.max_score}</span>
                </div>
            `;
        });
        html += '</div>';
        html += `<div class="eval-summary"><strong>总结：</strong>${escapeHtml(data.summary)}</div>`;
        if (data.recommendations && data.recommendations.length > 0) {
            html += '<div class="eval-summary" style="margin-top:8px"><strong>建议：</strong><ul>' +
                data.recommendations.map(r => `<li>${escapeHtml(r)}</li>`).join('') + '</ul></div>';
        }
        resultDiv.innerHTML = html;
    } catch (e) {
        resultDiv.innerHTML = `<div class="loading" style="color:var(--danger)">评测失败: ${e.message}</div>`;
    }

    btn.disabled = false;
    btn.textContent = '开始评测';
}

// ============================================================
// Document Management
// ============================================================

async function loadIndexStatus() {
    const statusDiv = document.getElementById('docs-status');
    try {
        const resp = await fetch(`${API_BASE}/index/status`);
        const data = await resp.json();

        if (data.indexed) {
            statusDiv.innerHTML = `
                <div class="docs-grid">
                    <div class="docs-card"><div class="num">${data.num_child_chunks}</div><div class="label">Child Chunks</div></div>
                    <div class="docs-card"><div class="num">${data.num_parent_chunks}</div><div class="label">Parent Chunks</div></div>
                    <div class="docs-card"><div class="num">${data.num_documents}</div><div class="label">文档文件</div></div>
                    <div class="docs-card"><div class="num">${data.embedding_dimension}d</div><div class="label">嵌入维度</div></div>
                </div>
            `;
            document.getElementById('stat-chunks').textContent = `${data.num_child_chunks} chunks`;
        } else {
            statusDiv.innerHTML = '<p style="color:var(--warning)">⚠️ 索引未构建。点击下方按钮构建索引。</p>';
            document.getElementById('stat-chunks').textContent = '未构建';
        }
    } catch (e) {
        statusDiv.innerHTML = `<p style="color:var(--danger)">加载失败: ${e.message}</p>`;
    }
}

async function buildIndex() {
    const btn = document.getElementById('btn-build-index');
    const progress = document.getElementById('build-progress');

    btn.disabled = true;
    btn.textContent = '⏳ 构建中...';
    progress.classList.remove('hidden');
    progress.innerHTML = '正在处理文档并构建索引，请稍候...';

    try {
        const resp = await fetch(`${API_BASE}/index/build`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ force_rebuild: true }),
        });
        const data = await resp.json();

        if (data.indexed) {
            progress.innerHTML = `✅ 索引构建成功！${data.num_child_chunks} chunks, ${data.num_parent_chunks} parents, ${data.num_documents} docs`;
            loadIndexStatus();
            checkHealth();
        } else {
            progress.innerHTML = `<span style="color:var(--danger)">❌ 构建失败: ${data.detail || '未知错误'}</span>`;
        }
    } catch (e) {
        progress.innerHTML = `<span style="color:var(--danger)">❌ 请求失败: ${e.message}</span>`;
    }

    btn.disabled = false;
    btn.textContent = '🔄 重建索引';
}

// ============================================================
// User Profile
// ============================================================

async function loadUserProfile() {
    const userId = document.getElementById('profile-user-id').value.trim();
    if (!userId) { alert('请输入用户 ID'); return; }

    const resultDiv = document.getElementById('profile-result');
    resultDiv.classList.remove('hidden');
    resultDiv.innerHTML = '<div class="loading">加载中...</div>';

    try {
        const resp = await fetch(`${API_BASE}/user/${encodeURIComponent(userId)}`);
        const data = await resp.json();

        let html = `<div class="profile-header">👤 用户：${escapeHtml(data.user_id)}</div>`;

        if (data.learning_topics && Object.keys(data.learning_topics).length > 0) {
            html += '<div class="topic-list">';
            Object.entries(data.learning_topics).forEach(([topic, mastery]) => {
                html += `<div class="topic-item">
                    <span>${escapeHtml(topic)}</span>
                    <span class="topic-mastery">掌握度: ${(mastery*100).toFixed(0)}%</span>
                </div>`;
            });
            html += '</div>';
        } else {
            html += '<p style="color:var(--text-muted)">暂无学习记录</p>';
        }

        html += `<div class="profile-stats">
            <div class="profile-stat"><div class="num">${data.completed_exercises || 0}</div><div class="label">已完成练习</div></div>
            <div class="profile-stat"><div class="num">${data.error_count || 0}</div><div class="label">错误记录</div></div>
            <div class="profile-stat"><div class="num">${data.last_active ? formatDate(data.last_active) : 'N/A'}</div><div class="label">最近活跃</div></div>
        </div>`;

        resultDiv.innerHTML = html;
    } catch (e) {
        resultDiv.innerHTML = `<p style="color:var(--danger)">加载失败: ${e.message}</p>`;
    }
}

// ============================================================
// Helpers
// ============================================================

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatDate(isoStr) {
    try {
        const d = new Date(isoStr);
        return d.toLocaleDateString('zh-CN');
    } catch (e) {
        return isoStr;
    }
}
