const API_BASE = window.location.origin;

const startBtn = document.getElementById('start-btn');
const progressText = document.getElementById('progress-text');
const progressFill = document.getElementById('progress-fill');
const statsContainer = document.getElementById('stats-container');
const recapBox = document.getElementById('animation-container');

function showScreen(id) {
    document.querySelectorAll('.screen').forEach((s) => s.classList.remove('active'));
    document.getElementById(id).classList.add('active');
}

let availablePhotos = [];
async function loadPhotoList() {
    try {
        const res = await fetch(`${API_BASE}/api/photos`);
        const data = await res.json();
        availablePhotos = data.photos || [];
        startBtn.disabled = availablePhotos.length === 0;
        if (availablePhotos.length === 0) {
            document.querySelector('.info-box p').textContent =
                '⚠️ Папка data/test пуста — положите туда фото.';
        }
    } catch (e) {
        console.error('Не удалось получить список фото:', e);
    }
}
loadPhotoList();

startBtn.addEventListener('click', async () => {
    if (availablePhotos.length < 3) {
        alert('Нужно минимум 3 фото в data/test');
        return;
    }
    showScreen('processing-screen');
    const photoIds = availablePhotos.slice(0, 30);

    try {
        const response = await fetch(`${API_BASE}/api/tasks`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ photo_ids: photoIds }),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        pollStatus(data.task_id);
    } catch (error) {
        console.error('Ошибка запуска задачи:', error);
        alert('Не удалось связаться с бэкендом.');
        showScreen('upload-screen');
    }
});

async function pollStatus(taskId) {
    const pollInterval = setInterval(async () => {
        try {
            const response = await fetch(`${API_BASE}/api/tasks/${taskId}`);
            const state = await response.json();

            progressFill.style.width = `${state.progress}%`;
            progressText.textContent =
                state.status === 'queued' ? 'В очереди...' : 'Обработка изображений...';

            if (state.status === 'done') {
                clearInterval(pollInterval);
                renderResults(state);
                renderRecap(state.results || []);
                showScreen('result-screen');
            } else if (state.status === 'failed' || !state) {
                clearInterval(pollInterval);
                alert('Ошибка обработки задачи.');
                showScreen('upload-screen');
            }
        } catch (error) {
            console.error('Ошибка поллинга:', error);
        }
    }, 1500);
}

function renderResults(state) {
    statsContainer.innerHTML = '';
    const results = state.results || [];
    const failed = state.failed_photos || [];
    const total = results.length + failed.length;
    const avgRed = results.length
        ? (results.reduce((s, r) => s + (r.red_score || 0), 0) / results.length).toFixed(2)
        : 'N/A';

    [
        { label: 'Обработано фото', value: total },
        { label: 'Средний red_score', value: avgRed },
        { label: 'Ошибок', value: failed.length },
    ].forEach((stat) => {
        const card = document.createElement('div');
        card.className = 'stat-card';
        card.innerHTML = `<div class="stat-value">${stat.value}</div><div class="stat-label">${stat.label}</div>`;
        statsContainer.appendChild(card);
    });
}

function renderRecap(results) {
    const photoIds = results.map((r) => r.photo_id);
    if (!photoIds.length) {
        recapBox.innerHTML = '🎬 Нет фото для показа';
        return;
    }

    let idx = 0;
    recapBox.classList.add('recap-active');
    recapBox.innerHTML = `
        <div class="recap-slide">
            <img class="recap-img" alt="">
            <div class="recap-counter"></div>
            <div class="recap-progress"><div class="recap-progress-fill"></div></div>
            <div class="recap-hint">⏸ тап — дальше · слева — назад</div>
        </div>
    `;

    const img = recapBox.querySelector('.recap-img');
    const counter = recapBox.querySelector('.recap-counter');
    const fill = recapBox.querySelector('.recap-progress-fill');

    function show(i) {
        idx = Math.max(0, Math.min(photoIds.length - 1, i));
        img.style.opacity = 0;
        setTimeout(() => {
            img.src = `${API_BASE}/photos/${photoIds[idx]}`;
            img.onload = () => (img.style.opacity = 1);
            counter.textContent = `${idx + 1} / ${photoIds.length}`;
            fill.style.width = `${((idx + 1) / photoIds.length) * 100}%`;
        }, 180);
    }

    recapBox.addEventListener('click', (e) => {
        const rect = recapBox.getBoundingClientRect();
        const isRight = e.clientX - rect.left > rect.width / 2;
        show(isRight ? idx + 1 : idx - 1);
    });

    show(0);
}

document.getElementById('reset-btn').addEventListener('click', () => {
    progressFill.style.width = '0%';
    recapBox.classList.remove('recap-active');
    recapBox.innerHTML = '🎬 Место для анимированного Recap';
    showScreen('upload-screen');
});
