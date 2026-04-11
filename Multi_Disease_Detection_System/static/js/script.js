function normalizeRiskClass(message) {
    return /high risk/i.test(message) ? 'high-risk' : 'low-risk';
}

function hideToast(toast) {
    if (!toast) return;
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 260);
}

function showToast(message, type = 'success', durationMs = 3000) {
    const root = document.getElementById('toast-root');
    if (!root || !message) return null;

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `
        <div class="toast-content">
            <strong>${message}</strong>
        </div>
        <button type="button" class="toast-close" aria-label="Dismiss">&times;</button>
    `;
    root.appendChild(toast);

    requestAnimationFrame(() => toast.classList.add('show'));

    const closeBtn = toast.querySelector('.toast-close');
    closeBtn.addEventListener('click', () => hideToast(toast));
    window.setTimeout(() => hideToast(toast), durationMs);
    return toast;
}

function showPageResult() {
    const result = document.querySelector('[data-auto-toast]');
    if (!result) return;
    const message = result.getAttribute('data-message');
    const type = result.getAttribute('data-type') || 'success';
    showToast(message, type, 3000);
}

async function loadDashboardData() {
    try {
        const historyRes = await fetch('/api/history?limit=10');
        const history = await historyRes.json();
        updateHistory(history.data);
        if (history.data.length > 0) {
            updateRiskChart(history.data);
        }
    } catch (error) {
        console.error('Dashboard load error:', error);
        const recent = document.querySelector('.recent-section');
        if (recent) recent.innerHTML = '<p>No data available. Make some predictions!</p>';
    }
}

function updateHistory(history) {
    const tbody = document.querySelector('.recent-table tbody');
    if (!tbody) return;
    tbody.innerHTML = '';
    history.forEach(pred => {
        const riskLabel = pred.prediction === 1 ? 'High Risk' : 'Low Risk';
        const badgeClass = pred.prediction === 1 ? 'high-risk' : 'low-risk';
        const row = `
            <tr>
                <td>${pred.disease.replace('_', ' ').toUpperCase()}</td>
                <td>${new Date(pred.created_at).toLocaleDateString()}</td>
                <td><span class="badge ${badgeClass}">${riskLabel}</span></td>
                <td>${(pred.probability * 100).toFixed(1)}%</td>
            </tr>
        `;
        tbody.innerHTML += row;
    });
}

function updateRiskChart(history) {
    const ctx = document.getElementById('riskChart')?.getContext('2d');
    if (!ctx || typeof Chart === 'undefined') return;

    const diabetesHigh = history.filter(p => p.disease === 'diabetes' && p.prediction === 1).length;
    const heartHigh = history.filter(p => p.disease === 'heart_disease' && p.prediction === 1).length;
    const parkinsonsHigh = history.filter(p => p.disease === 'parkinsons' && p.prediction === 1).length;

    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Diabetes High', 'Heart High', 'Parkinsons High'],
            datasets: [{
                data: [diabetesHigh, heartHigh, parkinsonsHigh],
                backgroundColor: ['#a94442', '#1f4e79', '#2f855a']
            }]
        },
        options: { responsive: true }
    });
}

function showPredictionResult(result) {
    const slot = document.querySelector('.prediction-result-slot');
    const card = document.querySelector('.prediction-card');
    let resultDiv = document.querySelector('.result.result-live');
    if (!resultDiv) {
        resultDiv = document.createElement('div');
        resultDiv.className = 'result result-live';
        if (slot) {
            slot.appendChild(resultDiv);
        } else if (card) {
            card.prepend(resultDiv);
        } else {
            document.body.prepend(resultDiv);
        }
    }

    const type = result.prediction === 1 ? 'high-risk' : 'low-risk';
    resultDiv.className = `result result-live ${type}`;
    resultDiv.textContent = result.message;
    resultDiv.setAttribute('data-auto-toast', 'true');
    resultDiv.setAttribute('data-message', result.message);
    resultDiv.setAttribute('data-type', type);
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
    showToast(result.message, type, 3000);
}

function bindPredictionForms() {
    document.querySelectorAll('.predict-form').forEach(form => {
        form.addEventListener('submit', async e => {
            e.preventDefault();
            const formData = new FormData(form);
            const data = Object.fromEntries(formData);
            data.disease = form.dataset.disease;

            try {
                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                const result = await res.json();
                showPredictionResult(result);
                loadDashboardData();
            } catch (err) {
                showToast('Prediction error', 'high-risk', 3000);
            }
        });
    });
}

function bindClearButtons() {
    document.querySelectorAll('.btn-clear-form').forEach(button => {
        button.addEventListener('click', () => {
            const card = button.closest('.prediction-card');
            const form = card?.querySelector('.predict-form');
            const result = card?.querySelector('.result.result-live');
            if (form) {
                form.reset();
            }
            if (result) {
                result.remove();
            }
        });
    });
}

function bindMobileMenu() {
    const hamburger = document.querySelector('.hamburger');
    const menu = document.querySelector('.nav-menu');
    if (!hamburger || !menu) return;
    hamburger.addEventListener('click', () => menu.classList.toggle('active'));
}

function bindTransientAlerts() {
    document.querySelectorAll('.alert, .form-error-box').forEach(alertBox => {
        window.setTimeout(() => {
            alertBox.style.transition = 'opacity 0.24s ease, transform 0.24s ease';
            alertBox.style.opacity = '0';
            alertBox.style.transform = 'translateY(-8px)';
            window.setTimeout(() => alertBox.remove(), 260);
        }, 3000);
    });
}

document.addEventListener('DOMContentLoaded', () => {
    bindMobileMenu();
    bindPredictionForms();
    bindClearButtons();
    bindTransientAlerts();
    showPageResult();

    if (document.querySelector('.dashboard-container')) {
        loadDashboardData();
        setInterval(loadDashboardData, 30000);
    }
});
