// Existing code + Dynamic Dashboard
// ... (keep all existing: mobile menu, validation, scroll, observer, animation)

// Dynamic Dashboard functions
async function loadDashboardData() {
    try {
        // Load metrics
        const metricsRes = await fetch('/api/metrics');
        const metrics = await metricsRes.json();
        updateMetrics(metrics);

        // Load history
        const historyRes = await fetch('/api/history?limit=10');
        const history = await historyRes.json();
        updateHistory(history.data);
        if (history.data.length > 0) {
            updateRiskChart(history.data);
        }
    } catch (error) {
        console.error('Dashboard load error:', error);
        document.querySelector('.recent-section').innerHTML = '<p>No data available. Make some predictions!</p>';
    }
}

function updateMetrics(metrics) {
    const cards = {
        diabetes: document.querySelector('.stat-card.diabetes p'),
        heart: document.querySelector('.stat-card.heart p'),
        parkinsons: document.querySelector('.stat-card.parkinsons p')
    };
    cards.diabetes.textContent = `${metrics.diabetes?.accuracy || 'N/A'}% Accuracy`;
    cards.heart.textContent = `${metrics.heart_disease?.accuracy || 'N/A'}% Accuracy`;
    cards.parkinsons.textContent = `${metrics.parkinsons?.accuracy || 'N/A'}% Accuracy`;
}

function updateHistory(history) {
    const tbody = document.querySelector('.recent-table tbody');
    tbody.innerHTML = '';
    history.forEach(pred => {
        const row = `
            <tr>
                <td>${pred.disease.replace('_', ' ').toUpperCase()}</td>
                <td>${new Date(pred.created_at).toLocaleDateString()}</td>
                <td><span class="badge ${pred.prediction === 1 ? 'high-risk' : 'low-risk'}">${pred.prediction === 1 ? 'High Risk' : 'Low Risk'} (${pred.probability * 100}%)</span></td>
            </tr>
        `;
        tbody.innerHTML += row;
    });
}

function updateRiskChart(history) {
    const ctx = document.getElementById('riskChart')?.getContext('2d');
    if (!ctx) return;

    const diabetesHigh = history.filter(p => p.disease === 'diabetes' && p.prediction === 1).length;
    const heartHigh = history.filter(p => p.disease === 'heart_disease' && p.prediction === 1).length;
    const parkinsonsHigh = history.filter(p => p.disease === 'parkinsons' && p.prediction === 1).length;

    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Diabetes High', 'Heart High', 'Parkinsons High'],
            datasets: [{
                data: [diabetesHigh, heartHigh, parkinsonsHigh],
                backgroundColor: ['#ff6b6b', '#4ecdc4', '#45b7d1']
            }]
        },
        options: { responsive: true }
    });
}

// Auto-load on dashboard
if (document.querySelector('.dashboard-container')) {
    loadDashboardData();
    setInterval(loadDashboardData, 30000); // Refresh every 30s
}

// AJAX Prediction (existing /predict enhancement)
document.querySelectorAll('.predict-form')?.forEach(form => {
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
            loadDashboardData(); // Refresh dashboard
        } catch (err) {
            alert('Prediction error');
        }
    });
});

function showPredictionResult(result) {
    const resultDiv = document.querySelector('.result') || document.createElement('div');
    resultDiv.className = 'result alert ' + (result.prediction === 1 ? 'alert-danger' : 'alert-success');
    resultDiv.innerHTML = `<strong>${result.message}</strong><br>Probability: ${(result.probability * 100).toFixed(1)}%`;
    document.querySelector('.prediction-container')?.appendChild(resultDiv);
}

