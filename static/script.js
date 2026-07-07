document.addEventListener('DOMContentLoaded', function() {
    const singleText = document.getElementById('single-text');
    const predictBtn = document.getElementById('predict-btn');
    const loading = document.getElementById('loading');
    const result = document.getElementById('result');
    const batchText = document.getElementById('batch-text');
    const batchPredictBtn = document.getElementById('batch-predict-btn');
    const batchResults = document.getElementById('batch-results');
    const history = document.getElementById('history');
    const exportBtn = document.getElementById('export-btn');
    const themeToggle = document.getElementById('theme-toggle');
    
    let sentimentCounts = { positive: 0, negative: 0, neutral: 0 };
    const ctx = document.getElementById('sentimentChart').getContext('2d');
    const sentimentChart = new Chart(ctx, {
        type: 'pie',
        data: {
            labels: ['Positive', 'Negative', 'Neutral'],
            datasets: [{
                data: [0, 0, 0],
                backgroundColor: ['#28a745', '#dc3545', '#ffc107'],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { position: 'bottom' }
            }
        }
    });

    // Theme toggle
    themeToggle.addEventListener('click', function() {
        document.body.classList.toggle('dark-theme');
        document.body.classList.toggle('light-theme');
        const icon = themeToggle.querySelector('i');
        icon.classList.toggle('fa-moon');
        icon.classList.toggle('fa-sun');
        themeToggle.innerHTML = document.body.classList.contains('dark-theme') ? '<i class="fas fa-moon"></i> Dark Mode' : '<i class="fas fa-sun"></i> Light Mode';
    });

    // Real-time prediction
    singleText.addEventListener('input', function() {
        const text = singleText.value.trim();
        if (text.length > 5) {
            predictSentiment(text, false);
        } else {
            result.className = 'mt-3 alert d-none';
        }
    });

    // Button prediction
    predictBtn.addEventListener('click', function() {
        const text = singleText.value.trim();
        if (text) {
            predictSentiment(text, true);
        }
    });

    // Batch prediction
    batchPredictBtn.addEventListener('click', function() {
        const texts = batchText.value.split('\n').filter(t => t.trim());
        if (texts.length) {
            fetch('/batch_predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ texts: texts })
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    batchResults.innerHTML = `<div class="alert alert-danger">${data.error}</div>`;
                } else {
                    batchResults.innerHTML = data.results.map(r => 
                        `<div class="alert alert-${getAlertClass(r.prediction)} fade-in">${r.text} → <strong>${r.prediction}</strong></div>`
                    ).join('');
                    data.results.forEach(r => {
                        addToHistory(r.text, r.prediction);
                        updateChart(r.prediction);
                    });
                }
            });
        }
    });

    // Export history to CSV
    exportBtn.addEventListener('click', function() {
        const items = Array.from(history.children).map(li => {
            const text = li.textContent.split(': ')[1];
            const sentiment = li.querySelector('strong').textContent;
            return `${text},${sentiment}`;
        });
        const csv = 'Text,Sentiment\n' + items.join('\n');
        const blob = new Blob([csv], { type: 'text/csv' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'sentiment_history.csv';
        a.click();
    });

    function predictSentiment(text, addToHistory = false) {
        loading.classList.remove('d-none');
        result.className = 'mt-3 alert d-none';
        
        fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text })
        })
        .then(response => response.json())
        .then(data => {
            loading.classList.add('d-none');
            if (data.error) {
                result.className = 'mt-3 alert alert-danger fade-in';
                result.textContent = data.error;
            } else {
                result.className = `mt-3 alert alert-${getAlertClass(data.prediction)} fade-in`;
                result.innerHTML = `Predicted Sentiment: <strong>${data.prediction}</strong>`;
                if (addToHistory) {
                    addToHistory(data.text, data.prediction);
                    updateChart(data.prediction);
                }
                if (data.prediction === 'positive') confetti();  // Celebrate positive feedback
            }
        });
    }

    function addToHistory(text, prediction) {
        const li = document.createElement('li');
        li.className = 'list-group-item fade-in';
        li.innerHTML = `<strong>${prediction}:</strong> ${text}`;
        history.appendChild(li);
    }

    function updateChart(prediction) {
        sentimentCounts[prediction]++;
        sentimentChart.data.datasets[0].data = [sentimentCounts.positive, sentimentCounts.negative, sentimentCounts.neutral];
        sentimentChart.update();
    }

    function getAlertClass(prediction) {
        if (prediction === 'positive') return 'success';
        if (prediction === 'negative') return 'danger';
        return 'warning';
    }
});