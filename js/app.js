document.addEventListener('DOMContentLoaded', () => {
    const navLinks = document.querySelectorAll('.nav-link');
    const views = document.querySelectorAll('.view-container');

    // Simple routing based on nav click
    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            // Remove active class from all links
            navLinks.forEach(l => l.classList.remove('active'));
            // Add active class to clicked link
            e.target.classList.add('active');

            const targetViewId = e.target.getAttribute('data-target');

            // Hide all views
            views.forEach(view => {
                view.classList.add('hidden');
            });

            // Show target view
            const targetView = document.getElementById(targetViewId);
            if (targetView) {
                targetView.classList.remove('hidden');
            }
        });
    });

    // Initialize interactive elements natively
    const sliders = document.querySelectorAll('input[type="range"]');
    sliders.forEach(slider => {
        slider.addEventListener('input', (e) => {
            // Support both nextElementSibling (old way) and finding via parent (sidebar way)
            let output = e.target.nextElementSibling;
            if (!output || !output.classList.contains('slider-val')) {
                // Look within the parent wrapper
                const parent = e.target.parentElement;
                if (parent) {
                    // Start looking at the previous sibling (the flex div) and find the newly added slider-sidebar-val
                    const siblingDiv = e.target.previousElementSibling;
                    if (siblingDiv && siblingDiv.tagName === 'DIV') {
                        const valContainer = siblingDiv.querySelector('.slider-sidebar-val');
                        if (valContainer) {
                            output = valContainer;
                        }
                    }
                }
            }

            if (output) {
                // If it's a sidebar slider that has an ID, we assume it's one of the raw numbers
                if (output.id === 'val-alpha' || output.id === 'val-beta' || output.id === 'val-threshold') {
                    // handled by settings.js
                } else if (output.tagName === 'SPAN') {
                    output.textContent = e.target.value;
                }
            }
        });
    });

    // Render the dynamic Heatmap Visualization
    function renderHeatmap(similarityMatrix, sourceChunks, targetChunks) {
        const heatmapGrid = document.getElementById('heatmapGrid');
        const detailPanel = document.getElementById('heatmap-detail-panel');
        const detailScore = document.getElementById('heatmap-detail-score');
        const detailSourceId = document.getElementById('heatmap-detail-source-id');
        const detailSourceText = document.getElementById('heatmap-detail-source-text');
        const detailTargetId = document.getElementById('heatmap-detail-target-id');
        const detailTargetText = document.getElementById('heatmap-detail-target-text');

        if (!heatmapGrid || !similarityMatrix || similarityMatrix.length === 0) return;

        heatmapGrid.innerHTML = '';
        const rows = similarityMatrix.length;
        const cols = similarityMatrix[0].length;

        // Dynamically adjust grid columns
        heatmapGrid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;

        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < cols; j++) {
                const score = similarityMatrix[i][j];
                const cell = document.createElement('div');
                cell.className = 'heatmap-cell';

                // Opacity mapped to score. Minimum 0.05 so boxes are visible.
                const opacity = Math.max(0.05, score).toFixed(2);
                cell.style.opacity = opacity;

                cell.addEventListener('mouseover', () => {
                    detailPanel.classList.remove('hidden');
                    detailScore.textContent = (score * 100).toFixed(1) + '%';
                    detailSourceId.textContent = sourceChunks[i] ? sourceChunks[i].id : 'N/A';
                    detailSourceText.textContent = sourceChunks[i] ? sourceChunks[i].text : '';
                    detailTargetId.textContent = targetChunks[j] ? targetChunks[j].id : 'N/A';
                    detailTargetText.textContent = targetChunks[j] ? targetChunks[j].text : '';
                });

                heatmapGrid.appendChild(cell);
            }
        }
    }

    // Render 2D Dimensionality Reduction Mock Scatter Plot
    window.renderScatterPlot = function (similarityMatrix, sourceChunks, targetChunks) {
        const scatterCanvas = document.getElementById('scatterplotCanvas');
        if (!scatterCanvas || !similarityMatrix || similarityMatrix.length === 0) return;

        scatterCanvas.innerHTML = '';

        const legendContainer = document.getElementById('clusterLegend');
        if (legendContainer) {
            legendContainer.innerHTML = `
                <div class="text-xs text-muted"
                    style="margin-bottom: 0.75rem; font-weight: bold; letter-spacing: 0.05em;">CLUSTERS
                </div>
            `;
        }

        const colors = ['var(--accent-blue)', 'var(--accent-purple)', 'var(--color-success)', 'var(--accent-orange)'];

        // Very basic PCA/MDS mock mathematical projection to disperse dots logically
        const clusters = [
            { name: "Source Document", xBase: 30, yBase: 45, items: sourceChunks },
            { name: "Target Document", xBase: 70, yBase: 55, items: targetChunks }
        ];

        clusters.forEach((cluster, idx) => {
            const color = colors[idx % colors.length];

            // Add to legend
            if (legendContainer) {
                const legendItem = document.createElement('div');
                legendItem.className = 'legend-item';
                legendItem.innerHTML = `
                    <div class="legend-color" style="background-color: ${color};"></div>
                    ${cluster.name} (${cluster.items.length} nodes)
                `;
                legendContainer.appendChild(legendItem);
            }

            // Project items onto canvas
            cluster.items.forEach((item, itemIdx) => {
                // Determine scatter drift based on textual length or variance
                const driftX = Math.sin(item.id.length * itemIdx) * 15;
                const driftY = Math.cos(item.id.length * itemIdx) * 15;

                const dot = document.createElement('div');
                dot.className = 'dot tooltip-trigger';
                dot.style.top = `${cluster.yBase + driftY}%`;
                dot.style.left = `${cluster.xBase + driftX}%`;
                dot.style.backgroundColor = color;
                dot.style.color = color;
                dot.style.pointerEvents = "auto";
                dot.title = item.text.substring(0, 100) + "..."; // Basic tooltip

                scatterCanvas.appendChild(dot);
            });
        });
    }

    // Plugin Card Click Highlighting
    const pluginCards = document.querySelectorAll('.plugin-card');
    pluginCards.forEach(card => {
        const checkbox = card.querySelector('input[type="checkbox"]');
        if (checkbox) {
            checkbox.addEventListener('change', (e) => {
                if (e.target.checked) {
                    card.classList.add('active');
                } else {
                    card.classList.remove('active');
                }
            });
            // Initial state
            if (checkbox.checked) card.classList.add('active');
        }
    });

    // Backend API Integration
    const analyzeBtn = document.getElementById('analyzeBtn');
    const sourceInput = document.getElementById('sourceFile');
    const targetInput = document.getElementById('targetFile');
    const loadingIndicator = document.getElementById('loadingIndicator');

    // System Stats WebSocket
    const cpuText = document.getElementById('stats-cpu-text');
    const cpuBar = document.getElementById('stats-cpu-bar');
    const ramText = document.getElementById('stats-ram-text');
    const ramBar = document.getElementById('stats-ram-bar');

    function connectWebSocket() {
        const ws = new WebSocket('ws://localhost:8001/ws/stats');
        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (cpuText && cpuBar && data.cpu !== undefined) {
                cpuText.textContent = `${data.cpu}%`;
                cpuBar.style.width = `${data.cpu}%`;
                cpuBar.style.backgroundColor = data.cpu > 80 ? 'var(--color-danger)' : 'var(--accent-blue)';
            }
            if (ramText && ramBar && data.ram !== undefined) {
                ramText.textContent = `${data.ram}%`;
                ramBar.style.width = `${data.ram}%`;
                ramBar.style.backgroundColor = data.ram > 80 ? 'var(--color-danger)' : 'var(--accent-purple)';
            }
        };
        ws.onclose = () => {
            console.log("WebSocket closed, retrying in 5s...");
            setTimeout(connectWebSocket, 5000);
        };
        ws.onerror = (err) => console.error("WS Error:", err);
    }
    connectWebSocket();

    // Chart Instance
    let radarChartInstance = null;

    function renderRadarChart(metricsMap) {
        const ctx = document.getElementById('radarChart');
        if (!ctx) return;

        const labels = Object.keys(metricsMap);
        const dataPoints = Object.values(metricsMap).map(v => v.score);

        if (radarChartInstance) {
            radarChartInstance.destroy();
        }

        radarChartInstance = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Similarity Score (%)',
                    data: dataPoints,
                    backgroundColor: 'rgba(59, 130, 246, 0.2)',
                    borderColor: 'rgba(59, 130, 246, 1)',
                    pointBackgroundColor: 'rgba(59, 130, 246, 1)',
                    borderWidth: 2
                }]
            },
            options: {
                scales: {
                    r: {
                        angleLines: { color: 'rgba(255, 255, 255, 0.1)' },
                        grid: { color: 'rgba(255, 255, 255, 0.1)' },
                        pointLabels: { color: 'rgba(255, 255, 255, 0.7)', font: { size: 12 } },
                        ticks: {
                            min: 0,
                            max: 100,
                            stepSize: 20,
                            color: 'rgba(255, 255, 255, 0.5)',
                            backdropColor: 'transparent'
                        }
                    }
                },
                plugins: {
                    legend: { display: false }
                },
                maintainAspectRatio: false
            }
        });
    }

    // Dynamic UI Log Appender
    function addAnalysisLog(message, level = "info") {
        const logContainer = document.getElementById('analysisLogContainer');
        if (!logContainer) return;

        // Clear placeholder if it's the first real log
        const firstDiv = logContainer.querySelector('div');
        if (firstDiv && firstDiv.textContent.includes('System standing by')) {
            logContainer.innerHTML = '';
        }

        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour12: false });

        let statusHtml = '';
        if (level === 'success') {
            statusHtml = `<span class="log-status success" style="font-weight: bold;">COMPLETED</span>`;
        } else if (level === 'warn') {
            statusHtml = `<span class="log-status warning" style="font-weight: bold;">WARN</span>`;
        } else if (level === 'error') {
            statusHtml = `<span class="log-status error" style="color: var(--color-danger); font-weight: bold;">ERROR</span>`;
        } else {
            statusHtml = `<span class="log-status info" style="font-weight: bold;">INFO</span>`;
        }

        const entry = document.createElement('div');
        entry.className = 'log-entry';
        entry.innerHTML = `<span class="log-time">[${timeStr}]</span> ${statusHtml} ${message}`;
        logContainer.prepend(entry);
    }

    function renderMetricsTable(metricsMap) {
        const tbody = document.getElementById('metricsTableBody');
        if (!tbody) return;
        tbody.innerHTML = '';

        Object.entries(metricsMap).forEach(([name, details]) => {
            const tr = document.createElement('tr');

            const tdName = document.createElement('td');
            tdName.style.fontWeight = '500';
            tdName.style.borderLeft = '3px solid var(--accent-blue)';
            tdName.style.paddingLeft = '0.8rem';
            tdName.textContent = name;

            const tdScore = document.createElement('td');
            tdScore.style.fontWeight = '600';
            tdScore.textContent = details.score + '%';

            const tdStatus = document.createElement('td');
            const span = document.createElement('span');
            span.className = 'badge badge-success';
            span.innerHTML = '&bull; ' + details.status;
            tdStatus.appendChild(span);

            tr.appendChild(tdName);
            tr.appendChild(tdScore);
            tr.appendChild(tdStatus);
            tbody.appendChild(tr);
        });
    }

    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', async () => {
            const sourceFile = sourceInput.files[0];
            const targetFile = targetInput.files[0];

            if (!sourceFile || !targetFile) {
                alert("Please upload both a Source and Target document.");
                return;
            }

            // Get dynamic configuration from Settings Manager
            const config = JSON.parse(localStorage.getItem('docsim_config') || '{}');

            // UI Loading state
            analyzeBtn.classList.add('hidden');
            loadingIndicator.classList.remove('hidden');

            document.getElementById('analysisLogContainer').innerHTML = ''; // Start fresh log session
            const pipelineMethod = config?.representation?.method || 'tfidf';
            addAnalysisLog(`Initiating pipeline analysis with ${pipelineMethod}...`, 'info');

            try {
                // 1. Upload files
                addAnalysisLog(`Uploading and extracting text vectors...`, 'info');
                const formData = new FormData();
                formData.append("source_file", sourceFile);
                formData.append("target_file", targetFile);

                const uploadRes = await fetch("http://localhost:8001/api/upload", {
                    method: "POST",
                    body: formData
                });
                const texts = await uploadRes.json();

                if (texts.error) {
                    alert("Upload Error: " + texts.error);
                    return;
                }

                // 2. Perform Analysis
                const analysisRes = await fetch("http://localhost:8001/api/analyze", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        source_text: texts.source_text,
                        target_text: texts.target_text,
                        config: config // Pass the entire configuration payload
                    })
                });

                const data = await analysisRes.json();
                console.log("Analysis Output:", data);

                if (data.error) {
                    addAnalysisLog(`Engine Error: ${data.error}`, 'error');
                    alert("Error: " + data.error);
                } else {
                    addAnalysisLog(`Analysis pipeline successfully fused ${Object.keys(data.model_results || {}).length} models.`, 'success');

                    // Helper to flatten nested chunks from Backend
                    const extractSentences = (chunkData) => {
                        const sents = [];
                        if (chunkData && chunkData.paragraphs) {
                            chunkData.paragraphs.forEach(p => {
                                if (p.sentences) sents.push(...p.sentences);
                            });
                        }
                        return sents;
                    };

                    const flatSource = extractSentences(data.source_chunks);
                    const flatTarget = extractSentences(data.target_chunks);

                    // Update UI Dashboard Data
                    renderRadarChart(data.model_results || {});
                    renderMetricsTable(data.model_results || {});
                    renderHeatmap(data.similarity_matrix, flatSource, flatTarget);

                    // Simulate Dimensionality Reduction based on similarity matrix
                    renderScatterPlot(data.similarity_matrix, flatSource, flatTarget);

                    // Switch to the 'Research' Dashboard tab natively to view results
                    const researchTab = document.querySelector('.nav-link[data-target="view-research"]');
                    if (researchTab) researchTab.click();

                    alert(`Analysis complete! Overall Fusion Similarity: ${data.overall_similarity}%`);
                }

            } catch (err) {
                console.error(err);
                alert("Failed to connect to the backend server. Is FastAPI running on port 8001?");
            } finally {
                analyzeBtn.classList.remove('hidden');
                loadingIndicator.classList.add('hidden');
            }
        });
    }
});
