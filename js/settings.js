/**
 * ⚙️ Settings Logic & State Management
 */
document.addEventListener('DOMContentLoaded', () => {

    /* --- DOM Elements --- */
    const settingsBtn = document.getElementById('configSettingsBtn'); // Let's add this to index.html header
    const sidebarSettingsBtn = document.getElementById('sidebarSettingsBtn');
    const settingsOverlay = document.getElementById('settingsOverlay');
    const closeSettingsBtn = document.getElementById('closeSettingsBtn');

    // Navigation
    const navItems = document.querySelectorAll('.settings-nav-item');
    const sections = document.querySelectorAll('.settings-section');

    // Controls
    const modeAuto = document.getElementById('mode-auto');
    const modeManual = document.getElementById('mode-manual');
    const expertWarning = document.getElementById('expertWarning');
    const manualSections = document.querySelectorAll('.requires-manual');

    // Alpha/Beta Sliders
    const fusionAlpha = document.getElementById('fusion-alpha');
    const fusionBeta = document.getElementById('fusion-beta');
    const alphaVal = document.getElementById('val-alpha');
    const betaVal = document.getElementById('val-beta');

    // Threshold sliders
    const thresholdSlider = document.getElementById('graph-threshold');
    const thresholdVal = document.getElementById('val-threshold');

    // Export btn
    const btnExportConfig = document.getElementById('btnExportConfig');

    // Theme toggle
    const themeSelect = document.getElementById('theme-select');

    /* --- Default Configuration State --- */
    const defaultConfig = {
        mode: "auto",
        chunking: {
            granularity: "sentence",
            removeStopwords: true
        },
        representation: {
            method: "tfidf",
            ngram_range: [1, 1],
            n_topics: 10
        },
        similarity: ["cosine"],
        structural: [],
        fusion: {
            strategy: "average"
        },
        threshold: {
            type: "adaptive",
            value: 0.6
        },
        gamification: {
            theme: "research"
        }
    };

    let currentConfig = { ...defaultConfig };

    /* --- Initialization --- */
    // Load from local storage if exists
    const storedConfig = localStorage.getItem('docsim_config');
    if (storedConfig) {
        try {
            currentConfig = JSON.parse(storedConfig);
        } catch (e) {
            console.error("Failed to parse stored config. Resetting to default.");
            currentConfig = { ...defaultConfig };
            localStorage.setItem('docsim_config', JSON.stringify(currentConfig));
        }
    } else {
        // First time load: save defaults to local storage so other scripts can access it
        localStorage.setItem('docsim_config', JSON.stringify(currentConfig));
    }

    // Apply initial theme
    applyTheme(currentConfig.gamification.theme);

    // Initial UI Population
    function populateUIFromConfig() {
        if (currentConfig.mode === "auto") {
            modeAuto.checked = true;
        } else {
            modeManual.checked = true;
        }

        document.getElementById('chunk-granularity').value = currentConfig.chunking.granularity;
        document.getElementById('toggle-stopwords').checked = currentConfig.chunking.removeStopwords;

        // Layer 1: Representation
        const repMethod = currentConfig.representation?.method || "tfidf";
        document.getElementById('config-representation').value = repMethod;
        const wordnetToggle = document.getElementById('enhancement-wordnet');
        if (wordnetToggle) wordnetToggle.checked = currentConfig.representation?.wordnet_expansion || false;
        const lsaToggle = document.getElementById('enhancement-lsa');
        if (lsaToggle) lsaToggle.checked = currentConfig.representation?.lsa_reduction || false;

        // Layer 2: Similarity
        const simMetrics = currentConfig.similarity || ["cosine"];
        document.querySelectorAll('.sim-metric').forEach(checkbox => {
            checkbox.checked = simMetrics.includes(checkbox.value);
        });

        // Layer 3: Structural
        const structMetrics = currentConfig.structural || [];
        document.querySelectorAll('.struct-metric').forEach(checkbox => {
            checkbox.checked = structMetrics.includes(checkbox.value);
        });

        // Layer 5: Fusion
        if (currentConfig.fusion) {
            document.getElementById('fusion-strategy').value = currentConfig.fusion.strategy || "average";
        }

        // Threshold
        document.getElementById('threshold-type').value = currentConfig.threshold.type;
        thresholdSlider.value = currentConfig.threshold.value;
        if (thresholdVal) thresholdVal.textContent = currentConfig.threshold.value;

        // Theme
        themeSelect.value = currentConfig.gamification.theme;

        updateModeState();
    }

    /* --- Event Listeners --- */

    // Ensure modals work
    if (settingsBtn && settingsOverlay) {
        settingsBtn.addEventListener('click', () => {
            populateUIFromConfig(currentConfig);
            settingsOverlay.classList.add('active');
        });
    }

    if (sidebarSettingsBtn && settingsOverlay) {
        sidebarSettingsBtn.addEventListener('click', () => {
            populateUIFromConfig(currentConfig);
            settingsOverlay.classList.add('active');
        });
    }

    if (closeSettingsBtn) {
        closeSettingsBtn.addEventListener('click', () => {
            saveConfigFromUI(); // Save on close
            settingsOverlay.classList.remove('active');
        });
    }

    // Close on clicking outside panel
    settingsOverlay.addEventListener('click', (e) => {
        if (e.target === settingsOverlay) {
            saveConfigFromUI();
            settingsOverlay.classList.remove('active');
        }
    });

    // Navigation Tabs
    navItems.forEach(item => {
        item.addEventListener('click', () => {
            navItems.forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');

            const targetId = item.getAttribute('data-target');
            sections.forEach(sec => sec.classList.remove('active'));
            document.getElementById(targetId).classList.add('active');
        });
    });

    // Auto vs Manual Mode Logic
    function updateModeState() {
        const isAuto = modeAuto.checked;
        if (isAuto) {
            expertWarning.classList.remove('visible');
            manualSections.forEach(el => el.classList.add('disabled'));
        } else {
            expertWarning.classList.add('visible');
            manualSections.forEach(el => el.classList.remove('disabled'));
        }
    }

    modeAuto.addEventListener('change', updateModeState);
    modeManual.addEventListener('change', updateModeState);

    // Removed Alpha/Beta slider listeners as they are hidden for now

    // General slider updates
    thresholdSlider.addEventListener('input', (e) => {
        thresholdVal.textContent = e.target.value;
    });

    // Theme Update dynamically
    themeSelect.addEventListener('change', (e) => {
        applyTheme(e.target.value);
    });

    // Export Reproducibility Snapshot
    btnExportConfig.addEventListener('click', () => {
        saveConfigFromUI();
        const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(currentConfig, null, 2));
        const downloadAnchorNode = document.createElement('a');
        downloadAnchorNode.setAttribute("href", dataStr);
        downloadAnchorNode.setAttribute("download", "docsim_experiment_snapshot.json");
        document.body.appendChild(downloadAnchorNode); // required for firefox
        downloadAnchorNode.click();
        downloadAnchorNode.remove();

        // Show brief success alert inside btn
        const originalText = btnExportConfig.innerHTML;
        btnExportConfig.innerHTML = '<i class="fa-solid fa-check"></i> Exported!';
        btnExportConfig.classList.add('btn-success');
        setTimeout(() => {
            btnExportConfig.innerHTML = originalText;
            btnExportConfig.classList.remove('btn-success');
        }, 2000);
    });

    /* --- Helper Functions --- */

    function saveConfigFromUI() {
        const simMetrics = Array.from(document.querySelectorAll('.sim-metric:checked')).map(cb => cb.value);
        const structMetrics = Array.from(document.querySelectorAll('.struct-metric:checked')).map(cb => cb.value);

        currentConfig = {
            mode: modeAuto.checked ? "auto" : "manual",
            chunking: {
                granularity: document.getElementById('chunk-granularity').value,
                removeStopwords: document.getElementById('toggle-stopwords').checked
            },
            representation: {
                method: document.getElementById('config-representation').value,
                ngram_range: [1, 1], // Could make this dynamic later
                n_topics: 10,
                wordnet_expansion: document.getElementById('enhancement-wordnet') ? document.getElementById('enhancement-wordnet').checked : false,
                lsa_reduction: document.getElementById('enhancement-lsa') ? document.getElementById('enhancement-lsa').checked : false
            },
            similarity: simMetrics,
            structural: structMetrics,
            fusion: {
                strategy: document.getElementById('fusion-strategy').value
            },
            threshold: {
                type: document.getElementById('threshold-type').value,
                value: parseFloat(thresholdSlider.value)
            },
            gamification: {
                theme: themeSelect.value
            }
        };

        localStorage.setItem('docsim_config', JSON.stringify(currentConfig));
    }

    function applyTheme(theme) {
        if (theme === 'scifi') {
            document.body.classList.add('theme-scifi');
        } else {
            document.body.classList.remove('theme-scifi');
        }
    }

    // Expose config getter to window so app.js can access it cleanly
    window.getDocSimConfig = () => {
        return JSON.parse(localStorage.getItem('docsim_config')) || defaultConfig;
    };
});
