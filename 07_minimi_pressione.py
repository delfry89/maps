<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Meteo & Agro-Clima Dashboard | Delfry</title>
    <style>
        :root {
            --bg-color: #f4f6f9;
            --card-bg: #ffffff;
            --text-color: #2c3e50;
            --primary-color: #1a5276;
            --accent-color: #2980b9;
            --border-radius: 12px;
            --shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            margin: 0;
            padding: 20px;
        }

        .container {
            max-width: 1280px;
            margin: 0 auto;
        }

        header {
            text-align: center;
            margin-bottom: 25px;
        }

        header h1 {
            color: var(--primary-color);
            font-size: 2.2rem;
            margin-bottom: 8px;
        }

        header p {
            color: #666;
            font-size: 1rem;
        }

        .nav-tabs {
            display: flex;
            justify-content: center;
            gap: 10px;
            margin-bottom: 25px;
            flex-wrap: wrap;
        }

        .tab-btn {
            background-color: var(--card-bg);
            border: 2px solid var(--primary-color);
            color: var(--primary-color);
            padding: 10px 20px;
            font-size: 0.95rem;
            font-weight: 600;
            border-radius: 30px;
            cursor: pointer;
            transition: all 0.25s ease;
        }

        .tab-btn:hover, .tab-btn.active {
            background-color: var(--primary-color);
            color: #ffffff;
        }

        .content-section {
            display: none;
            background-color: var(--card-bg);
            padding: 25px;
            border-radius: var(--border-radius);
            box-shadow: var(--shadow);
        }

        .content-section.active {
            display: block;
        }

        .map-wrapper {
            text-align: center;
        }

        .map-wrapper img {
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
            transition: opacity 0.2s ease-in-out;
        }

        .controls-ensemble {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            margin-bottom: 15px;
            flex-wrap: wrap;
        }

        .btn-nav {
            background-color: var(--primary-color);
            color: white;
            border: none;
            padding: 8px 16px;
            font-size: 1.1rem;
            font-weight: bold;
            border-radius: 6px;
            cursor: pointer;
            transition: background-color 0.2s, transform 0.1s;
            user-select: none;
        }

        .btn-nav:hover {
            background-color: var(--accent-color);
        }

        .btn-nav:active {
            transform: scale(0.95);
        }

        .label-display {
            font-weight: bold;
            font-size: 1.05rem;
            min-width: 220px;
            background: #eef3f7;
            padding: 8px 16px;
            border-radius: 6px;
            border: 1px solid #dcdcdc;
            color: var(--primary-color);
        }

        .step-select {
            padding: 8px 12px;
            font-size: 0.95rem;
            font-weight: 600;
            border-radius: 6px;
            border: 1px solid #cbd5e1;
            background-color: #ffffff;
            color: var(--primary-color);
            cursor: pointer;
        }

        .quick-select {
            display: flex;
            justify-content: flex-start;
            gap: 6px;
            margin-top: 15px;
            overflow-x: auto;
            padding-bottom: 8px;
            scrollbar-width: thin;
        }

        .dot {
            flex: 0 0 auto;
            padding: 5px 11px;
            font-size: 0.8rem;
            border-radius: 15px;
            background: #e0e0e0;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.2s;
            user-select: none;
        }

        .dot.active {
            background: var(--primary-color);
            color: white;
        }

        .map-fallback {
            display: none;
            margin: 12px auto 0;
            max-width: 720px;
            padding: 14px 18px;
            border-radius: 8px;
            background: #fff8eb;
            border: 1px solid #f59e0b;
            color: #92400e;
            font-size: 0.92rem;
        }

        .map-info {
            margin-top: 15px;
            text-align: left;
            background-color: #f8fafc;
            padding: 15px 20px;
            border-left: 4px solid var(--accent-color);
            border-radius: 0 8px 8px 0;
        }

        .map-info h3 {
            margin-top: 0;
            color: var(--primary-color);
        }

        footer {
            text-align: center;
            margin-top: 30px;
            color: #888;
            font-size: 0.85rem;
        }
    </style>
</head>
<body>

<div class="container">
    <header>
        <h1>Dashboard Meteo & Agro-Clima</h1>
        <p>Previsioni Multi-Modello (00–72h ogni 3h), Monitoraggio Agro-Meteo, Difesa Fitosanitaria e Bilancio Idrico</p>
    </header>

    <div class="nav-tabs">
        <button class="tab-btn active" onclick="openTab(event, 'ens')">1. Multi-Model Ensemble</button>
        <button class="tab-btn" onclick="openTab(event, 'det')">2. Multi-Model Deterministico</button>
        <button class="tab-btn" onclick="openTab(event, 'neve')">2b. Neve Deterministico</button>
        <button class="tab-btn" onclick="openTab(event, 'minimi')">2c. Minimi Depressionari</button>
        <button class="tab-btn" onclick="openTab(event, 'agro')">3. Quadro Agro-Meteo (24h)</button>
        <button class="tab-btn" onclick="openTab(event, 'fito')">4. Rischio Fitosanitario</button>
        <button class="tab-btn" onclick="openTab(event, 'idrico')">5. Bilancio Idrico & VPD</button>
        <button class="tab-btn" onclick="openTab(event, 'clima')">6. Agro-Climatologia ERA5</button>
    </div>

    <!-- SEZIONE 1: ENSEMBLE -->
    <div id="ens" class="content-section active">
        <div class="map-wrapper">
            <div class="controls-ensemble">
                <button class="btn-nav" onclick="cambiaMappa('ens', -1)" title="Precedente">&lt;</button>
                <div id="label-ens" class="label-display">Scadenza +000h</div>
                <select id="select-ens" class="step-select" onchange="impostaMappa('ens', Number(this.value))"></select>
                <button class="btn-nav" onclick="cambiaMappa('ens', 1)" title="Successiva">&gt;</button>
            </div>

            <img id="img-ens" src="mappa_ensemble_intervallo_000h.png" alt="Mappa Multi-Model Ensemble">
            <div id="fallback-ens" class="map-fallback">Immagine non disponibile per questa scadenza.</div>

            <div id="dots-ens" class="quick-select"></div>

            <div class="map-info">
                <h3>Multi-Model Ensemble Mean</h3>
                <p>Media pesata delle simulazioni probabilistiche d'ensemble (step 3h, 00–72h): <strong>50% ECMWF-ENS</strong>, <strong>25% GEFS</strong> e <strong>25% ICON-EPS</strong>.</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 2: DETERMINISTICO -->
    <div id="det" class="content-section">
        <div class="map-wrapper">
            <div class="controls-ensemble">
                <button class="btn-nav" onclick="cambiaMappa('det', -1)" title="Precedente">&lt;</button>
                <div id="label-det" class="label-display">Scadenza +000h</div>
                <select id="select-det" class="step-select" onchange="impostaMappa('det', Number(this.value))"></select>
                <button class="btn-nav" onclick="cambiaMappa('det', 1)" title="Successiva">&gt;</button>
            </div>

            <img id="img-det" src="mappa_deterministico_000h.png" alt="Mappa Multi-Model Deterministico">
            <div id="fallback-det" class="map-fallback">Immagine non disponibile per questa scadenza.</div>

            <div id="dots-det" class="quick-select"></div>

            <div class="map-info">
                <h3>Multi-Model Deterministico Ad Alta Risoluzione</h3>
                <p>Combinazione dei principali modelli deterministici (step 3h, 00–72h): <strong>50% ECMWF IFS</strong>, <strong>25% GFS</strong> e <strong>25% ICON</strong>.</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 2B: NEVE DETERMINISTICO -->
    <div id="neve" class="content-section">
        <div class="map-wrapper">
            <div class="controls-ensemble">
                <button class="btn-nav" onclick="cambiaMappa('neve', -1)" title="Precedente">&lt;</button>
                <div id="label-neve" class="label-display">Neve +000h</div>
                <select id="select-neve" class="step-select" onchange="impostaMappa('neve', Number(this.value))"></select>
                <button class="btn-nav" onclick="cambiaMappa('neve', 1)" title="Successiva">&gt;</button>
            </div>

            <img id="img-neve" src="mappa_neve_deterministico_000h.png" alt="Mappa Multi-Model Deterministico Neve">
            <div id="fallback-neve" class="map-fallback">Immagine non disponibile per questa scadenza.</div>

            <div id="dots-neve" class="quick-select"></div>

            <div class="map-info">
                <h3>Multi-Model Deterministico Neve (00–72h, step 3h)</h3>
                <p>Accumulo nevoso stimato (stima operativa 10:1) su finestre triorarie fino a 72h: <strong>50% ECMWF IFS</strong>, <strong>25% GFS</strong> e <strong>25% ICON</strong>.</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 2C: MINIMI DEPRESSIONARI -->
    <div id="minimi" class="content-section">
        <div class="map-wrapper">
            <div class="controls-ensemble">
                <button class="btn-nav" onclick="cambiaMappa('minimi', -1)" title="Precedente">&lt;</button>
                <div id="label-minimi" class="label-display">Pressione al suolo +000h</div>
                <select id="select-minimi" class="step-select" onchange="impostaMappa('minimi', Number(this.value))"></select>
                <button class="btn-nav" onclick="cambiaMappa('minimi', 1)" title="Successiva">&gt;</button>
            </div>

            <img id="img-minimi" src="mappa_minimi_pressione_000h.png" alt="Mappa Minimi Depressionari Multi-Modello">
            <div id="fallback-minimi" class="map-fallback">Immagine non disponibile per questa scadenza.</div>

            <div id="dots-minimi" class="quick-select"></div>

            <div class="map-info">
                <h3>Minimi Depressionari Consensuali &amp; Isobare Medie (00–72h, step 3h)</h3>
                <p>Campo medio ponderato di pressione al livello del mare (<strong>50% ECMWF</strong>, <strong>25% GFS</strong>, <strong>25% ICON</strong>) con isobare ogni 4 hPa, centri consensuali (<strong>L</strong> + valore hPa e accordo modelli) e spread dei singoli modelli.</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 3: AGRO-METEO -->
    <div id="agro" class="content-section">
        <div class="map-wrapper">
            <img src="mappe_sovrapposte_24h.png" alt="Mappe Agro-Meteo 24h" onerror="this.style.display='none'">
            <div class="map-info">
                <h3>Quadro Agro-Meteo Operativo (Centro Italia)</h3>
                <p>Rischio infezione fungina, pioggia cumulata, Evapotraspirazione (ET0) e Gradi Giorno (GDD).</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 4: FITOSANITARIO -->
    <div id="fito" class="content-section">
        <div class="map-wrapper">
            <img src="mappe_rischio_fitosanitario.png" alt="Mappa Rischio Fitosanitario Oidio e Bagnatura Fogliare" onerror="this.style.display='none'">
            <div class="map-info">
                <h3>Monitoraggio Rischio Fitosanitario e Bagnatura Fogliare</h3>
                <p>Stima del rischio di sviluppo per <strong>Oidio (Uncinula necator)</strong> e conteggio delle <strong>Ore di Bagnatura Fogliare (LWD)</strong> nelle 24 ore per la prevenzione di Peronospora e Botrite.</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 5: BILANCIO IDRICO & VPD -->
    <div id="idrico" class="content-section">
        <div class="map-wrapper">
            <img src="mappe_bilancio_idrico.png" alt="Mappa Bilancio Idrico e Deficit Pressione Vapore VPD" onerror="this.style.display='none'">
            <div class="map-info">
                <h3>Bilancio Idrico (P - ET0) e Deficit di Pressione di Vapore (VPD)</h3>
                <p>Mappa del deficit/surplus idrico (mm/giorno) combinata con il valore di <strong>VPD (kPa)</strong> per identificare situazioni di stress stomatico e blocco traspirativo della vite.</p>
            </div>
        </div>
    </div>

    <!-- SEZIONE 6: AGRO-CLIMA -->
    <div id="clima" class="content-section">
        <div class="map-wrapper">
            <img src="mappe_bioclimatiche_huglin_winkler_era5.png" alt="Mappe Bioclimatiche ERA5" onerror="this.style.display='none'">
            <div class="map-info">
                <h3>Zonazione Agro-Climatica Viticola (ERA5 Historical)</h3>
                <p>Indici bioclimatici storici di <strong>Huglin (HI)</strong> e <strong>Winkler (WI)</strong> per la viticoltura.</p>
            </div>
        </div>
    </div>

    <footer>
        Elaborazione dati &amp; Grafica: <strong>Delfry</strong>
    </footer>
</div>

<script>
    function openTab(evt, tabName) {
        const tabcontent = document.getElementsByClassName("content-section");
        for (let i = 0; i < tabcontent.length; i++) {
            tabcontent[i].classList.remove("active");
        }
        const tablinks = document.getElementsByClassName("tab-btn");
        for (let i = 0; i < tablinks.length; i++) {
            tablinks[i].classList.remove("active");
        }
        document.getElementById(tabName).classList.add("active");
        evt.currentTarget.classList.add("active");
    }

    function buildSteps(prefix, titlePrefix, stepHours = 3, maxHours = 72) {
        const items = [];
        for (let h = 0; h <= maxHours; h += stepHours) {
            const hh = String(h).padStart(3, '0');
            const hhShort = String(h).padStart(2, '0');
            items.push({
                hour: h,
                src: `${prefix}_${hh}h.png`,
                shortLabel: `+${hhShort}h`,
                label: `${titlePrefix} +${hhShort}h`
            });
        }
        return items;
    }

    const galleries = {
        ens: {
            items: buildSteps('mappa_ensemble_intervallo', 'Accumulo'),
            index: 0
        },
        det: {
            items: buildSteps('mappa_deterministico', 'Accumulo'),
            index: 0
        },
        neve: {
            items: buildSteps('mappa_neve_deterministico', 'Neve'),
            index: 0
        },
        minimi: {
            items: buildSteps('mappa_minimi_pressione', 'Pressione al suolo'),
            index: 0
        }
    };

    function initGalleries() {
        Object.keys(galleries).forEach((key) => {
            const g = galleries[key];
            const selectEl = document.getElementById(`select-${key}`);
            const dotsEl = document.getElementById(`dots-${key}`);
            const imgEl = document.getElementById(`img-${key}`);
            const fallbackEl = document.getElementById(`fallback-${key}`);

            selectEl.innerHTML = '';
            dotsEl.innerHTML = '';

            g.items.forEach((item, idx) => {
                const opt = document.createElement('option');
                opt.value = idx;
                opt.textContent = item.shortLabel;
                selectEl.appendChild(opt);

                const dot = document.createElement('span');
                dot.className = 'dot' + (idx === 0 ? ' active' : '');
                dot.textContent = item.shortLabel;
                dot.onclick = () => impostaMappa(key, idx);
                dotsEl.appendChild(dot);
            });

            imgEl.onerror = () => {
                imgEl.style.display = 'none';
                fallbackEl.style.display = 'block';
                fallbackEl.textContent = `File non trovato: ${g.items[g.index].src}`;
            };

            imgEl.onload = () => {
                imgEl.style.display = 'inline-block';
                fallbackEl.style.display = 'none';
            };

            aggiornaMappa(key, false);
        });
    }

    function aggiornaMappa(key, bustCache = true) {
        const g = galleries[key];
        const item = g.items[g.index];
        const imgEl = document.getElementById(`img-${key}`);
        const labelEl = document.getElementById(`label-${key}`);
        const selectEl = document.getElementById(`select-${key}`);
        const dots = document.querySelectorAll(`#dots-${key} .dot`);

        labelEl.innerText = item.label;
        selectEl.value = String(g.index);

        dots.forEach((dot, idx) => {
            dot.classList.toggle('active', idx === g.index);
        });

        const nextSrc = bustCache ? `${item.src}?v=${Date.now()}` : item.src;
        imgEl.style.opacity = '0.35';
        setTimeout(() => {
            imgEl.src = nextSrc;
            imgEl.style.opacity = '1';
        }, 120);
    }

    function cambiaMappa(key, direzione) {
        const g = galleries[key];
        g.index = (g.index + direzione + g.items.length) % g.items.length;
        aggiornaMappa(key, true);
    }

    function impostaMappa(key, index) {
        const g = galleries[key];
        g.index = Math.max(0, Math.min(g.items.length - 1, index));
        aggiornaMappa(key, true);
    }

    document.addEventListener('keydown', function(e) {
        const activeTab = document.querySelector('.content-section.active');
        if (!activeTab) return;
        const key = activeTab.id;
        if (!galleries[key]) return;

        if (e.key === "ArrowLeft") cambiaMappa(key, -1);
        if (e.key === "ArrowRight") cambiaMappa(key, 1);
    });

    initGalleries();
</script>

</body>
</html>
