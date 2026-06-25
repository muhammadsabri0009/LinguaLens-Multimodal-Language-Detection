"""Static content for the LinguaLens PrismOS interface."""

from __future__ import annotations


APP_TITLE = "LinguaLens — Multimodal Language Intelligence"


DEFAULT_OUTPUT = """
<div class="ll-empty-state">
    <div class="ll-empty-orbit" aria-hidden="true">
        <span></span><span></span><span></span>
        <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M4 12h16M12 4a13 13 0 0 1 0 16M12 4a13 13 0 0 0 0 16"/></svg>
    </div>
    <div class="ll-empty-copy">
        <span class="ll-kicker">Result canvas</span>
        <h3>Your language signal will appear here.</h3>
        <p>Add an input, start analysis, and LinguaLens will surface the final decision first—without burying you in diagnostics.</p>
    </div>
</div>
"""


BRAND_SVG = """
<svg viewBox="0 0 64 64" aria-hidden="true">
    <defs>
        <linearGradient id="ll-logo-gradient" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stop-color="#ff8a5b"/>
            <stop offset=".45" stop-color="#8c6cff"/>
            <stop offset="1" stop-color="#44d8ff"/>
        </linearGradient>
        <filter id="ll-logo-glow"><feGaussianBlur stdDeviation="2.2" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    </defs>
    <path d="M18 13c10-8 28-7 35 6 7 13-2 30-17 34-14 4-29-4-31-17-2-10 4-19 13-23Z" fill="none" stroke="url(#ll-logo-gradient)" stroke-width="4" stroke-linecap="round" filter="url(#ll-logo-glow)"/>
    <path d="M17 35c7-12 16-18 27-14 8 3 11 11 6 18-5 8-17 11-27 6-4-2-7-5-6-10Z" fill="none" stroke="url(#ll-logo-gradient)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="42" cy="29" r="4" fill="#b7ff7a"/>
</svg>
"""


TOPBAR_HTML = f"""
<div class="ll-scroll-progress" id="ll-scroll-progress"></div>
<header class="ll-topbar" id="ll-topbar">
    <button type="button" class="ll-brand" data-ll-tab="home-tab" aria-label="Open LinguaLens home">
        <span class="ll-brand-symbol">{BRAND_SVG}</span>
        <span class="ll-brand-wordmark">
            <strong>LinguaLens</strong>
            <small>PrismOS · language intelligence</small>
        </span>
    </button>

    <nav class="ll-main-nav" aria-label="Primary navigation">
        <button type="button" class="ll-nav-link is-active" data-ll-tab="home-tab"><span>Home</span></button>
        <button type="button" class="ll-nav-link" data-ll-tab="text-tab"><span>Detect</span></button>
        <button type="button" class="ll-nav-link" data-ll-tab="evaluation-tab"><span>Evaluate</span></button>
        <button type="button" class="ll-nav-link" data-ll-tab="about-tab"><span>About</span></button>
    </nav>

    <div class="ll-topbar-actions">
        <button type="button" class="ll-command-button" id="ll-command-open" aria-label="Open command palette">
            <svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h10"/></svg>
            <span>Navigate</span><kbd>Alt K</kbd>
        </button>
        <div class="ll-online-chip"><i></i><span>Local engine</span></div>
        <button type="button" class="ll-theme-button" id="ll-theme-toggle" aria-label="Toggle theme">
            <svg class="ll-theme-moon" viewBox="0 0 24 24"><path d="M20 15.4A8.6 8.6 0 0 1 8.6 4 8.7 8.7 0 1 0 20 15.4Z"/></svg>
            <svg class="ll-theme-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
        </button>
    </div>
</header>

<div class="ll-command-backdrop" id="ll-command-backdrop" aria-hidden="true">
    <section class="ll-command-palette" role="dialog" aria-modal="true" aria-label="LinguaLens navigation">
        <div class="ll-command-head">
            <div><span class="ll-kicker">Quick navigation</span><h3>Where do you want to go?</h3></div>
            <button type="button" id="ll-command-close" aria-label="Close command palette">×</button>
        </div>
        <div class="ll-command-grid">
            <button type="button" data-ll-tab="text-tab"><b>01</b><span>Text intelligence</span><small>Paste or type text</small></button>
            <button type="button" data-ll-tab="image-tab"><b>02</b><span>Visual OCR</span><small>Read text from images</small></button>
            <button type="button" data-ll-tab="file-tab"><b>03</b><span>Document scan</span><small>TXT, PDF and DOCX</small></button>
            <button type="button" data-ll-tab="csv-tab"><b>04</b><span>CSV batch</span><small>Process datasets</small></button>
            <button type="button" data-ll-tab="voice-tab"><b>05</b><span>Voice intelligence</span><small>Analyze spoken language</small></button>
            <button type="button" data-ll-tab="evaluation-tab"><b>06</b><span>Evaluation lab</span><small>Compare all models</small></button>
        </div>
        <div class="ll-command-foot"><span>Tip: press <kbd>Esc</kbd> to close</span><span>LinguaLens runs locally after model setup.</span></div>
    </section>
</div>
"""


def _icon(name: str) -> str:
    icons = {
        "text": '<svg viewBox="0 0 24 24"><path d="M5 5h14M5 10h14M5 15h9M5 19h6"/></svg>',
        "image": '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="m5 18 5-5 3 3 2-2 4 4"/></svg>',
        "file": '<svg viewBox="0 0 24 24"><path d="M6 3h8l4 4v14H6z"/><path d="M14 3v5h5M9 13h6M9 17h6"/></svg>',
        "csv": '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M3 10h18M9 4v16M15 4v16"/></svg>',
        "voice": '<svg viewBox="0 0 24 24"><rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/></svg>',
        "evaluation": '<svg viewBox="0 0 24 24"><path d="M4 20V11M10 20V5M16 20v-8M22 20H2"/><path d="m4 8 5-3 6 4 5-6"/></svg>',
        "about": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/></svg>',
    }
    return icons[name]


def _bento_card(
    tab_id: str,
    icon: str,
    number: str,
    title: str,
    description: str,
    tags: tuple[str, ...],
    card_class: str,
) -> str:
    tag_html = "".join(f"<span>{tag}</span>" for tag in tags)
    return f"""
<button class="ll-bento-card {card_class} ll-tilt-card reveal-on-scroll" type="button" data-ll-tab="{tab_id}">
    <span class="ll-card-light"></span>
    <span class="ll-card-index">{number}</span>
    <span class="ll-card-icon">{_icon(icon)}</span>
    <span class="ll-card-copy">
        <strong>{title}</strong>
        <small>{description}</small>
    </span>
    <span class="ll-card-tags">{tag_html}</span>
    <span class="ll-card-arrow"><svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg></span>
    <span class="ll-card-visual" aria-hidden="true"></span>
</button>
"""


HOME_HTML = f"""
<main class="ll-home" id="ll-home">
    <section class="ll-hero-section">
        <div class="ll-hero-noise"></div>
        <div class="ll-hero-mesh"></div>
        <div class="ll-hero-glow ll-glow-a"></div>
        <div class="ll-hero-glow ll-glow-b"></div>

        <div class="ll-hero-content reveal-on-scroll">
            <div class="ll-hero-badge"><i></i><span>Multimodal NLP · explainable by design</span></div>
            <h1>Language intelligence<br><span>without the interface noise.</span></h1>
            <p>Detect written, visual, document, dataset, and spoken language through one polished local-first command centre.</p>
            <div class="ll-hero-actions">
                <button type="button" class="ll-primary-cta ll-magnetic" data-ll-scroll="ll-workspace-launcher">
                    <span>Launch a workspace</span>
                    <svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
                </button>
                <button type="button" class="ll-secondary-cta ll-magnetic" data-ll-tab="evaluation-tab">
                    <span>Open evaluation lab</span>
                    {_icon('evaluation')}
                </button>
            </div>
            <div class="ll-hero-proof">
                <div><strong>5</strong><span>input modalities</span></div>
                <div><strong>4</strong><span>decision engines</span></div>
                <div><strong>1</strong><span>clear final answer</span></div>
            </div>
        </div>

        <div class="ll-hero-machine reveal-on-scroll" aria-hidden="true">
            <div class="ll-machine-frame">
                <div class="ll-machine-topline"><span>LINGUALENS / PRISM ENGINE</span><i></i></div>
                <div class="ll-machine-core">
                    <div class="ll-radar-ring ring-one"></div>
                    <div class="ll-radar-ring ring-two"></div>
                    <div class="ll-radar-ring ring-three"></div>
                    <div class="ll-radar-scan"></div>
                    <div class="ll-core-logo">{BRAND_SVG}</div>
                    <span class="ll-node node-a"></span><span class="ll-node node-b"></span><span class="ll-node node-c"></span><span class="ll-node node-d"></span>
                </div>
                <div class="ll-machine-readout">
                    <div><span>Transformer</span><b>ONLINE</b></div>
                    <div><span>OCR router</span><b>READY</b></div>
                    <div><span>Acoustic LID</span><b>STANDBY</b></div>
                </div>
            </div>
            <div class="ll-floating-label label-a">Script routing</div>
            <div class="ll-floating-label label-b">Hybrid consensus</div>
            <div class="ll-floating-label label-c">Confidence calibration</div>
        </div>
    </section>

    <section class="ll-section-shell" id="ll-workspace-launcher">
        <div class="ll-section-heading reveal-on-scroll">
            <div><span class="ll-kicker">Workspace launcher</span><h2>Choose the signal you want to understand.</h2></div>
            <p>Each workspace opens as a focused tool—no crowded dashboard and no irrelevant controls.</p>
        </div>

        <div class="ll-bento-grid">
            {_bento_card('text-tab','text','01','Text intelligence','Paste natural text and receive one clear decision with optional model evidence.',('Transformer','Custom ML','Hybrid'),'ll-bento-text')}
            {_bento_card('image-tab','image','02','Visual OCR','Read text from screenshots, photos, posters, and captured documents.',('OCR','Script routing','Quality gate'),'ll-bento-image')}
            {_bento_card('file-tab','file','03','Document intelligence','Process TXT, DOCX, native PDFs, and scanned PDFs automatically.',('PDF OCR','DOCX','TXT'),'ll-bento-file')}
            {_bento_card('voice-tab','voice','04','Voice intelligence','Analyze speech through acoustic evidence, transcription, and revalidation.',('Whisper','Acoustic LID','Consensus'),'ll-bento-voice')}
            {_bento_card('csv-tab','csv','05','Dataset batch','Detect languages across CSV rows with controlled batching and exports.',('CSV','Batch','Download'),'ll-bento-csv')}
            {_bento_card('evaluation-tab','evaluation','06','Evaluation laboratory','Compare all models with accuracy, precision, recall, F1, and error analysis.',('Metrics','Confusion matrix','Reports'),'ll-bento-evaluation')}
            {_bento_card('about-tab','about','07','Inside LinguaLens','Explore the architecture, active models, workflow, and project capabilities.',('Architecture','Stack','About'),'ll-bento-about')}
        </div>
    </section>

    <section class="ll-process-section">
        <div class="ll-section-heading reveal-on-scroll">
            <div><span class="ll-kicker">One consistent flow</span><h2>From raw signal to an explainable answer.</h2></div>
            <p>The interface keeps technical depth available without forcing every user to read it.</p>
        </div>
        <div class="ll-process-track reveal-on-scroll">
            <article><span>01</span><div><strong>Capture</strong><small>Text, image, document, dataset, or voice enters the selected workspace.</small></div></article>
            <article><span>02</span><div><strong>Route</strong><small>LinguaLens chooses the correct preprocessing, script, OCR, or acoustic path.</small></div></article>
            <article><span>03</span><div><strong>Reason</strong><small>Transformer, custom ML, baseline, rules, and quality evidence are reconciled.</small></div></article>
            <article><span>04</span><div><strong>Present</strong><small>The final language appears first; detailed diagnostics remain optional.</small></div></article>
        </div>
    </section>

    <section class="ll-engine-section reveal-on-scroll">
        <div class="ll-engine-copy">
            <span class="ll-kicker">Built for demonstration and evaluation</span>
            <h2>A serious NLP project presented like a real product.</h2>
            <p>Every workspace follows the same visual language, while the Evaluation Lab exposes the deeper academic evidence needed for reports and viva.</p>
            <button type="button" class="ll-inline-link" data-ll-tab="evaluation-tab">Inspect model performance <span>→</span></button>
        </div>
        <div class="ll-engine-stack">
            <div><span>XLM-R</span><strong>Transformer intelligence</strong><i>Semantic language evidence</i></div>
            <div><span>TF-IDF</span><strong>Custom classifier</strong><i>Project-trained ML evidence</i></div>
            <div><span>OCR</span><strong>Automatic script router</strong><i>Visual and scanned document text</i></div>
            <div><span>ASR</span><strong>Acoustic voice pipeline</strong><i>Speech evidence and revalidation</i></div>
        </div>
    </section>
</main>
"""


ABOUT_HTML = f"""
<section class="ll-about-page">
    <div class="ll-about-hero reveal-on-scroll">
        <div>
            <span class="ll-kicker">About the system</span>
            <h1>One language platform.<br><span>Multiple forms of evidence.</span></h1>
            <p>LinguaLens is a multimodal NLP language-detection project that combines transformer inference, a custom machine-learning classifier, OCR, script analysis, Roman Urdu rules, and acoustic language evidence.</p>
        </div>
        <div class="ll-about-mark">{BRAND_SVG}</div>
    </div>

    <div class="ll-about-grid">
        <article class="reveal-on-scroll"><span>01</span><h3>Problem</h3><p>Language can arrive as typed text, screenshots, scanned documents, CSV datasets, or spoken audio. A single detector is not enough for all of these forms.</p></article>
        <article class="reveal-on-scroll"><span>02</span><h3>Approach</h3><p>Each modality uses its own preprocessing and evidence path before the final hybrid decision layer presents one result.</p></article>
        <article class="reveal-on-scroll"><span>03</span><h3>Explainability</h3><p>Users see a compact answer first. Model rankings, OCR diagnostics, transcripts, and evaluation details remain available on demand.</p></article>
        <article class="reveal-on-scroll"><span>04</span><h3>Evaluation</h3><p>The Evaluation Lab measures Transformer, Custom ML, Baseline, and Hybrid performance using standard classification metrics.</p></article>
    </div>

    <div class="ll-architecture-panel reveal-on-scroll">
        <div class="ll-architecture-copy"><span class="ll-kicker">Active architecture</span><h2>The LinguaLens decision stack</h2><p>A modular pipeline keeps each modality independent while allowing the final system to reuse the strongest available evidence.</p></div>
        <div class="ll-architecture-flow">
            <div><b>INPUT</b><span>Text · Image · File · CSV · Voice</span></div>
            <i>→</i>
            <div><b>PREPROCESS</b><span>Cleaning · OCR · ASR · Script routing</span></div>
            <i>→</i>
            <div><b>MODELS</b><span>Transformer · Custom ML · Baseline · Rules</span></div>
            <i>→</i>
            <div><b>OUTPUT</b><span>Language · Confidence · Evidence</span></div>
        </div>
    </div>
</section>
"""


FOOTER_HTML = f"""
<footer class="ll-footer">
    <div class="ll-footer-brand"><span>{BRAND_SVG}</span><div><strong>LinguaLens</strong><small>Multimodal Language Intelligence</small></div></div>
    <div class="ll-footer-meta"><span>Transformer</span><span>Custom ML</span><span>OCR</span><span>Acoustic LID</span></div>
    <div class="ll-footer-signature"><span>BS Computer Science · NLP Project</span><strong>Muhammad Sabri</strong></div>
</footer>
"""
