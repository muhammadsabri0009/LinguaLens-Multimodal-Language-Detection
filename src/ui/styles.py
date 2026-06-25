"""PrismOS visual system for LinguaLens.

The selectors rely primarily on explicit elem_id / elem_classes assigned by the
interface so the design remains stable across Gradio updates.
"""

CUSTOM_CSS = r"""
/* ======================================================================
   LINGUALENS PRISMOS — TOKENS
   ====================================================================== */

:root,
:root[data-ll-theme="dark"] {
    --ll-bg: #07070b;
    --ll-bg-2: #0b0c13;
    --ll-bg-3: #10111a;
    --ll-panel: rgba(17, 18, 28, .78);
    --ll-panel-solid: #12131d;
    --ll-panel-soft: rgba(255,255,255,.035);
    --ll-card: rgba(18, 19, 30, .74);
    --ll-card-hover: rgba(25, 26, 40, .92);
    --ll-field: rgba(8, 9, 15, .78);
    --ll-border: rgba(255,255,255,.09);
    --ll-border-strong: rgba(255,255,255,.17);
    --ll-text: #f6f3ff;
    --ll-heading: #ffffff;
    --ll-muted: #aca9bd;
    --ll-muted-2: #777487;
    --ll-coral: #ff855f;
    --ll-violet: #8a6dff;
    --ll-blue: #45d4ff;
    --ll-lime: #b8ff78;
    --ll-pink: #ff70b8;
    --ll-good: #68eda9;
    --ll-warn: #ffc66e;
    --ll-danger: #ff7085;
    --ll-shadow: rgba(0,0,0,.45);
    --ll-shadow-soft: rgba(0,0,0,.24);
    --ll-nav: rgba(7,7,11,.72);
    --ll-grid: rgba(255,255,255,.045);
    --ll-noise-opacity: .045;
    --ll-white-glow: rgba(255,255,255,.08);
    --ll-ease: cubic-bezier(.2,.8,.2,1);
    color-scheme: dark;
}

:root[data-ll-theme="light"] {
    --ll-bg: #f6f5fb;
    --ll-bg-2: #eeedf5;
    --ll-bg-3: #e8e7f0;
    --ll-panel: rgba(255,255,255,.78);
    --ll-panel-solid: #ffffff;
    --ll-panel-soft: rgba(32,25,61,.035);
    --ll-card: rgba(255,255,255,.76);
    --ll-card-hover: rgba(255,255,255,.96);
    --ll-field: rgba(250,249,253,.9);
    --ll-border: rgba(35,29,58,.10);
    --ll-border-strong: rgba(35,29,58,.18);
    --ll-text: #242032;
    --ll-heading: #0f0c18;
    --ll-muted: #625e71;
    --ll-muted-2: #8a8597;
    --ll-coral: #ed6740;
    --ll-violet: #6e50e8;
    --ll-blue: #008ec0;
    --ll-lime: #61a829;
    --ll-pink: #d7478e;
    --ll-good: #16885a;
    --ll-warn: #a96500;
    --ll-danger: #c63350;
    --ll-shadow: rgba(41,31,77,.14);
    --ll-shadow-soft: rgba(41,31,77,.08);
    --ll-nav: rgba(247,246,251,.78);
    --ll-grid: rgba(24,18,48,.055);
    --ll-noise-opacity: .025;
    --ll-white-glow: rgba(255,255,255,.72);
    color-scheme: light;
}

/* ======================================================================
   RESET + GLOBAL CANVAS
   ====================================================================== */

html { scroll-behavior: smooth; background: var(--ll-bg) !important; }
body {
    margin: 0 !important;
    background:
        radial-gradient(circle at calc(var(--ll-mx, 50%) * 1) calc(var(--ll-my, 20%) * 1), rgba(138,109,255,.11), transparent 24rem),
        radial-gradient(circle at 92% 8%, rgba(69,212,255,.08), transparent 26rem),
        var(--ll-bg) !important;
    color: var(--ll-text) !important;
    overflow-x: hidden;
}

body::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: -2;
    pointer-events: none;
    background-image:
        linear-gradient(var(--ll-grid) 1px, transparent 1px),
        linear-gradient(90deg, var(--ll-grid) 1px, transparent 1px);
    background-size: 54px 54px;
    mask-image: linear-gradient(to bottom, black, transparent 72%);
}

body::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 99999;
    pointer-events: none;
    opacity: var(--ll-noise-opacity);
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.55'/%3E%3C/svg%3E");
    mix-blend-mode: soft-light;
}

.gradio-container {
    width: 100% !important;
    max-width: none !important;
    min-height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
    color: var(--ll-text) !important;
    background: transparent !important;
    font-family: "Segoe UI Variable", "Aptos", "Inter", "Segoe UI", sans-serif !important;
}

.gradio-container * { box-sizing: border-box; }
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container strong { color: var(--ll-heading); }
.gradio-container p,
.gradio-container span,
.gradio-container label,
.gradio-container li { color: inherit; }
footer:not(.ll-footer) { display: none !important; }

.ll-scroll-progress {
    position: fixed;
    z-index: 3000;
    top: 0;
    left: 0;
    width: var(--ll-scroll-progress, 0%);
    height: 2px;
    background: linear-gradient(90deg, var(--ll-coral), var(--ll-violet), var(--ll-blue), var(--ll-lime));
    box-shadow: 0 0 18px rgba(138,109,255,.75);
    transition: width .08s linear;
}

/* ======================================================================
   TOP BAR + COMMAND PALETTE
   ====================================================================== */

.ll-topbar {
    position: sticky;
    top: 0;
    z-index: 2000;
    width: 100%;
    min-height: 82px;
    display: grid;
    grid-template-columns: minmax(220px, 1fr) auto minmax(280px, 1fr);
    align-items: center;
    gap: 24px;
    padding: 14px clamp(22px, 4vw, 72px);
    background: var(--ll-nav);
    border-bottom: 1px solid transparent;
    backdrop-filter: blur(24px) saturate(140%);
    -webkit-backdrop-filter: blur(24px) saturate(140%);
    transition: min-height .28s var(--ll-ease), border-color .28s ease, box-shadow .28s ease;
}

.ll-topbar.is-scrolled {
    min-height: 68px;
    border-bottom-color: var(--ll-border);
    box-shadow: 0 18px 55px var(--ll-shadow-soft);
}

.ll-brand {
    justify-self: start;
    display: inline-flex;
    align-items: center;
    gap: 12px;
    padding: 0;
    border: 0;
    background: transparent;
    cursor: pointer;
}

.ll-brand-symbol {
    display: grid;
    place-items: center;
    width: 48px;
    height: 48px;
    border-radius: 17px;
    background: linear-gradient(145deg, rgba(255,133,95,.10), rgba(138,109,255,.11), rgba(69,212,255,.08));
    border: 1px solid var(--ll-border-strong);
    box-shadow: inset 0 0 22px rgba(255,255,255,.04), 0 9px 30px rgba(0,0,0,.16);
}
.ll-brand-symbol svg { width: 39px; height: 39px; }
.ll-brand-wordmark { display: flex; flex-direction: column; text-align: left; }
.ll-brand-wordmark strong { font-size: 19px; letter-spacing: -.04em; line-height: 1; }
.ll-brand-wordmark small { margin-top: 5px; color: var(--ll-muted-2); font-size: 10px; font-weight: 750; letter-spacing: .11em; text-transform: uppercase; }

.ll-main-nav {
    justify-self: center;
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 5px;
    border: 1px solid var(--ll-border);
    border-radius: 16px;
    background: var(--ll-panel-soft);
}

.ll-nav-link {
    position: relative;
    padding: 10px 16px;
    border: 0;
    border-radius: 11px;
    background: transparent;
    color: var(--ll-muted);
    font-size: 13px;
    font-weight: 750;
    cursor: pointer;
    overflow: hidden;
    transition: color .22s ease, background .22s ease, transform .22s var(--ll-ease);
}
.ll-nav-link:hover { color: var(--ll-heading); transform: translateY(-1px); }
.ll-nav-link.is-active { color: var(--ll-heading); background: var(--ll-card-hover); box-shadow: 0 8px 24px var(--ll-shadow-soft); }
.ll-nav-link.is-active::after {
    content: "";
    position: absolute;
    left: 18px; right: 18px; bottom: 4px;
    height: 2px;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--ll-coral), var(--ll-violet), var(--ll-blue));
}

.ll-topbar-actions { justify-self: end; display: flex; align-items: center; gap: 9px; }
.ll-command-button,
.ll-theme-button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid var(--ll-border);
    color: var(--ll-text);
    background: var(--ll-panel-soft);
    cursor: pointer;
    transition: transform .2s var(--ll-ease), background .2s ease, border-color .2s ease;
}
.ll-command-button { gap: 9px; height: 42px; padding: 0 12px; border-radius: 13px; font-size: 12px; font-weight: 720; }
.ll-command-button svg { width: 17px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; }
.ll-command-button kbd { padding: 3px 6px; border: 1px solid var(--ll-border); border-radius: 6px; color: var(--ll-muted-2); background: var(--ll-bg-2); font-size: 9px; }
.ll-command-button:hover,
.ll-theme-button:hover { transform: translateY(-2px); border-color: var(--ll-border-strong); background: var(--ll-card-hover); }

.ll-online-chip { display: inline-flex; align-items: center; gap: 8px; padding: 9px 11px; border: 1px solid var(--ll-border); border-radius: 999px; color: var(--ll-muted); background: var(--ll-panel-soft); font-size: 10px; font-weight: 800; letter-spacing: .06em; text-transform: uppercase; }
.ll-online-chip i { width: 7px; height: 7px; border-radius: 50%; background: var(--ll-good); box-shadow: 0 0 0 5px color-mix(in srgb, var(--ll-good) 12%, transparent), 0 0 14px var(--ll-good); animation: ll-pulse 2.2s ease infinite; }

.ll-theme-button { width: 42px; height: 42px; border-radius: 13px; }
.ll-theme-button svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
:root[data-ll-theme="dark"] .ll-theme-sun { display: none; }
:root[data-ll-theme="light"] .ll-theme-moon { display: none; }

.ll-command-backdrop {
    position: fixed;
    inset: 0;
    z-index: 4000;
    display: grid;
    place-items: start center;
    padding: 11vh 20px 20px;
    background: rgba(5,5,9,.62);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    opacity: 0;
    visibility: hidden;
    transition: opacity .22s ease, visibility .22s ease;
}
.ll-command-backdrop.is-open { opacity: 1; visibility: visible; }
.ll-command-palette {
    width: min(760px, 100%);
    padding: 22px;
    border: 1px solid var(--ll-border-strong);
    border-radius: 28px;
    background: color-mix(in srgb, var(--ll-panel-solid) 94%, transparent);
    box-shadow: 0 40px 100px rgba(0,0,0,.38);
    transform: translateY(-16px) scale(.97);
    transition: transform .26s var(--ll-ease);
}
.ll-command-backdrop.is-open .ll-command-palette { transform: translateY(0) scale(1); }
.ll-command-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; padding: 3px 4px 18px; }
.ll-command-head h3 { margin: 5px 0 0; font-size: 25px; letter-spacing: -.035em; }
.ll-command-head > button { width: 36px; height: 36px; border: 1px solid var(--ll-border); border-radius: 11px; color: var(--ll-text); background: var(--ll-panel-soft); font-size: 22px; cursor: pointer; }
.ll-command-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
.ll-command-grid button { display: grid; grid-template-columns: 38px 1fr; grid-template-rows: auto auto; align-items: center; gap: 2px 11px; padding: 15px; border: 1px solid var(--ll-border); border-radius: 16px; text-align: left; color: var(--ll-text); background: var(--ll-panel-soft); cursor: pointer; transition: transform .2s var(--ll-ease), border-color .2s ease, background .2s ease; }
.ll-command-grid button:hover { transform: translateY(-2px); border-color: var(--ll-border-strong); background: var(--ll-card-hover); }
.ll-command-grid b { grid-row: 1 / span 2; display: grid; place-items: center; width: 38px; height: 38px; border-radius: 12px; color: var(--ll-violet); background: color-mix(in srgb, var(--ll-violet) 10%, transparent); font-size: 11px; }
.ll-command-grid span { font-weight: 800; color: var(--ll-heading); }
.ll-command-grid small { color: var(--ll-muted-2); font-size: 11px; }
.ll-command-foot { display: flex; justify-content: space-between; gap: 18px; padding: 17px 5px 2px; color: var(--ll-muted-2); font-size: 10px; }
.ll-command-foot kbd { padding: 2px 5px; border: 1px solid var(--ll-border); border-radius: 5px; }

/* ======================================================================
   HIDDEN PRIMARY TAB BAR + PAGE CONTAINERS
   ====================================================================== */

#ll-app-tabs { width: 100%; background: transparent !important; border: 0 !important; }
#ll-app-tabs > .tab-nav { display: none !important; }
#ll-app-tabs > div > .tab-nav { display: none !important; }
#ll-app-tabs .tabitem { padding: 0 !important; border: 0 !important; background: transparent !important; }
#home-tab,
#text-tab,
#image-tab,
#file-tab,
#csv-tab,
#voice-tab,
#evaluation-tab,
#about-tab { width: 100% !important; padding: 0 !important; background: transparent !important; border: 0 !important; }

/* ======================================================================
   HOME / HERO
   ====================================================================== */

.ll-home { width: 100%; }
.ll-kicker,
.ll-eyebrow { display: inline-flex; align-items: center; gap: 8px; color: var(--ll-violet) !important; font-size: 10px; font-weight: 850; letter-spacing: .16em; text-transform: uppercase; }

.ll-hero-section {
    position: relative;
    isolation: isolate;
    min-height: calc(100vh - 82px);
    display: grid;
    grid-template-columns: minmax(0, 1.02fr) minmax(420px, .98fr);
    align-items: center;
    gap: clamp(42px, 7vw, 110px);
    padding: clamp(70px, 9vw, 130px) clamp(24px, 6vw, 110px) clamp(80px, 10vw, 145px);
    overflow: hidden;
}
.ll-hero-noise { position: absolute; inset: 0; z-index: -1; opacity: .22; background: radial-gradient(circle at 28% 32%, rgba(255,133,95,.12), transparent 25rem), radial-gradient(circle at 74% 60%, rgba(138,109,255,.17), transparent 29rem); }
.ll-hero-mesh { position: absolute; z-index: -2; inset: 0; background-image: linear-gradient(105deg, transparent 48%, rgba(138,109,255,.055) 49%, rgba(138,109,255,.055) 51%, transparent 52%), linear-gradient(15deg, transparent 48%, rgba(69,212,255,.04) 49%, rgba(69,212,255,.04) 51%, transparent 52%); background-size: 82px 82px; mask-image: radial-gradient(circle at 70% 50%, black, transparent 68%); }
.ll-hero-glow { position: absolute; z-index: -1; border-radius: 50%; filter: blur(4px); pointer-events: none; }
.ll-glow-a { width: 460px; height: 460px; right: -110px; top: 40px; background: radial-gradient(circle, rgba(69,212,255,.10), transparent 67%); animation: ll-float 10s ease-in-out infinite; }
.ll-glow-b { width: 380px; height: 380px; left: 26%; bottom: -180px; background: radial-gradient(circle, rgba(255,112,184,.10), transparent 67%); animation: ll-float 13s ease-in-out -4s infinite; }

.ll-hero-content { max-width: 780px; }
.ll-hero-badge { display: inline-flex; align-items: center; gap: 9px; padding: 8px 12px; margin-bottom: 26px; border: 1px solid var(--ll-border); border-radius: 999px; color: var(--ll-muted); background: var(--ll-panel-soft); font-size: 11px; font-weight: 760; }
.ll-hero-badge i { width: 7px; height: 7px; border-radius: 50%; background: var(--ll-coral); box-shadow: 0 0 18px var(--ll-coral); }
.ll-hero-content h1 { margin: 0; font-size: clamp(52px, 6.25vw, 104px); line-height: .94; letter-spacing: -.072em; font-weight: 780; }
.ll-hero-content h1 span { display: inline-block; margin-top: 12px; color: transparent; background: linear-gradient(90deg, var(--ll-coral), var(--ll-violet) 52%, var(--ll-blue)); -webkit-background-clip: text; background-clip: text; }
.ll-hero-content > p { max-width: 720px; margin: 29px 0 0; color: var(--ll-muted); font-size: clamp(16px, 1.5vw, 20px); line-height: 1.7; letter-spacing: -.015em; }
.ll-hero-actions { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 36px; }
.ll-primary-cta,
.ll-secondary-cta { display: inline-flex; align-items: center; justify-content: center; gap: 12px; min-height: 54px; padding: 0 19px; border-radius: 16px; font-size: 13px; font-weight: 850; cursor: pointer; transition: transform .24s var(--ll-ease), box-shadow .24s ease, border-color .24s ease; }
.ll-primary-cta { color: #0b0910; border: 0; background: linear-gradient(120deg, #ff9a72, #9b83ff 56%, #5ee3ff); box-shadow: 0 18px 42px rgba(138,109,255,.24); }
.ll-secondary-cta { color: var(--ll-text); border: 1px solid var(--ll-border-strong); background: var(--ll-panel-soft); }
.ll-primary-cta svg,
.ll-secondary-cta svg { width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.ll-primary-cta:hover,
.ll-secondary-cta:hover { transform: translateY(-3px); }
.ll-primary-cta:hover { box-shadow: 0 24px 54px rgba(138,109,255,.34); }
.ll-secondary-cta:hover { background: var(--ll-card-hover); border-color: var(--ll-border-strong); }
.ll-hero-proof { display: flex; flex-wrap: wrap; gap: 0; margin-top: 43px; border-top: 1px solid var(--ll-border); }
.ll-hero-proof div { display: flex; align-items: baseline; gap: 8px; min-width: 150px; padding: 17px 22px 0 0; margin-right: 22px; }
.ll-hero-proof strong { font-size: 24px; }
.ll-hero-proof span { color: var(--ll-muted-2); font-size: 11px; }

.ll-hero-machine { position: relative; display: grid; place-items: center; min-height: 570px; perspective: 1200px; }
.ll-machine-frame { position: relative; width: min(520px, 92%); aspect-ratio: .87; padding: 17px; border: 1px solid var(--ll-border-strong); border-radius: 38px; background: linear-gradient(145deg, rgba(255,255,255,.065), rgba(255,255,255,.012)); box-shadow: inset 0 1px 0 rgba(255,255,255,.08), 0 45px 120px rgba(0,0,0,.34); backdrop-filter: blur(18px); transform: rotateY(-7deg) rotateX(3deg); transition: transform .55s var(--ll-ease); overflow: hidden; }
.ll-machine-frame::before { content: ""; position: absolute; inset: -1px; border-radius: inherit; padding: 1px; background: linear-gradient(145deg, rgba(255,133,95,.55), rgba(138,109,255,.08), rgba(69,212,255,.42)); -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor; mask-composite: exclude; pointer-events: none; }
.ll-hero-machine:hover .ll-machine-frame { transform: rotateY(-2deg) rotateX(1deg) translateY(-7px); }
.ll-machine-topline { display: flex; justify-content: space-between; align-items: center; padding: 8px 10px 13px; color: var(--ll-muted-2); font-family: "Cascadia Code", monospace; font-size: 9px; letter-spacing: .12em; }
.ll-machine-topline i { width: 8px; height: 8px; border-radius: 50%; background: var(--ll-lime); box-shadow: 0 0 14px var(--ll-lime); }
.ll-machine-core { position: relative; display: grid; place-items: center; height: 73%; border: 1px solid var(--ll-border); border-radius: 28px; background: radial-gradient(circle at center, rgba(138,109,255,.14), transparent 38%), linear-gradient(145deg, rgba(3,4,9,.62), rgba(18,19,30,.58)); overflow: hidden; }
.ll-machine-core::before { content: ""; position: absolute; inset: 0; background: linear-gradient(var(--ll-grid) 1px, transparent 1px), linear-gradient(90deg, var(--ll-grid) 1px, transparent 1px); background-size: 27px 27px; }
.ll-radar-ring { position: absolute; border: 1px solid rgba(138,109,255,.31); border-radius: 50%; }
.ring-one { width: 70%; aspect-ratio: 1; animation: ll-ring-spin 18s linear infinite; }
.ring-two { width: 48%; aspect-ratio: 1; border-style: dashed; border-color: rgba(69,212,255,.32); animation: ll-ring-spin 12s linear reverse infinite; }
.ring-three { width: 26%; aspect-ratio: 1; border-color: rgba(255,133,95,.38); animation: ll-pulse-ring 3.2s ease infinite; }
.ll-radar-scan { position: absolute; width: 44%; height: 1px; transform-origin: left center; left: 50%; top: 50%; background: linear-gradient(90deg, rgba(184,255,120,.8), transparent); animation: ll-scan 6s linear infinite; }
.ll-core-logo { position: relative; z-index: 2; display: grid; place-items: center; width: 116px; height: 116px; border-radius: 36px; background: rgba(7,7,11,.56); border: 1px solid var(--ll-border-strong); box-shadow: 0 0 70px rgba(138,109,255,.18); }
.ll-core-logo svg { width: 88px; height: 88px; }
.ll-node { position: absolute; z-index: 3; width: 8px; height: 8px; border-radius: 50%; background: var(--ll-blue); box-shadow: 0 0 16px var(--ll-blue); }
.node-a { left: 19%; top: 26%; animation: ll-pulse 2.7s ease infinite; }
.node-b { right: 18%; top: 32%; background: var(--ll-coral); box-shadow: 0 0 16px var(--ll-coral); animation: ll-pulse 2.4s .4s ease infinite; }
.node-c { left: 26%; bottom: 18%; background: var(--ll-lime); box-shadow: 0 0 16px var(--ll-lime); animation: ll-pulse 2.9s .7s ease infinite; }
.node-d { right: 22%; bottom: 21%; background: var(--ll-pink); box-shadow: 0 0 16px var(--ll-pink); animation: ll-pulse 2.5s 1s ease infinite; }
.ll-machine-readout { display: grid; grid-template-columns: repeat(3,1fr); gap: 7px; padding-top: 10px; }
.ll-machine-readout div { padding: 11px; border: 1px solid var(--ll-border); border-radius: 14px; background: var(--ll-panel-soft); }
.ll-machine-readout span { display: block; color: var(--ll-muted-2); font-size: 9px; }
.ll-machine-readout b { display: block; margin-top: 5px; color: var(--ll-lime); font-family: "Cascadia Code", monospace; font-size: 9px; letter-spacing: .08em; }
.ll-floating-label { position: absolute; padding: 9px 12px; border: 1px solid var(--ll-border); border-radius: 12px; color: var(--ll-muted); background: color-mix(in srgb, var(--ll-panel-solid) 84%, transparent); backdrop-filter: blur(14px); font-size: 10px; font-weight: 760; box-shadow: 0 12px 34px var(--ll-shadow-soft); animation: ll-float 7s ease-in-out infinite; }
.label-a { top: 17%; left: -2%; }
.label-b { right: -3%; top: 48%; animation-delay: -2s; }
.label-c { left: 4%; bottom: 13%; animation-delay: -4s; }

/* ======================================================================
   HOME BENTO / PROCESS / ENGINE
   ====================================================================== */

.ll-section-shell,
.ll-process-section { padding: clamp(72px, 9vw, 132px) clamp(24px, 6vw, 110px); }
.ll-section-shell { background: linear-gradient(180deg, transparent, color-mix(in srgb, var(--ll-bg-2) 88%, transparent)); border-top: 1px solid var(--ll-border); border-bottom: 1px solid var(--ll-border); }
.ll-section-heading { display: flex; justify-content: space-between; align-items: end; gap: 42px; margin-bottom: 38px; }
.ll-section-heading h2 { max-width: 760px; margin: 8px 0 0; font-size: clamp(34px, 4.2vw, 64px); line-height: 1.02; letter-spacing: -.055em; }
.ll-section-heading > p { max-width: 410px; margin: 0; color: var(--ll-muted); font-size: 14px; line-height: 1.7; }

.ll-bento-grid { display: grid; grid-template-columns: repeat(12, 1fr); grid-auto-rows: minmax(190px, auto); gap: 14px; }
.ll-bento-card {
    --card-x: 50%; --card-y: 50%;
    position: relative;
    isolation: isolate;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    justify-content: space-between;
    min-height: 220px;
    padding: 25px;
    border: 1px solid var(--ll-border);
    border-radius: 25px;
    color: var(--ll-text);
    text-align: left;
    background: linear-gradient(145deg, var(--ll-card), color-mix(in srgb, var(--ll-card) 82%, transparent));
    box-shadow: 0 20px 60px var(--ll-shadow-soft);
    overflow: hidden;
    cursor: pointer;
    transform-style: preserve-3d;
    transition: transform .28s var(--ll-ease), border-color .28s ease, box-shadow .28s ease;
}
.ll-bento-card::before { content: ""; position: absolute; inset: 0; z-index: -3; background: radial-gradient(350px circle at var(--card-x) var(--card-y), rgba(255,255,255,.10), transparent 52%); opacity: 0; transition: opacity .26s ease; }
.ll-bento-card::after { content: ""; position: absolute; inset: 0; z-index: -2; border-radius: inherit; padding: 1px; background: linear-gradient(145deg, rgba(255,255,255,.18), transparent 35%, rgba(138,109,255,.15)); -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor; mask-composite: exclude; pointer-events: none; }
.ll-bento-card:hover { transform: translateY(-8px); border-color: var(--ll-border-strong); box-shadow: 0 30px 80px var(--ll-shadow); }
.ll-bento-card:hover::before { opacity: 1; }
.ll-card-light { position: absolute; z-index: -1; width: 260px; height: 260px; border-radius: 50%; filter: blur(2px); opacity: .17; right: -110px; bottom: -130px; transition: transform .45s var(--ll-ease), opacity .3s ease; }
.ll-bento-card:hover .ll-card-light { transform: scale(1.3) translate(-10px,-10px); opacity: .28; }
.ll-card-index { position: absolute; top: 21px; right: 22px; color: var(--ll-muted-2); font-family: "Cascadia Code", monospace; font-size: 9px; letter-spacing: .12em; }
.ll-card-icon { display: grid; place-items: center; width: 46px; height: 46px; border-radius: 15px; border: 1px solid var(--ll-border); background: rgba(255,255,255,.035); }
.ll-card-icon svg { width: 21px; height: 21px; fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.ll-card-copy { display: flex; flex-direction: column; margin-top: auto; padding-top: 34px; max-width: 480px; }
.ll-card-copy strong { font-size: clamp(23px, 2vw, 34px); letter-spacing: -.045em; line-height: 1.05; }
.ll-card-copy small { margin-top: 10px; color: var(--ll-muted); font-size: 12px; line-height: 1.65; }
.ll-card-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 18px; }
.ll-card-tags span { padding: 6px 8px; border: 1px solid var(--ll-border); border-radius: 999px; color: var(--ll-muted-2); background: var(--ll-panel-soft); font-size: 9px; font-weight: 750; }
.ll-card-arrow { position: absolute; right: 21px; bottom: 21px; display: grid; place-items: center; width: 38px; height: 38px; border: 1px solid var(--ll-border); border-radius: 13px; background: var(--ll-panel-soft); transition: transform .24s var(--ll-ease), background .24s ease; }
.ll-card-arrow svg { width: 17px; height: 17px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; }
.ll-bento-card:hover .ll-card-arrow { transform: translateX(4px); background: var(--ll-card-hover); }
.ll-card-visual { position: absolute; z-index: -1; pointer-events: none; }

.ll-bento-text { grid-column: span 7; grid-row: span 2; min-height: 430px; }
.ll-bento-text .ll-card-light { background: radial-gradient(circle, var(--ll-coral), transparent 68%); }
.ll-bento-text .ll-card-icon { color: var(--ll-coral); }
.ll-bento-text .ll-card-visual { right: 6%; top: 22%; width: 33%; height: 42%; opacity: .28; background: repeating-linear-gradient(180deg, var(--ll-coral) 0 2px, transparent 2px 17px); mask-image: linear-gradient(90deg, transparent, black); transform: skewY(-8deg); }
.ll-bento-image { grid-column: span 5; grid-row: span 2; min-height: 430px; }
.ll-bento-image .ll-card-light { background: radial-gradient(circle, var(--ll-blue), transparent 68%); }
.ll-bento-image .ll-card-icon { color: var(--ll-blue); }
.ll-bento-image .ll-card-visual { right: -4%; top: 12%; width: 48%; aspect-ratio: 1; border: 1px solid rgba(69,212,255,.28); border-radius: 28px; transform: rotate(11deg); box-shadow: inset 0 0 45px rgba(69,212,255,.08); }
.ll-bento-file { grid-column: span 4; }
.ll-bento-file .ll-card-light { background: radial-gradient(circle, var(--ll-violet), transparent 68%); }
.ll-bento-file .ll-card-icon { color: var(--ll-violet); }
.ll-bento-voice { grid-column: span 4; }
.ll-bento-voice .ll-card-light { background: radial-gradient(circle, var(--ll-pink), transparent 68%); }
.ll-bento-voice .ll-card-icon { color: var(--ll-pink); }
.ll-bento-voice .ll-card-visual { left: 22%; right: 10%; top: 42%; height: 45px; background: repeating-linear-gradient(90deg, transparent 0 9px, var(--ll-pink) 9px 11px, transparent 11px 20px); mask-image: linear-gradient(90deg, transparent, black, transparent); transform: skewY(-8deg); opacity: .23; }
.ll-bento-csv { grid-column: span 4; }
.ll-bento-csv .ll-card-light { background: radial-gradient(circle, var(--ll-lime), transparent 68%); }
.ll-bento-csv .ll-card-icon { color: var(--ll-lime); }
.ll-bento-evaluation { grid-column: span 8; min-height: 250px; }
.ll-bento-evaluation .ll-card-light { background: radial-gradient(circle, var(--ll-violet), transparent 68%); }
.ll-bento-evaluation .ll-card-icon { color: var(--ll-violet); }
.ll-bento-evaluation .ll-card-visual { right: 7%; bottom: 18%; width: 31%; height: 40%; opacity: .25; background: linear-gradient(to top, var(--ll-violet) 0 42%, transparent 42%) 0 100%/12% 65% no-repeat, linear-gradient(to top, var(--ll-blue) 0 55%, transparent 55%) 25% 100%/12% 84% no-repeat, linear-gradient(to top, var(--ll-coral) 0 48%, transparent 48%) 50% 100%/12% 72% no-repeat, linear-gradient(to top, var(--ll-lime) 0 68%, transparent 68%) 75% 100%/12% 100% no-repeat; }
.ll-bento-about { grid-column: span 4; min-height: 250px; }
.ll-bento-about .ll-card-light { background: radial-gradient(circle, var(--ll-coral), transparent 68%); }
.ll-bento-about .ll-card-icon { color: var(--ll-coral); }

.ll-process-section { background: var(--ll-bg); }
.ll-process-track { position: relative; display: grid; grid-template-columns: repeat(4,1fr); gap: 13px; }
.ll-process-track::before { content: ""; position: absolute; left: 6%; right: 6%; top: 35px; height: 1px; background: linear-gradient(90deg, transparent, var(--ll-violet), var(--ll-blue), var(--ll-lime), transparent); opacity: .42; }
.ll-process-track article { position: relative; min-height: 205px; padding: 23px; border: 1px solid var(--ll-border); border-radius: 22px; background: var(--ll-card); box-shadow: 0 18px 48px var(--ll-shadow-soft); }
.ll-process-track article > span { position: relative; z-index: 2; display: grid; place-items: center; width: 36px; height: 36px; border: 1px solid var(--ll-border-strong); border-radius: 12px; color: var(--ll-violet); background: var(--ll-panel-solid); font-family: "Cascadia Code", monospace; font-size: 9px; }
.ll-process-track article div { margin-top: 38px; }
.ll-process-track strong { display: block; font-size: 21px; letter-spacing: -.035em; }
.ll-process-track small { display: block; margin-top: 10px; color: var(--ll-muted); font-size: 12px; line-height: 1.65; }

.ll-engine-section { margin: 0 clamp(24px, 6vw, 110px) clamp(84px, 10vw, 150px); padding: clamp(32px, 5vw, 70px); display: grid; grid-template-columns: .9fr 1.1fr; gap: clamp(40px, 7vw, 100px); align-items: center; border: 1px solid var(--ll-border); border-radius: 36px; background: linear-gradient(140deg, rgba(255,133,95,.075), rgba(138,109,255,.07) 48%, rgba(69,212,255,.06)); box-shadow: 0 30px 90px var(--ll-shadow-soft); overflow: hidden; }
.ll-engine-copy h2 { margin: 10px 0 0; font-size: clamp(34px, 4vw, 60px); line-height: 1.02; letter-spacing: -.055em; }
.ll-engine-copy p { max-width: 620px; margin: 21px 0; color: var(--ll-muted); font-size: 14px; line-height: 1.75; }
.ll-inline-link { padding: 0; border: 0; color: var(--ll-heading); background: transparent; font-size: 12px; font-weight: 820; cursor: pointer; }
.ll-inline-link span { display: inline-block; margin-left: 8px; transition: transform .2s ease; }
.ll-inline-link:hover span { transform: translateX(4px); }
.ll-engine-stack { display: grid; gap: 10px; }
.ll-engine-stack div { display: grid; grid-template-columns: 70px 1fr; grid-template-rows: auto auto; gap: 2px 15px; align-items: center; padding: 16px; border: 1px solid var(--ll-border); border-radius: 17px; background: color-mix(in srgb, var(--ll-card) 80%, transparent); transition: transform .22s var(--ll-ease), border-color .22s ease; }
.ll-engine-stack div:hover { transform: translateX(6px); border-color: var(--ll-border-strong); }
.ll-engine-stack span { grid-row: 1 / span 2; display: grid; place-items: center; width: 64px; height: 44px; border-radius: 12px; color: var(--ll-violet); background: color-mix(in srgb, var(--ll-violet) 10%, transparent); font-family: "Cascadia Code", monospace; font-size: 10px; font-weight: 850; }
.ll-engine-stack strong { font-size: 13px; }
.ll-engine-stack i { color: var(--ll-muted-2); font-size: 10px; font-style: normal; }

/* ======================================================================
   WORKSPACE PAGES
   ====================================================================== */

.ll-workspace-page { width: min(1540px, calc(100% - 42px)) !important; margin: 0 auto !important; padding: 56px 0 110px !important; gap: 20px !important; }
.ll-workspace-hero { position: relative; display: flex; align-items: end; justify-content: space-between; gap: 34px; min-height: 235px; padding: clamp(30px, 4vw, 54px); margin-bottom: 2px; border: 1px solid var(--ll-border); border-radius: 32px; background: linear-gradient(135deg, var(--ll-card), color-mix(in srgb, var(--ll-card) 70%, transparent)); overflow: hidden; }
.ll-workspace-hero::before { content: ""; position: absolute; width: 420px; height: 420px; right: -130px; top: -230px; border-radius: 50%; background: radial-gradient(circle, rgba(138,109,255,.18), transparent 67%); }
.ll-workspace-hero::after { content: ""; position: absolute; inset: 0; background-image: linear-gradient(90deg, transparent 49.5%, var(--ll-grid) 50%, transparent 50.5%); background-size: 48px 100%; mask-image: linear-gradient(90deg, transparent, black); opacity: .35; pointer-events: none; }
.ll-workspace-hero-copy { position: relative; z-index: 1; max-width: 850px; }
.ll-workspace-hero h1 { margin: 10px 0 0; font-size: clamp(38px, 4.7vw, 68px); line-height: 1; letter-spacing: -.06em; }
.ll-workspace-hero p { max-width: 760px; margin: 17px 0 0; color: var(--ll-muted); font-size: 14px; line-height: 1.72; }
.ll-workspace-chip { position: relative; z-index: 1; flex: 0 0 auto; display: inline-flex; align-items: center; gap: 8px; padding: 10px 13px; border: 1px solid var(--ll-border); border-radius: 999px; color: var(--ll-muted); background: var(--ll-panel-soft); font-size: 10px; font-weight: 770; }
.ll-workspace-chip i { width: 7px; height: 7px; border-radius: 50%; background: var(--ll-lime); box-shadow: 0 0 12px var(--ll-lime); }
.ll-stepper { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 0 2px; }
.ll-step { display: flex; align-items: center; gap: 10px; padding: 11px 14px; border: 1px solid var(--ll-border); border-radius: 14px; background: var(--ll-panel-soft); }
.ll-step span { display: grid; place-items: center; width: 25px; height: 25px; border-radius: 8px; color: var(--ll-violet); background: color-mix(in srgb, var(--ll-violet) 10%, transparent); font-family: "Cascadia Code", monospace; font-size: 8px; }
.ll-step strong { font-size: 10px; font-weight: 750; }
.ll-workspace-grid { gap: 15px !important; align-items: stretch !important; }
.ll-panel {
    position: relative;
    min-width: 0 !important;
    padding: 22px !important;
    border: 1px solid var(--ll-border) !important;
    border-radius: 25px !important;
    background: linear-gradient(145deg, var(--ll-card), color-mix(in srgb, var(--ll-card) 75%, transparent)) !important;
    box-shadow: 0 23px 65px var(--ll-shadow-soft) !important;
    overflow: visible !important;
}
.ll-panel::before { content: ""; position: absolute; left: 16px; right: 16px; top: 0; height: 1px; background: linear-gradient(90deg, transparent, rgba(255,255,255,.22), transparent); }
.compact-panel { min-height: 0 !important; }
.ll-panel-header { margin-bottom: 19px; }
.ll-panel-title { display: flex; align-items: center; gap: 12px; }
.ll-panel-icon { display: grid; place-items: center; width: 42px; height: 42px; border: 1px solid var(--ll-border); border-radius: 14px; color: var(--ll-violet); background: color-mix(in srgb, var(--ll-violet) 8%, transparent); }
.ll-panel-icon svg { width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.ll-panel-title div { display: flex; flex-direction: column; }
.ll-panel-title strong { font-size: 14px; letter-spacing: -.02em; }
.ll-panel-title span { margin-top: 4px; color: var(--ll-muted-2); font-size: 10px; line-height: 1.45; }
.ll-hint { margin: 10px 0 5px; padding: 10px 12px; border-left: 2px solid var(--ll-violet); border-radius: 0 10px 10px 0; color: var(--ll-muted); background: color-mix(in srgb, var(--ll-violet) 5%, transparent); font-size: 10px; line-height: 1.55; }

/* ======================================================================
   GRADIO INPUTS / BUTTONS / FILES
   ====================================================================== */

.ll-panel .block,
.ll-panel .form,
.ll-panel .wrap,
.ll-panel .container,
.ll-table-wrap .block { background: transparent !important; }

.ll-panel label,
.ll-table-wrap label { color: var(--ll-muted) !important; font-size: 11px !important; font-weight: 740 !important; }

.ll-panel textarea,
.ll-panel input[type="text"],
.ll-panel input[type="number"],
.ll-panel select,
.ll-panel .input-container,
.ll-panel [data-testid="textbox"],
.ll-panel [data-testid="dropdown"] {
    color: var(--ll-text) !important;
    background: var(--ll-field) !important;
    border-color: var(--ll-border) !important;
    border-radius: 15px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,.025) !important;
    transition: border-color .2s ease, box-shadow .2s ease, background .2s ease !important;
}
.ll-panel textarea:focus,
.ll-panel input:focus,
.ll-panel select:focus { border-color: color-mix(in srgb, var(--ll-violet) 68%, var(--ll-border)) !important; box-shadow: 0 0 0 4px color-mix(in srgb, var(--ll-violet) 11%, transparent) !important; }
.ll-input-large textarea { min-height: 318px !important; padding: 18px !important; font-size: 15px !important; line-height: 1.75 !important; resize: vertical !important; }
.ll-input-large textarea::placeholder { color: var(--ll-muted-2) !important; }

.ll-upload-zone { min-height: 248px !important; border: 1px dashed color-mix(in srgb, var(--ll-violet) 35%, var(--ll-border)) !important; border-radius: 20px !important; background: linear-gradient(145deg, color-mix(in srgb, var(--ll-violet) 5%, transparent), color-mix(in srgb, var(--ll-blue) 3%, transparent)) !important; overflow: hidden !important; transition: transform .22s var(--ll-ease), border-color .22s ease, background .22s ease !important; }
.ll-upload-zone:hover { transform: translateY(-2px); border-color: color-mix(in srgb, var(--ll-violet) 65%, var(--ll-border)) !important; background: linear-gradient(145deg, color-mix(in srgb, var(--ll-violet) 8%, transparent), color-mix(in srgb, var(--ll-blue) 6%, transparent)) !important; }
.ll-upload-zone button { border-radius: 13px !important; }

.ll-action-row { gap: 9px !important; margin-top: 7px !important; }
.ll-action-row button,
.gradio-container button.primary,
.gradio-container button.secondary {
    min-height: 49px !important;
    border-radius: 14px !important;
    font-size: 12px !important;
    font-weight: 840 !important;
    letter-spacing: -.01em !important;
    transition: transform .2s var(--ll-ease), box-shadow .2s ease, background .2s ease !important;
}
.ll-action-row button:hover { transform: translateY(-2px) !important; }
.ll-action-row button.primary,
.gradio-container button.primary { color: #0e0b14 !important; border: 0 !important; background: linear-gradient(120deg, #ff9a72, #9d86ff 56%, #64e5ff) !important; box-shadow: 0 14px 34px rgba(138,109,255,.20) !important; }
.ll-action-row button.primary:hover,
.gradio-container button.primary:hover { box-shadow: 0 20px 46px rgba(138,109,255,.31) !important; }
.ll-action-row button.secondary,
.gradio-container button.secondary { color: var(--ll-text) !important; border: 1px solid var(--ll-border) !important; background: var(--ll-panel-soft) !important; }

.ll-panel .accordion,
.ll-technical-accordion { border: 1px solid var(--ll-border) !important; border-radius: 16px !important; background: var(--ll-panel-soft) !important; overflow: hidden !important; }
.ll-panel .accordion > .label-wrap,
.ll-technical-accordion > .label-wrap { padding: 12px 14px !important; color: var(--ll-muted) !important; background: transparent !important; font-size: 11px !important; font-weight: 780 !important; }

/* ======================================================================
   RESULTS / TECHNICAL DETAILS
   ====================================================================== */

.ll-result-shell { min-height: 430px; display: flex; flex-direction: column; }
.ll-empty-state,
.ll-result-empty { flex: 1; min-height: 405px; display: grid; place-items: center; align-content: center; gap: 22px; padding: 34px; text-align: center; border: 1px dashed var(--ll-border); border-radius: 21px; background: linear-gradient(145deg, var(--ll-panel-soft), transparent); }
.ll-empty-orbit,
.ll-result-empty-icon { position: relative; display: grid; place-items: center; width: 88px; height: 88px; border: 1px solid var(--ll-border); border-radius: 29px; color: var(--ll-violet); background: color-mix(in srgb, var(--ll-violet) 7%, transparent); }
.ll-empty-orbit svg,
.ll-result-empty-icon svg { width: 34px; height: 34px; fill: none; stroke: currentColor; stroke-width: 1.45; stroke-linecap: round; stroke-linejoin: round; }
.ll-empty-orbit span { position: absolute; border: 1px solid color-mix(in srgb, var(--ll-violet) 38%, transparent); border-radius: 50%; animation: ll-ring-spin 8s linear infinite; }
.ll-empty-orbit span:nth-child(1) { width: 112px; height: 42px; transform: rotate(20deg); }
.ll-empty-orbit span:nth-child(2) { width: 42px; height: 112px; transform: rotate(45deg); animation-direction: reverse; }
.ll-empty-orbit span:nth-child(3) { width: 102px; height: 72px; transform: rotate(-31deg); animation-duration: 11s; }
.ll-empty-copy h3,
.ll-result-empty h3 { margin: 7px 0 0; font-size: 22px; letter-spacing: -.035em; }
.ll-empty-copy p,
.ll-result-empty p { max-width: 450px; margin: 9px auto 0; color: var(--ll-muted); font-size: 12px; line-height: 1.7; }

.ll-result-card { position: relative; min-height: 405px; padding: 27px; border: 1px solid var(--ll-border); border-radius: 22px; background: linear-gradient(145deg, color-mix(in srgb, var(--ll-panel-solid) 88%, transparent), var(--ll-panel-soft)); overflow: hidden; animation: ll-result-in .48s var(--ll-ease) both; }
.ll-result-card::before { content: ""; position: absolute; width: 310px; height: 310px; right: -130px; top: -160px; border-radius: 50%; background: radial-gradient(circle, color-mix(in srgb, var(--ll-violet) 19%, transparent), transparent 68%); pointer-events: none; }
.ll-tone-success { --ll-result-accent: var(--ll-good); }
.ll-tone-warning { --ll-result-accent: var(--ll-warn); }
.ll-tone-error { --ll-result-accent: var(--ll-danger); }
.ll-result-topline { position: relative; z-index: 1; display: flex; align-items: center; justify-content: space-between; gap: 15px; }
.ll-result-icon { display: grid; place-items: center; width: 43px; height: 43px; border: 1px solid color-mix(in srgb, var(--ll-result-accent, var(--ll-violet)) 28%, var(--ll-border)); border-radius: 14px; color: var(--ll-result-accent, var(--ll-violet)); background: color-mix(in srgb, var(--ll-result-accent, var(--ll-violet)) 8%, transparent); }
.ll-result-icon svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.ll-status-pill { display: inline-flex; align-items: center; gap: 7px; padding: 7px 10px; border: 1px solid color-mix(in srgb, var(--ll-result-accent, var(--ll-good)) 24%, var(--ll-border)); border-radius: 999px; color: var(--ll-result-accent, var(--ll-good)); background: color-mix(in srgb, var(--ll-result-accent, var(--ll-good)) 7%, transparent); font-size: 9px; font-weight: 850; letter-spacing: .08em; text-transform: uppercase; }
.ll-status-pill::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; box-shadow: 0 0 10px currentColor; }
.ll-result-main { position: relative; z-index: 1; display: grid; grid-template-columns: 1fr 132px; align-items: center; gap: 25px; margin-top: 24px; }
.ll-result-copy h2 { margin: 8px 0 0; font-size: clamp(38px, 4vw, 62px); line-height: .98; letter-spacing: -.065em; }
.ll-result-lead { max-width: 560px; margin: 13px 0 0; color: var(--ll-muted); font-size: 12px; line-height: 1.65; }
.ll-confidence { --progress: calc(var(--ll-score, 0) * 3.6deg); display: grid; place-items: center; width: 122px; height: 122px; border-radius: 50%; background: conic-gradient(var(--ll-result-accent, var(--ll-violet)) var(--progress), var(--ll-border) 0); box-shadow: 0 0 35px color-mix(in srgb, var(--ll-result-accent, var(--ll-violet)) 12%, transparent); }
.ll-confidence::before { content: ""; grid-area: 1/1; width: 96px; height: 96px; border-radius: 50%; background: var(--ll-panel-solid); border: 1px solid var(--ll-border); }
.ll-confidence-inner { position: relative; z-index: 1; grid-area: 1/1; text-align: center; }
.ll-confidence-inner strong { display: block; font-size: 25px; letter-spacing: -.04em; }
.ll-confidence-inner span { display: block; margin-top: 1px; color: var(--ll-muted-2); font-size: 8px; letter-spacing: .08em; text-transform: uppercase; }
.ll-result-meta-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 8px; margin-top: 23px; }
.ll-result-meta-item { min-width: 0; padding: 11px 12px; border: 1px solid var(--ll-border); border-radius: 13px; background: var(--ll-panel-soft); }
.ll-result-meta-item span { display: block; color: var(--ll-muted-2); font-size: 8px; font-weight: 750; letter-spacing: .07em; text-transform: uppercase; }
.ll-result-meta-item strong { display: block; margin-top: 5px; overflow: hidden; text-overflow: ellipsis; color: var(--ll-text); font-size: 10px; white-space: nowrap; }
.ll-result-reason { margin-top: 12px; padding: 12px 14px; border-left: 2px solid var(--ll-result-accent, var(--ll-violet)); border-radius: 0 12px 12px 0; background: color-mix(in srgb, var(--ll-result-accent, var(--ll-violet)) 5%, transparent); }
.ll-result-reason span { color: var(--ll-muted-2); font-size: 8px; font-weight: 800; letter-spacing: .09em; text-transform: uppercase; }
.ll-result-reason p { margin: 5px 0 0; color: var(--ll-muted); font-size: 10px; line-height: 1.55; }
.ll-result-footnote { margin-top: 13px; color: var(--ll-muted-2); font-size: 9px; }
.ll-result-callout { margin-top: 20px; padding: 12px; border: 1px solid color-mix(in srgb, var(--ll-danger) 20%, var(--ll-border)); border-radius: 12px; color: var(--ll-muted); background: color-mix(in srgb, var(--ll-danger) 5%, transparent); font-size: 10px; }

.ll-model-evidence { display: grid; grid-template-columns: repeat(3,1fr); gap: 8px; margin-top: 12px; }
.ll-model-evidence > div { padding: 10px 11px; border: 1px solid var(--ll-border); border-radius: 12px; background: var(--ll-panel-soft); }
.ll-model-evidence span { display: block; color: var(--ll-muted-2); font-size: 8px; text-transform: uppercase; letter-spacing: .07em; }
.ll-model-evidence strong { display: block; margin-top: 4px; font-size: 10px; }

.ll-technical-accordion { margin-top: 2px !important; border: 1px solid var(--ll-border) !important; border-radius: 19px !important; background: var(--ll-card) !important; overflow: hidden !important; }
.ll-technical-accordion > .label-wrap { min-height: 52px !important; padding: 14px 17px !important; color: var(--ll-text) !important; background: transparent !important; font-size: 11px !important; font-weight: 800 !important; }
.ll-technical-markdown { max-height: 560px; overflow: auto; padding: 5px 9px 12px !important; color: var(--ll-muted) !important; }
.ll-technical-markdown h2,
.ll-technical-markdown h3 { margin-top: 24px !important; color: var(--ll-heading) !important; letter-spacing: -.025em !important; }
.ll-technical-markdown h2 { font-size: 18px !important; }
.ll-technical-markdown h3 { font-size: 14px !important; }
.ll-technical-markdown p,
.ll-technical-markdown li { color: var(--ll-muted) !important; font-size: 11px !important; line-height: 1.65 !important; }
.ll-technical-markdown hr { border-color: var(--ll-border) !important; }
.ll-empty-detail { display: flex; flex-direction: column; gap: 6px; padding: 18px; border: 1px dashed var(--ll-border); border-radius: 14px; }
.ll-empty-detail strong { font-size: 12px; }
.ll-empty-detail span { color: var(--ll-muted-2); font-size: 10px; }

/* ======================================================================
   CSV / EVALUATION TABLES
   ====================================================================== */

.ll-status-markdown { min-height: 70px; padding: 12px 14px !important; border: 1px solid var(--ll-border) !important; border-radius: 14px !important; color: var(--ll-muted) !important; background: var(--ll-panel-soft) !important; }
.ll-status-markdown h3 { margin: 0 0 5px !important; font-size: 13px !important; }
.ll-status-markdown p { font-size: 10px !important; }
.ll-table-wrap { min-width: 0 !important; padding: 13px !important; border: 1px solid var(--ll-border) !important; border-radius: 19px !important; background: var(--ll-card) !important; overflow: hidden !important; }
.ll-table-wrap table { color: var(--ll-text) !important; background: transparent !important; }
.ll-table-wrap th { color: var(--ll-muted) !important; background: var(--ll-panel-soft) !important; font-size: 10px !important; }
.ll-table-wrap td { color: var(--ll-text) !important; background: transparent !important; border-color: var(--ll-border) !important; font-size: 10px !important; }
.ll-data-tabs { margin-top: 2px !important; border: 1px solid var(--ll-border) !important; border-radius: 22px !important; background: var(--ll-card) !important; overflow: hidden !important; }
.ll-data-tabs > .tab-nav,
.ll-data-tabs [role="tablist"] { padding: 8px !important; border-bottom: 1px solid var(--ll-border) !important; background: var(--ll-panel-soft) !important; }
.ll-data-tabs button[role="tab"] { border-radius: 11px !important; color: var(--ll-muted) !important; font-size: 10px !important; font-weight: 780 !important; }
.ll-data-tabs button[role="tab"][aria-selected="true"] { color: var(--ll-heading) !important; background: var(--ll-card-hover) !important; }

.ll-evaluation-hero { position: relative; padding: 26px; border: 1px solid var(--ll-border); border-radius: 24px; background: linear-gradient(135deg, color-mix(in srgb, var(--ll-violet) 8%, var(--ll-card)), color-mix(in srgb, var(--ll-blue) 5%, var(--ll-card))); overflow: hidden; animation: ll-result-in .45s var(--ll-ease) both; }
.ll-evaluation-heading { display: flex; align-items: center; gap: 14px; }
.ll-evaluation-heading h2 { margin: 5px 0 0; font-size: 28px; letter-spacing: -.045em; }
.ll-evaluation-heading p { margin: 5px 0 0; color: var(--ll-muted); font-size: 10px; }
.ll-kpi-grid { display: grid; grid-template-columns: repeat(6,1fr); gap: 8px; margin-top: 22px; }
.ll-kpi { padding: 14px; border: 1px solid var(--ll-border); border-radius: 14px; background: var(--ll-panel-soft); }
.ll-kpi span { display: block; color: var(--ll-muted-2); font-size: 8px; text-transform: uppercase; letter-spacing: .07em; }
.ll-kpi strong { display: block; margin-top: 7px; font-size: 17px; }

/* ======================================================================
   ABOUT + FOOTER
   ====================================================================== */

.ll-about-page { width: min(1480px, calc(100% - 42px)); margin: 0 auto; padding: 62px 0 120px; }
.ll-about-hero { display: grid; grid-template-columns: 1fr 280px; gap: 45px; align-items: center; min-height: 430px; padding: clamp(34px, 6vw, 82px); border: 1px solid var(--ll-border); border-radius: 34px; background: linear-gradient(135deg, var(--ll-card), color-mix(in srgb, var(--ll-violet) 6%, var(--ll-card))); overflow: hidden; }
.ll-about-hero h1 { margin: 11px 0 0; font-size: clamp(46px, 6vw, 82px); line-height: .97; letter-spacing: -.065em; }
.ll-about-hero h1 span { color: transparent; background: linear-gradient(90deg, var(--ll-coral), var(--ll-violet), var(--ll-blue)); -webkit-background-clip: text; background-clip: text; }
.ll-about-hero p { max-width: 780px; margin: 22px 0 0; color: var(--ll-muted); font-size: 14px; line-height: 1.75; }
.ll-about-mark { display: grid; place-items: center; width: 250px; height: 250px; border: 1px solid var(--ll-border); border-radius: 50%; background: radial-gradient(circle, rgba(138,109,255,.14), transparent 70%); box-shadow: 0 0 90px rgba(138,109,255,.12); }
.ll-about-mark svg { width: 175px; height: 175px; }
.ll-about-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 13px; margin-top: 16px; }
.ll-about-grid article { min-height: 245px; padding: 23px; border: 1px solid var(--ll-border); border-radius: 22px; background: var(--ll-card); }
.ll-about-grid article > span { color: var(--ll-violet); font-family: "Cascadia Code", monospace; font-size: 9px; }
.ll-about-grid h3 { margin: 35px 0 0; font-size: 22px; letter-spacing: -.04em; }
.ll-about-grid p { margin: 12px 0 0; color: var(--ll-muted); font-size: 11px; line-height: 1.7; }
.ll-architecture-panel { display: grid; grid-template-columns: .75fr 1.25fr; gap: 55px; align-items: center; margin-top: 16px; padding: 40px; border: 1px solid var(--ll-border); border-radius: 28px; background: var(--ll-card); }
.ll-architecture-copy h2 { margin: 8px 0 0; font-size: 36px; letter-spacing: -.05em; }
.ll-architecture-copy p { margin: 14px 0 0; color: var(--ll-muted); font-size: 11px; line-height: 1.7; }
.ll-architecture-flow { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr; align-items: center; gap: 8px; }
.ll-architecture-flow div { min-height: 100px; padding: 14px; border: 1px solid var(--ll-border); border-radius: 15px; background: var(--ll-panel-soft); }
.ll-architecture-flow b { display: block; color: var(--ll-violet); font-family: "Cascadia Code", monospace; font-size: 8px; }
.ll-architecture-flow span { display: block; margin-top: 10px; color: var(--ll-muted); font-size: 9px; line-height: 1.5; }
.ll-architecture-flow i { color: var(--ll-muted-2); font-style: normal; }

.ll-footer { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 24px; padding: 28px clamp(24px, 6vw, 110px); border-top: 1px solid var(--ll-border); background: var(--ll-bg-2); }
.ll-footer-brand { display: flex; align-items: center; gap: 11px; }
.ll-footer-brand > span { width: 38px; height: 38px; }
.ll-footer-brand svg { width: 38px; height: 38px; }
.ll-footer-brand div { display: flex; flex-direction: column; }
.ll-footer-brand strong { font-size: 13px; }
.ll-footer-brand small { margin-top: 3px; color: var(--ll-muted-2); font-size: 8px; text-transform: uppercase; letter-spacing: .08em; }
.ll-footer-meta { display: flex; gap: 7px; }
.ll-footer-meta span { padding: 6px 8px; border: 1px solid var(--ll-border); border-radius: 999px; color: var(--ll-muted-2); font-size: 8px; }
.ll-footer-signature { justify-self: end; display: flex; flex-direction: column; text-align: right; }
.ll-footer-signature span { color: var(--ll-muted-2); font-size: 8px; }
.ll-footer-signature strong { margin-top: 4px; font-size: 11px; }

/* ======================================================================
   REVEAL / TAB TRANSITIONS / ANIMATIONS
   ====================================================================== */

/* Content stays visible unless JavaScript explicitly enables reveal motion.
   This prevents an empty homepage when the hosted Gradio DOM renders late. */
.reveal-on-scroll {
    opacity: 1;
    transform: none;
}
.reveal-on-scroll[data-ll-reveal="true"] {
    opacity: 0;
    transform: translateY(24px);
    transition: opacity .72s var(--ll-ease), transform .72s var(--ll-ease);
}
.reveal-on-scroll[data-ll-reveal="true"].is-visible {
    opacity: 1;
    transform: translateY(0);
}
.ll-tab-enter { animation: ll-tab-enter .44s var(--ll-ease) both; }
@keyframes ll-tab-enter { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
@keyframes ll-result-in { from { opacity: 0; transform: translateY(10px) scale(.985); } to { opacity: 1; transform: translateY(0) scale(1); } }
@keyframes ll-ring-spin { to { transform: rotate(360deg); } }
@keyframes ll-scan { to { transform: rotate(360deg); } }
@keyframes ll-pulse-ring { 0%,100% { transform: scale(.94); opacity: .55; } 50% { transform: scale(1.12); opacity: 1; } }
@keyframes ll-pulse { 0%,100% { opacity: .55; transform: scale(.9); } 50% { opacity: 1; transform: scale(1.15); } }
@keyframes ll-float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-12px); } }



/* Gradio media and control polish */
.ll-panel audio {
    width: 100% !important;
    min-height: 54px !important;
    border-radius: 14px !important;
    background: var(--ll-field) !important;
    filter: saturate(.85);
}
.ll-panel input[type="range"] { accent-color: var(--ll-violet) !important; }
.ll-panel [role="listbox"],
.ll-panel ul.options {
    color: var(--ll-text) !important;
    background: var(--ll-panel-solid) !important;
    border: 1px solid var(--ll-border-strong) !important;
    border-radius: 14px !important;
    box-shadow: 0 18px 55px var(--ll-shadow) !important;
}
.ll-panel [role="option"] { color: var(--ll-text) !important; }
.ll-panel [role="option"]:hover,
.ll-panel [role="option"][aria-selected="true"] { background: color-mix(in srgb, var(--ll-violet) 12%, transparent) !important; }
.ll-upload-zone img,
.ll-upload-zone video { border-radius: 17px !important; object-fit: contain !important; }
.ll-upload-zone .upload-container,
.ll-upload-zone [data-testid="file-upload"] { color: var(--ll-muted) !important; background: transparent !important; }
.ll-panel .file-preview,
.ll-panel .file-preview-holder { border-radius: 14px !important; background: var(--ll-field) !important; border-color: var(--ll-border) !important; }
.ll-panel progress { accent-color: var(--ll-violet) !important; }

/* ======================================================================
   RESPONSIVE
   ====================================================================== */

@media (max-width: 1180px) {
    .ll-topbar { grid-template-columns: 1fr auto; }
    .ll-main-nav { display: none; }
    .ll-hero-section { grid-template-columns: 1fr; min-height: auto; padding-top: 90px; }
    .ll-hero-content { max-width: 940px; }
    .ll-hero-machine { min-height: 520px; }
    .ll-machine-frame { width: min(570px, 82vw); }
    .ll-bento-text,
    .ll-bento-image { grid-column: span 6; }
    .ll-bento-file,
    .ll-bento-voice,
    .ll-bento-csv { grid-column: span 4; }
    .ll-kpi-grid { grid-template-columns: repeat(3,1fr); }
    .ll-about-grid { grid-template-columns: repeat(2,1fr); }
    .ll-architecture-panel { grid-template-columns: 1fr; }
}

@media (max-width: 860px) {
    .ll-topbar { padding: 12px 18px; min-height: 70px; }
    .ll-brand-wordmark small,
    .ll-online-chip,
    .ll-command-button span,
    .ll-command-button kbd { display: none; }
    .ll-command-button { width: 42px; padding: 0; }
    .ll-hero-section { padding: 70px 22px 90px; }
    .ll-hero-content h1 { font-size: clamp(48px, 12vw, 74px); }
    .ll-hero-machine { min-height: 440px; }
    .ll-floating-label { display: none; }
    .ll-section-shell,
    .ll-process-section { padding: 78px 22px; }
    .ll-section-heading { align-items: start; flex-direction: column; gap: 17px; }
    .ll-bento-grid { grid-template-columns: repeat(2,1fr); grid-auto-rows: auto; }
    .ll-bento-card,
    .ll-bento-text,
    .ll-bento-image,
    .ll-bento-file,
    .ll-bento-voice,
    .ll-bento-csv,
    .ll-bento-evaluation,
    .ll-bento-about { grid-column: span 1; grid-row: span 1; min-height: 300px; }
    .ll-process-track { grid-template-columns: repeat(2,1fr); }
    .ll-process-track::before { display: none; }
    .ll-engine-section { grid-template-columns: 1fr; margin-inline: 22px; }
    .ll-workspace-page { width: calc(100% - 28px) !important; padding-top: 32px !important; }
    .ll-workspace-hero { align-items: start; flex-direction: column; }
    .ll-result-main { grid-template-columns: 1fr; }
    .ll-confidence { width: 105px; height: 105px; }
    .ll-confidence::before { width: 82px; height: 82px; }
    .ll-result-meta-grid { grid-template-columns: repeat(2,1fr); }
    .ll-model-evidence { grid-template-columns: 1fr; }
    .ll-about-hero { grid-template-columns: 1fr; }
    .ll-about-mark { width: 190px; height: 190px; }
    .ll-about-mark svg { width: 130px; height: 130px; }
    .ll-architecture-flow { grid-template-columns: 1fr; }
    .ll-architecture-flow i { transform: rotate(90deg); text-align: center; }
    .ll-footer { grid-template-columns: 1fr; }
    .ll-footer-meta { justify-self: start; flex-wrap: wrap; }
    .ll-footer-signature { justify-self: start; text-align: left; }
}

@media (max-width: 560px) {
    .ll-brand-symbol { width: 42px; height: 42px; border-radius: 14px; }
    .ll-brand-symbol svg { width: 34px; height: 34px; }
    .ll-brand-wordmark strong { font-size: 16px; }
    .ll-theme-button,
    .ll-command-button { width: 38px; height: 38px; }
    .ll-hero-content h1 { font-size: 46px; }
    .ll-hero-content > p { font-size: 15px; }
    .ll-hero-actions { flex-direction: column; }
    .ll-primary-cta,
    .ll-secondary-cta { width: 100%; }
    .ll-hero-proof { display: grid; grid-template-columns: repeat(3,1fr); }
    .ll-hero-proof div { min-width: 0; margin: 0; padding-right: 8px; flex-direction: column; gap: 2px; }
    .ll-hero-machine { min-height: 350px; }
    .ll-machine-frame { width: 94vw; border-radius: 25px; }
    .ll-machine-readout { grid-template-columns: 1fr; }
    .ll-bento-grid,
    .ll-process-track,
    .ll-about-grid { grid-template-columns: 1fr; }
    .ll-bento-card { min-height: 285px; }
    .ll-stepper { grid-template-columns: 1fr; }
    .ll-workspace-hero { border-radius: 24px; padding: 25px; }
    .ll-workspace-hero h1 { font-size: 42px; }
    .ll-panel { padding: 16px !important; border-radius: 20px !important; }
    .ll-result-meta-grid { grid-template-columns: 1fr; }
    .ll-kpi-grid { grid-template-columns: repeat(2,1fr); }
    .ll-command-grid { grid-template-columns: 1fr; }
    .ll-command-foot { display: none; }
    .ll-about-page { width: calc(100% - 28px); }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; transition-duration: .01ms !important; }
    .reveal-on-scroll { opacity: 1 !important; transform: none !important; }
}

/* ======================================================================
   HUGGING FACE HOME PAGE FAIL-SAFE
   ----------------------------------------------------------------------
   The home tab must never depend on IntersectionObserver/SSR hydration to
   become visible. Other pages keep their normal reveal motion.
   ====================================================================== */
#home-tab .reveal-on-scroll,
#home-tab .reveal-on-scroll[data-ll-reveal="true"],
#home-tab .reveal-on-scroll.is-visible,
#home-tab .reveal-on-scroll[data-ll-reveal="true"].is-visible {
    opacity: 1 !important;
    visibility: visible !important;
    transform: none !important;
}

#home-tab .ll-hero-content {
    animation: ll-home-safe-entry .62s var(--ll-ease) both;
}

#home-tab .ll-hero-machine {
    animation: ll-home-safe-entry .78s .08s var(--ll-ease) both;
}

#home-tab .ll-bento-card {
    animation: ll-home-safe-entry .58s var(--ll-ease) both;
}

#home-tab .ll-bento-card:nth-child(2) { animation-delay: .04s; }
#home-tab .ll-bento-card:nth-child(3) { animation-delay: .08s; }
#home-tab .ll-bento-card:nth-child(4) { animation-delay: .12s; }
#home-tab .ll-bento-card:nth-child(5) { animation-delay: .16s; }
#home-tab .ll-bento-card:nth-child(6) { animation-delay: .20s; }
#home-tab .ll-bento-card:nth-child(7) { animation-delay: .24s; }

@keyframes ll-home-safe-entry {
    from { opacity: 0; transform: translateY(16px); }
    to { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
    #home-tab .ll-hero-content,
    #home-tab .ll-hero-machine,
    #home-tab .ll-bento-card {
        animation: none !important;
    }
}


/* ======================================================================
   HOSTED GRADIO STABILITY + TRUE MOBILE RESPONSIVENESS
   ----------------------------------------------------------------------
   These final rules intentionally override viewport-height feedback loops,
   reveal hiding, and desktop-only transforms that can break inside the
   Hugging Face iframe or on narrow mobile screens.
   ====================================================================== */

html,
body {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    height: auto !important;
    min-height: 0 !important;
    overflow-x: clip !important;
    overflow-y: auto !important;
    overscroll-behavior-x: none;
}

body {
    position: relative;
}

.gradio-container,
.gradio-container > div,
#ll-app-tabs,
#ll-app-tabs > div,
#home-tab,
#text-tab,
#image-tab,
#file-tab,
#csv-tab,
#voice-tab,
#evaluation-tab,
#about-tab,
.ll-home {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    height: auto !important;
    min-height: 0 !important;
    overflow-x: clip !important;
}

.gradio-container {
    display: block !important;
}

.gradio-container img,
.gradio-container video,
.gradio-container canvas,
.gradio-container svg {
    max-width: 100%;
}

.gradio-container button,
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container table,
.gradio-container pre,
.gradio-container code {
    max-width: 100%;
}

.gradio-container p,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container span,
.gradio-container small,
.gradio-container strong,
.gradio-container td,
.gradio-container th {
    overflow-wrap: anywhere;
    word-break: normal;
}

/* Never use hidden-on-load animation states in hosted mode. */
.reveal-on-scroll,
.reveal-on-scroll[data-ll-reveal="true"],
.reveal-on-scroll.is-visible,
.reveal-on-scroll[data-ll-reveal="true"].is-visible,
#home-tab .reveal-on-scroll,
#home-tab .reveal-on-scroll[data-ll-reveal="true"],
#home-tab .reveal-on-scroll.is-visible,
#home-tab .reveal-on-scroll[data-ll-reveal="true"].is-visible {
    opacity: 1 !important;
    visibility: visible !important;
    transform: none !important;
    transition: none !important;
}

.ll-tab-enter,
#home-tab .ll-hero-content,
#home-tab .ll-hero-machine,
#home-tab .ll-bento-card {
    animation: none !important;
    opacity: 1 !important;
    visibility: visible !important;
}

/* Avoid iframe auto-height feedback caused by nested 100vh sections. */
.ll-hero-section {
    min-height: 0 !important;
    grid-template-columns: minmax(0, 1.02fr) minmax(0, .98fr) !important;
    overflow: clip !important;
}

.ll-hero-content,
.ll-hero-machine,
.ll-machine-frame,
.ll-machine-core,
.ll-section-shell,
.ll-process-section,
.ll-engine-section,
.ll-section-heading,
.ll-bento-grid,
.ll-bento-card,
.ll-process-track,
.ll-workspace-page,
.ll-workspace-grid,
.ll-panel,
.ll-about-page,
.ll-about-hero,
.ll-about-grid,
.ll-architecture-panel,
.ll-footer {
    min-width: 0 !important;
    max-width: 100% !important;
}

.ll-machine-frame {
    width: min(520px, 100%) !important;
}

.ll-bento-grid,
.ll-process-track,
.ll-about-grid,
.ll-kpi-grid,
.ll-result-meta-grid,
.ll-model-evidence,
.ll-architecture-flow {
    width: 100%;
}

/* Touch devices should not inherit hover/tilt transforms. */
@media (hover: none), (pointer: coarse) {
    .ll-bento-card,
    .ll-bento-card:hover,
    .ll-machine-frame,
    .ll-hero-machine:hover .ll-machine-frame,
    .ll-primary-cta,
    .ll-primary-cta:hover,
    .ll-secondary-cta,
    .ll-secondary-cta:hover,
    .ll-command-button,
    .ll-command-button:hover,
    .ll-theme-button,
    .ll-theme-button:hover {
        transform: none !important;
    }

    .ll-glow-a,
    .ll-glow-b,
    .ll-radar-ring,
    .ll-radar-scan,
    .ll-node,
    .ll-online-chip i,
    .ll-floating-label {
        animation: none !important;
    }
}

@media (max-width: 1180px) {
    .ll-hero-section {
        grid-template-columns: 1fr !important;
    }

    .ll-hero-machine {
        min-height: 440px !important;
    }

    .ll-machine-frame {
        width: min(560px, 100%) !important;
    }
}

@media (max-width: 860px) {
    body::after {
        opacity: 0 !important;
    }

    .ll-topbar {
        width: 100% !important;
        grid-template-columns: minmax(0, 1fr) auto !important;
        gap: 10px !important;
        padding: 10px 14px !important;
    }

    .ll-topbar-actions {
        gap: 6px !important;
    }

    .ll-hero-section {
        width: 100% !important;
        padding: 52px 18px 66px !important;
        gap: 34px !important;
    }

    .ll-hero-content {
        width: 100% !important;
    }

    .ll-hero-content h1 {
        font-size: clamp(42px, 11vw, 68px) !important;
        line-height: .98 !important;
        letter-spacing: -.055em !important;
    }

    .ll-hero-machine {
        width: 100% !important;
        min-height: 390px !important;
    }

    .ll-machine-frame {
        width: min(520px, 100%) !important;
        transform: none !important;
    }

    .ll-section-shell,
    .ll-process-section {
        width: 100% !important;
        padding: 64px 18px !important;
    }

    .ll-engine-section {
        width: calc(100% - 36px) !important;
        margin: 0 18px 80px !important;
        padding: 30px 22px !important;
    }

    .ll-workspace-page,
    .ll-about-page {
        width: calc(100% - 24px) !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
    }

    .ll-footer {
        width: 100% !important;
        padding: 24px 18px !important;
    }
}

@media (max-width: 560px) {
    .ll-topbar {
        position: sticky !important;
        min-height: 62px !important;
    }

    .ll-brand {
        gap: 8px !important;
        min-width: 0 !important;
    }

    .ll-brand-wordmark {
        min-width: 0 !important;
    }

    .ll-brand-wordmark strong {
        font-size: 15px !important;
        white-space: nowrap;
    }

    .ll-hero-section {
        padding: 42px 14px 54px !important;
        gap: 24px !important;
    }

    .ll-hero-badge {
        max-width: 100% !important;
        white-space: normal !important;
        line-height: 1.45 !important;
    }

    .ll-hero-content h1 {
        font-size: clamp(36px, 12.2vw, 50px) !important;
        line-height: 1 !important;
        letter-spacing: -.045em !important;
    }

    .ll-hero-content h1 span {
        margin-top: 8px !important;
    }

    .ll-hero-content > p {
        margin-top: 20px !important;
        font-size: 14px !important;
        line-height: 1.65 !important;
    }

    .ll-hero-actions {
        width: 100% !important;
        gap: 9px !important;
        margin-top: 26px !important;
    }

    .ll-primary-cta,
    .ll-secondary-cta {
        width: 100% !important;
        min-width: 0 !important;
        min-height: 50px !important;
        padding-inline: 14px !important;
    }

    .ll-hero-proof {
        grid-template-columns: 1fr !important;
        margin-top: 28px !important;
    }

    .ll-hero-proof div {
        width: 100% !important;
        padding: 12px 0 !important;
        border-bottom: 1px solid var(--ll-border);
        flex-direction: row !important;
        align-items: baseline !important;
        gap: 8px !important;
    }

    .ll-hero-machine {
        min-height: 320px !important;
    }

    .ll-machine-frame {
        width: 100% !important;
        max-width: 410px !important;
        padding: 12px !important;
        border-radius: 24px !important;
        aspect-ratio: auto !important;
    }

    .ll-machine-core {
        min-height: 235px !important;
        height: auto !important;
    }

    .ll-core-logo {
        width: 88px !important;
        height: 88px !important;
        border-radius: 26px !important;
    }

    .ll-core-logo svg {
        width: 66px !important;
        height: 66px !important;
    }

    .ll-machine-readout {
        grid-template-columns: 1fr !important;
    }

    .ll-section-shell,
    .ll-process-section {
        padding: 54px 14px !important;
    }

    .ll-section-heading {
        gap: 14px !important;
        margin-bottom: 24px !important;
    }

    .ll-section-heading h2 {
        font-size: clamp(32px, 10vw, 44px) !important;
        letter-spacing: -.045em !important;
    }

    .ll-bento-grid,
    .ll-process-track,
    .ll-about-grid,
    .ll-kpi-grid,
    .ll-model-evidence,
    .ll-result-meta-grid {
        grid-template-columns: minmax(0, 1fr) !important;
    }

    .ll-bento-card,
    .ll-bento-text,
    .ll-bento-image,
    .ll-bento-file,
    .ll-bento-voice,
    .ll-bento-csv,
    .ll-bento-evaluation,
    .ll-bento-about {
        width: 100% !important;
        min-height: 260px !important;
        grid-column: auto !important;
        grid-row: auto !important;
        padding: 20px !important;
    }

    .ll-card-arrow {
        right: 16px !important;
        bottom: 16px !important;
    }

    .ll-process-track article {
        min-height: 170px !important;
    }

    .ll-engine-section {
        width: calc(100% - 28px) !important;
        margin: 0 14px 60px !important;
        padding: 25px 18px !important;
        border-radius: 25px !important;
    }

    .ll-workspace-page,
    .ll-about-page {
        width: calc(100% - 16px) !important;
        padding-top: 22px !important;
        padding-bottom: 70px !important;
    }

    .ll-workspace-hero,
    .ll-panel,
    .ll-about-hero,
    .ll-architecture-panel {
        width: 100% !important;
        max-width: 100% !important;
    }

    .ll-workspace-hero h1,
    .ll-about-hero h1 {
        font-size: clamp(34px, 11vw, 46px) !important;
    }

    .ll-about-mark {
        width: min(170px, 58vw) !important;
        height: min(170px, 58vw) !important;
    }

    .ll-table-wrap,
    .ll-data-tabs,
    .ll-technical-accordion {
        width: 100% !important;
        max-width: 100% !important;
    }

    .ll-table-wrap {
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch;
    }

    .ll-footer-meta {
        display: none !important;
    }

    .ll-command-backdrop {
        padding: 8vh 10px 14px !important;
    }

    .ll-command-palette {
        width: 100% !important;
        max-height: 84dvh !important;
        overflow-y: auto !important;
        border-radius: 22px !important;
        padding: 15px !important;
    }
}

"""
