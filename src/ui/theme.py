"""Client-side behavior for the LinguaLens PrismOS interface.

This version is intentionally conservative for hosted Gradio deployments:
- no permanent MutationObserver loop;
- no IntersectionObserver-based visibility hiding;
- touch devices do not receive tilt or magnetic transforms;
- tab discovery retries are bounded and then stop;
- homepage content stays visible even if JavaScript loads late.
"""

APP_JS = r"""
(() => {
    if (window.__LINGUALENS_PRISMOS_BOOTED__) return;
    window.__LINGUALENS_PRISMOS_BOOTED__ = true;

    const root = document.documentElement;
    const storageKey = "lingualens-prismos-theme";
    const tabIds = [
        "home-tab", "text-tab", "image-tab", "file-tab",
        "csv-tab", "voice-tab", "evaluation-tab", "about-tab"
    ];
    const tabLabels = {
        "home-tab": "Home",
        "text-tab": "Text",
        "image-tab": "Image",
        "file-tab": "Documents",
        "csv-tab": "CSV Batch",
        "voice-tab": "Voice",
        "evaluation-tab": "Evaluation",
        "about-tab": "About"
    };

    let currentTheme = "dark";
    let paletteOverflowBefore = "";
    let pointerFrame = 0;

    const prefersReducedMotion = () =>
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    const hasFinePointer = () =>
        window.matchMedia?.("(hover: hover) and (pointer: fine)").matches;

    const preferredTheme = () => {
        const saved = localStorage.getItem(storageKey);
        if (saved === "light" || saved === "dark") return saved;
        return window.matchMedia?.("(prefers-color-scheme: light)").matches
            ? "light"
            : "dark";
    };

    const applyTheme = (theme) => {
        currentTheme = theme === "light" ? "light" : "dark";
        root.dataset.llTheme = currentTheme;
        if (document.body) document.body.dataset.llTheme = currentTheme;
        document.querySelectorAll(".gradio-container").forEach((node) => {
            node.dataset.llTheme = currentTheme;
        });
        localStorage.setItem(storageKey, currentTheme);

        const button = document.getElementById("ll-theme-toggle");
        if (button) {
            button.title = currentTheme === "dark"
                ? "Switch to light theme"
                : "Switch to dark theme";
            button.setAttribute("aria-label", button.title);
        }
    };

    const updateNav = (tabId) => {
        document.querySelectorAll(".ll-nav-link").forEach((button) => {
            button.classList.toggle("is-active", button.dataset.llTab === tabId);
        });
    };

    const findTabButton = (tabId) => {
        const direct = document.getElementById(`${tabId}-button`);
        if (direct) return direct;

        const tabsRoot = document.getElementById("ll-app-tabs") || document;
        const expected = tabLabels[tabId];
        return Array.from(tabsRoot.querySelectorAll('button[role="tab"]')).find((button) => {
            const controls = button.getAttribute("aria-controls") || "";
            const text = (button.textContent || "").trim();
            return controls === tabId || controls.includes(tabId) || text === expected;
        }) || null;
    };

    const scrollToPage = (tabId) => {
        if (prefersReducedMotion()) {
            if (tabId === "home-tab") window.scrollTo(0, 0);
            else document.getElementById(tabId)?.scrollIntoView({ block: "start" });
            return;
        }

        if (tabId === "home-tab") {
            window.scrollTo({ top: 0, behavior: "smooth" });
        } else {
            (document.getElementById(tabId) || document.getElementById("ll-app-tabs"))
                ?.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    };

    const openTab = (tabId, shouldScroll = true) => {
        const button = findTabButton(tabId);
        if (!button) return false;
        button.click();
        updateNav(tabId);
        if (shouldScroll) window.setTimeout(() => scrollToPage(tabId), 50);
        return true;
    };

    const palette = () => document.getElementById("ll-command-backdrop");

    const setPalette = (open) => {
        const node = palette();
        if (!node) return;
        node.classList.toggle("is-open", open);
        node.setAttribute("aria-hidden", open ? "false" : "true");

        if (open) {
            paletteOverflowBefore = document.body.style.overflow || "";
            document.body.style.overflow = "hidden";
            node.querySelector("button[data-ll-tab]")?.focus();
        } else {
            document.body.style.overflow = paletteOverflowBefore;
        }
    };

    const ensureVisibleContent = () => {
        document.querySelectorAll(".reveal-on-scroll").forEach((node) => {
            node.classList.add("is-visible");
            node.removeAttribute("data-ll-reveal");
        });
        document.getElementById("home-tab")?.classList.add("ll-home-ready");
    };

    const setupTiltCards = () => {
        if (!hasFinePointer() || prefersReducedMotion()) return;
        document.querySelectorAll(".ll-tilt-card:not([data-ll-tilt])").forEach((card) => {
            card.dataset.llTilt = "true";
            card.addEventListener("pointermove", (event) => {
                const rect = card.getBoundingClientRect();
                if (!rect.width || !rect.height) return;
                const x = event.clientX - rect.left;
                const y = event.clientY - rect.top;
                const rx = ((y / rect.height) - 0.5) * -2.6;
                const ry = ((x / rect.width) - 0.5) * 3.2;
                card.style.setProperty("--card-x", `${x}px`);
                card.style.setProperty("--card-y", `${y}px`);
                card.style.transform = `perspective(900px) rotateX(${rx}deg) rotateY(${ry}deg) translateY(-5px)`;
            });
            card.addEventListener("pointerleave", () => {
                card.style.transform = "";
            });
        });
    };

    const setupMagneticButtons = () => {
        if (!hasFinePointer() || prefersReducedMotion()) return;
        document.querySelectorAll(".ll-magnetic:not([data-ll-magnetic])").forEach((button) => {
            button.dataset.llMagnetic = "true";
            button.addEventListener("pointermove", (event) => {
                const rect = button.getBoundingClientRect();
                const x = (event.clientX - rect.left - rect.width / 2) * 0.05;
                const y = (event.clientY - rect.top - rect.height / 2) * 0.06;
                button.style.transform = `translate(${x}px, ${y - 2}px)`;
            });
            button.addEventListener("pointerleave", () => {
                button.style.transform = "";
            });
        });
    };

    const bindTabButtons = () => {
        tabIds.forEach((tabId) => {
            const button = findTabButton(tabId);
            if (!button || button.dataset.llBound === "true") return;
            button.dataset.llBound = "true";
            button.addEventListener("click", () => updateNav(tabId));
        });
    };

    const initializeUi = () => {
        ensureVisibleContent();
        bindTabButtons();
        setupTiltCards();
        setupMagneticButtons();
        applyTheme(currentTheme || preferredTheme());
    };

    document.addEventListener("click", (event) => {
        const themeButton = event.target.closest("#ll-theme-toggle");
        if (themeButton) {
            applyTheme(currentTheme === "dark" ? "light" : "dark");
            return;
        }

        if (event.target.closest("#ll-command-open")) {
            setPalette(true);
            return;
        }
        if (event.target.closest("#ll-command-close")) {
            setPalette(false);
            return;
        }
        if (event.target === palette()) {
            setPalette(false);
            return;
        }

        const tabTarget = event.target.closest("[data-ll-tab]");
        if (tabTarget) {
            event.preventDefault();
            setPalette(false);
            openTab(tabTarget.dataset.llTab, true);
            return;
        }

        const scrollTarget = event.target.closest("[data-ll-scroll]");
        if (scrollTarget) {
            event.preventDefault();
            document.getElementById(scrollTarget.dataset.llScroll)?.scrollIntoView({
                behavior: prefersReducedMotion() ? "auto" : "smooth",
                block: "start"
            });
        }
    });

    document.addEventListener("keydown", (event) => {
        if ((event.altKey || event.metaKey) && event.key.toLowerCase() === "k") {
            event.preventDefault();
            setPalette(!palette()?.classList.contains("is-open"));
        }
        if (event.key === "Escape") setPalette(false);
    });

    const onScroll = () => {
        if (pointerFrame) return;
        pointerFrame = requestAnimationFrame(() => {
            const top = Math.max(window.scrollY || 0, 0);
            const scrollHeight = Math.max(document.documentElement.scrollHeight, document.body?.scrollHeight || 0);
            const max = Math.max(scrollHeight - window.innerHeight, 1);
            root.style.setProperty("--ll-scroll-progress", `${Math.min(100, (top / max) * 100)}%`);
            document.getElementById("ll-topbar")?.classList.toggle("is-scrolled", top > 14);
            pointerFrame = 0;
        });
    };

    const onPointerMove = (event) => {
        if (!hasFinePointer()) return;
        root.style.setProperty("--ll-mx", `${event.clientX}px`);
        root.style.setProperty("--ll-my", `${event.clientY}px`);
    };

    currentTheme = preferredTheme();
    applyTheme(currentTheme);
    window.addEventListener("scroll", onScroll, { passive: true });
    if (hasFinePointer()) {
        window.addEventListener("pointermove", onPointerMove, { passive: true });
    }
    onScroll();

    // Gradio may hydrate components after the first script execution. Retry a
    // small, finite number of times rather than observing every DOM mutation.
    [0, 150, 400, 900, 1800, 3200].forEach((delay) => {
        window.setTimeout(initializeUi, delay);
    });

    // Ensure the initial Home tab remains selected after hydration only when
    // Gradio has not selected any primary tab itself.
    window.setTimeout(() => {
        const rootTabs = document.getElementById("ll-app-tabs");
        const selected = rootTabs?.querySelector('button[role="tab"][aria-selected="true"]');
        if (!selected) openTab("home-tab", false);
        updateNav("home-tab");
        ensureVisibleContent();
    }, 700);
})();
"""

INIT_THEME_JS = APP_JS
TOGGLE_THEME_JS = "() => {}"
