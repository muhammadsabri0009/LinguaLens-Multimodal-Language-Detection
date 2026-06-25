"""Client-side behavior for the LinguaLens PrismOS interface."""

APP_JS = r"""
(() => {
    const root = document.documentElement;
    const storageKey = "lingualens-prismos-theme";
    const tabIds = [
        "home-tab", "text-tab", "image-tab", "file-tab",
        "csv-tab", "voice-tab", "evaluation-tab", "about-tab"
    ];

    const preferredTheme = () => {
        const saved = localStorage.getItem(storageKey);
        if (saved === "light" || saved === "dark") return saved;
        return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
    };

    const applyTheme = (theme) => {
        root.dataset.llTheme = theme;
        document.body.dataset.llTheme = theme;
        document.querySelectorAll(".gradio-container").forEach((node) => {
            node.dataset.llTheme = theme;
        });
        localStorage.setItem(storageKey, theme);
        const button = document.getElementById("ll-theme-toggle");
        if (button) {
            button.title = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
            button.setAttribute("aria-label", button.title);
        }
    };

    const updateNav = (tabId) => {
        document.querySelectorAll(".ll-nav-link").forEach((button) => {
            button.classList.toggle("is-active", button.dataset.llTab === tabId);
        });
    };

    const animateSelectedPage = (tabId) => {
        const page = document.getElementById(tabId);
        if (!page) return;
        page.classList.remove("ll-tab-enter");
        void page.offsetWidth;
        page.classList.add("ll-tab-enter");
    };

    const openTab = (tabId, shouldScroll = true) => {
        const button = document.getElementById(`${tabId}-button`);
        if (!button) return;
        button.click();
        updateNav(tabId);
        window.setTimeout(() => {
            animateSelectedPage(tabId);
            setupReveal();
            if (shouldScroll) {
                if (tabId === "home-tab") {
                    window.scrollTo({ top: 0, behavior: "smooth" });
                } else {
                    (document.getElementById(tabId) || document.getElementById("ll-app-tabs"))
                        ?.scrollIntoView({ behavior: "smooth", block: "start" });
                }
            }
        }, 80);
    };

    const palette = () => document.getElementById("ll-command-backdrop");
    const setPalette = (open) => {
        const node = palette();
        if (!node) return;
        node.classList.toggle("is-open", open);
        node.setAttribute("aria-hidden", open ? "false" : "true");
        document.body.style.overflow = open ? "hidden" : "";
        if (open) node.querySelector("button[data-ll-tab]")?.focus();
    };

    const setupReveal = () => {
        const nodes = document.querySelectorAll(".reveal-on-scroll:not([data-ll-reveal])");
        const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

        if (reducedMotion || !("IntersectionObserver" in window)) {
            nodes.forEach((node) => {
                node.dataset.llReveal = "true";
                node.classList.add("is-visible");
            });
            return;
        }

        const observer = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("is-visible");
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.08, rootMargin: "0px 0px -36px 0px" });

        nodes.forEach((node) => {
            node.dataset.llReveal = "true";

            const rect = node.getBoundingClientRect();
            const alreadyVisible =
                rect.top < window.innerHeight * 1.05 &&
                rect.bottom > 0;

            if (alreadyVisible) {
                node.classList.add("is-visible");
            } else {
                observer.observe(node);
            }
        });
    };

    const setupTiltCards = () => {
        document.querySelectorAll(".ll-tilt-card:not([data-ll-tilt])").forEach((card) => {
            card.dataset.llTilt = "true";
            card.addEventListener("pointermove", (event) => {
                if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
                const rect = card.getBoundingClientRect();
                const x = event.clientX - rect.left;
                const y = event.clientY - rect.top;
                const rx = ((y / rect.height) - .5) * -3.8;
                const ry = ((x / rect.width) - .5) * 4.8;
                card.style.setProperty("--card-x", `${x}px`);
                card.style.setProperty("--card-y", `${y}px`);
                card.style.transform = `perspective(900px) rotateX(${rx}deg) rotateY(${ry}deg) translateY(-8px)`;
            });
            card.addEventListener("pointerleave", () => {
                card.style.transform = "";
            });
        });
    };

    const setupMagneticButtons = () => {
        document.querySelectorAll(".ll-magnetic:not([data-ll-magnetic])").forEach((button) => {
            button.dataset.llMagnetic = "true";
            button.addEventListener("pointermove", (event) => {
                if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
                const rect = button.getBoundingClientRect();
                const x = (event.clientX - rect.left - rect.width / 2) * .08;
                const y = (event.clientY - rect.top - rect.height / 2) * .12;
                button.style.transform = `translate(${x}px, ${y - 3}px)`;
            });
            button.addEventListener("pointerleave", () => {
                button.style.transform = "";
            });
        });
    };

    const bindTabButtons = () => {
        tabIds.forEach((tabId) => {
            const button = document.getElementById(`${tabId}-button`);
            if (!button || button.dataset.llBound) return;
            button.dataset.llBound = "true";
            button.addEventListener("click", () => {
                updateNav(tabId);
                animateSelectedPage(tabId);
            });
        });
    };

    document.addEventListener("click", (event) => {
        const themeButton = event.target.closest("#ll-theme-toggle");
        if (themeButton) {
            applyTheme((root.dataset.llTheme || "dark") === "dark" ? "light" : "dark");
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
            openTab(tabTarget.dataset.llTab);
            return;
        }

        const scrollTarget = event.target.closest("[data-ll-scroll]");
        if (scrollTarget) {
            event.preventDefault();
            document.getElementById(scrollTarget.dataset.llScroll)?.scrollIntoView({
                behavior: "smooth", block: "start"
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

    let ticking = false;
    const onScroll = () => {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(() => {
            const top = window.scrollY || 0;
            const max = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
            root.style.setProperty("--ll-scroll-progress", `${Math.min(100, top / max * 100)}%`);
            document.getElementById("ll-topbar")?.classList.toggle("is-scrolled", top > 14);
            ticking = false;
        });
    };

    const onPointerMove = (event) => {
        root.style.setProperty("--ll-mx", `${event.clientX}px`);
        root.style.setProperty("--ll-my", `${event.clientY}px`);
    };

    applyTheme(preferredTheme());
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    onScroll();

    const refresh = () => {
        bindTabButtons();
        setupReveal();
        setupTiltCards();
        setupMagneticButtons();
        applyTheme(root.dataset.llTheme || preferredTheme());
    };

    const observer = new MutationObserver(refresh);
    observer.observe(document.body, { childList: true, subtree: true });
    refresh();

    window.setTimeout(() => {
        updateNav("home-tab");
        animateSelectedPage("home-tab");
        refresh();
    }, 300);
})();
"""

INIT_THEME_JS = APP_JS
TOGGLE_THEME_JS = "() => {}"
