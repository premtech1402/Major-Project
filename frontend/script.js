const DEFAULT_API_URL = "http://127.0.0.1:8000";
const API_BASE_URL = (() => {
    if (window.location.protocol === "file:") {
        return DEFAULT_API_URL;
    }

    if (window.location.pathname.startsWith("/app") || window.location.port === "8000") {
        return window.location.origin;
    }

    return DEFAULT_API_URL;
})();

const THEME_COLORS = {
    light: "#f6f2ea",
    dark: "#07131d",
};
const ALLOWED_FILE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".avif"];

const state = {
    selectedFile: null,
    lastResult: null,
    theme: localStorage.getItem("crack-theme") || (
        window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"
    ),
};

const elements = {
    root: document.documentElement,
    themeMeta: document.querySelector('meta[name="theme-color"]'),
    docsLink: document.getElementById("docsLink"),
    themeToggle: document.getElementById("themeToggle"),
    themeToggleLabel: document.getElementById("themeToggleLabel"),
    apiStatus: document.getElementById("apiStatus"),
    heroStatusLabel: document.getElementById("heroStatusLabel"),
    modelValue: document.getElementById("modelValue"),
    backendValue: document.getElementById("backendValue"),
    healthMessage: document.getElementById("healthMessage"),
    sideStatusValue: document.getElementById("sideStatusValue"),
    sideModelValue: document.getElementById("sideModelValue"),
    sideBackendValue: document.getElementById("sideBackendValue"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    sensitivitySelect: document.getElementById("sensitivitySelect"),
    previewCard: document.getElementById("previewCard"),
    previewImage: document.getElementById("previewImage"),
    fileName: document.getElementById("fileName"),
    fileMeta: document.getElementById("fileMeta"),
    clearButton: document.getElementById("clearButton"),
    analyzeButton: document.getElementById("analyzeButton"),
    analyzeLabel: document.getElementById("analyzeLabel"),
    statusText: document.getElementById("statusText"),
    loader: document.getElementById("loader"),
    errorBanner: document.getElementById("errorBanner"),
    errorText: document.getElementById("errorText"),
    resultsSection: document.getElementById("resultsSection"),
    originalImage: document.getElementById("originalImage"),
    maskImage: document.getElementById("maskImage"),
    overlayImage: document.getElementById("overlayImage"),
    confidenceMetric: document.getElementById("confidenceMetric"),
    crackMetric: document.getElementById("crackMetric"),
    maskPixelsMetric: document.getElementById("maskPixelsMetric"),
    sensitivityMetric: document.getElementById("sensitivityMetric"),
    modeMetric: document.getElementById("modeMetric"),
    timeMetric: document.getElementById("timeMetric"),
    resultFileName: document.getElementById("resultFileName"),
    resultSummaryText: document.getElementById("resultSummaryText"),
    comparisonBefore: document.getElementById("comparisonBefore"),
    comparisonAfter: document.getElementById("comparisonAfter"),
    comparisonOverlay: document.getElementById("comparisonOverlay"),
    comparisonDivider: document.getElementById("comparisonDivider"),
    comparisonSlider: document.getElementById("comparisonSlider"),
    downloadOriginal: document.getElementById("downloadOriginal"),
    downloadMask: document.getElementById("downloadMask"),
    downloadOverlay: document.getElementById("downloadOverlay"),
    reveals: Array.from(document.querySelectorAll(".reveal")),
};

function init() {
    hydrateLinks();
    applyTheme(state.theme);
    bindTheme();
    bindUpload();
    bindPrediction();
    bindDownloads();
    bindComparison();
    bindReveals();
    checkHealth();
}

function hydrateLinks() {
    elements.docsLink.href = `${API_BASE_URL}/docs`;
}

function bindTheme() {
    elements.themeToggle.addEventListener("click", () => {
        const nextTheme = elements.root.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(nextTheme);
    });
}

function applyTheme(theme) {
    state.theme = theme;
    elements.root.dataset.theme = theme;
    localStorage.setItem("crack-theme", theme);
    elements.themeToggleLabel.textContent = theme === "dark" ? "Light mode" : "Dark mode";

    if (elements.themeMeta) {
        elements.themeMeta.setAttribute("content", THEME_COLORS[theme]);
    }
}

function bindUpload() {
    ["dragenter", "dragover"].forEach((eventName) => {
        elements.dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            elements.dropzone.classList.add("drag-active");
        });
    });

    ["dragleave", "drop"].forEach((eventName) => {
        elements.dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            elements.dropzone.classList.remove("drag-active");
        });
    });

    elements.dropzone.addEventListener("drop", (event) => {
        const [file] = event.dataTransfer.files;
        if (file) {
            handleSelectedFile(file);
        }
    });

    elements.fileInput.addEventListener("change", (event) => {
        const [file] = event.target.files;
        if (file) {
            handleSelectedFile(file);
        }
    });

    elements.clearButton.addEventListener("click", resetSelection);
}

function handleSelectedFile(file) {
    hideError();

    const normalizedName = (file.name || "").toLowerCase();
    const hasSupportedExtension = ALLOWED_FILE_EXTENSIONS.some((extension) => normalizedName.endsWith(extension));
    const hasImageMimeType = (file.type || "").startsWith("image/");

    if (!hasImageMimeType && !hasSupportedExtension) {
        showError("Please upload a supported image file in JPG, JPEG, PNG, WEBP, or AVIF format.");
        return;
    }

    if (file.size > 15 * 1024 * 1024) {
        showError("The image is larger than 15 MB. Please choose a smaller file.");
        return;
    }

    state.selectedFile = file;
    state.lastResult = null;
    elements.resultsSection.classList.add("hidden");

    const reader = new FileReader();
    reader.onload = () => {
        elements.previewImage.src = reader.result;
        elements.previewCard.classList.remove("hidden");
    };
    reader.readAsDataURL(file);

    elements.fileName.textContent = file.name;
    elements.fileMeta.textContent = `${formatBytes(file.size)} | ${file.type || "Unknown format"}`;
    elements.analyzeButton.disabled = false;
    elements.statusText.textContent = "Image ready. Run analysis to generate crack masks and visual overlays.";
    elements.resultFileName.textContent = file.name;
    elements.resultSummaryText.textContent = "Image selected. Start the analysis to populate segmentation outputs and metrics.";
}

function resetSelection() {
    state.selectedFile = null;
    state.lastResult = null;
    elements.fileInput.value = "";
    elements.previewCard.classList.add("hidden");
    elements.resultsSection.classList.add("hidden");
    elements.analyzeButton.disabled = true;
    elements.statusText.textContent = "Upload an image to begin crack segmentation.";
    elements.resultFileName.textContent = "Not processed yet";
    elements.resultSummaryText.textContent = "Run a prediction to populate crack statistics, latency, and segmentation details.";
    hideError();
}

function bindPrediction() {
    elements.analyzeButton.addEventListener("click", runPrediction);
}

async function runPrediction() {
    if (!state.selectedFile) {
        showError("Select an image before starting the analysis.");
        return;
    }

    hideError();
    setLoading(true);

    try {
        const formData = new FormData();
        formData.append("file", state.selectedFile);
        formData.append("sensitivity", elements.sensitivitySelect.value);

        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: "POST",
            body: formData,
        });

        const payload = await parseResponse(response);
        if (!response.ok) {
            throw new Error(payload.detail || "Prediction request failed.");
        }

        renderResult(payload);
    } catch (error) {
        showError(error.message || "Prediction failed.");
    } finally {
        setLoading(false);
    }
}

async function parseResponse(response) {
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
        return response.json();
    }

    return { detail: await response.text() };
}

function renderResult(result) {
    state.lastResult = result;

    elements.originalImage.src = result.original_image;
    elements.maskImage.src = result.predicted_mask;
    elements.overlayImage.src = result.overlay_image;
    elements.comparisonBefore.src = result.original_image;
    elements.comparisonAfter.src = result.overlay_image;
    updateComparison(Number(elements.comparisonSlider.value));

    const confidence = Math.round((result.confidence || 0) * 100);
    const crackRatio = ((result.crack_ratio || 0) * 100).toFixed(2);
    const latency = formatLatency(result.processing_ms || 0);
    const sensitivityLabel = humanizeMode(result.sensitivity || elements.sensitivitySelect.value);

    elements.confidenceMetric.textContent = `${confidence}%`;
    elements.crackMetric.textContent = `${crackRatio}%`;
    elements.maskPixelsMetric.textContent = formatNumber(result.mask_pixels || 0);
    elements.sensitivityMetric.textContent = sensitivityLabel;
    elements.modeMetric.textContent = humanizeMode(result.inference_mode);
    elements.timeMetric.textContent = latency;
    elements.resultFileName.textContent = result.filename || state.selectedFile?.name || "Processed image";
    if ((result.mask_pixels || 0) === 0) {
        elements.resultSummaryText.textContent =
            `${humanizeMode(result.inference_mode)} completed in ${latency} using ${sensitivityLabel} sensitivity. ` +
            `No reliable crack region was retained, so the output mask stayed empty and the confidence remained low.`;
    } else {
        elements.resultSummaryText.textContent =
            `${humanizeMode(result.inference_mode)} completed in ${latency} using ${sensitivityLabel} sensitivity. ` +
            `Detected crack response across ${formatNumber(result.mask_pixels || 0)} mask pixels ` +
            `with ${confidence}% confidence and ${crackRatio}% estimated surface coverage.`;
    }

    syncHealthPresentation({
        model_ready: result.model_ready,
        model_status: result.model_status,
        model_backend: result.model_backend,
        message: result.message,
    });

    elements.resultsSection.classList.remove("hidden");
    elements.statusText.textContent = result.message || "Prediction completed successfully.";
    elements.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function bindComparison() {
    elements.comparisonSlider.addEventListener("input", (event) => {
        updateComparison(Number(event.target.value));
    });
}

function updateComparison(value) {
    const clamped = Math.max(0, Math.min(100, value));
    elements.comparisonOverlay.style.width = `${clamped}%`;
    elements.comparisonDivider.style.left = `calc(${clamped}% - 1px)`;
}

function bindDownloads() {
    elements.downloadOriginal.addEventListener("click", () => downloadAsset("original_image.png", state.lastResult?.original_image));
    elements.downloadMask.addEventListener("click", () => downloadAsset("predicted_mask.png", state.lastResult?.predicted_mask));
    elements.downloadOverlay.addEventListener("click", () => downloadAsset("overlay_output.png", state.lastResult?.overlay_image));
}

function downloadAsset(filename, dataUri) {
    if (!dataUri) {
        showError("No prediction output is available to download yet.");
        return;
    }

    const link = document.createElement("a");
    link.href = dataUri;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

async function checkHealth() {
    elements.apiStatus.classList.remove("online", "offline");

    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await parseResponse(response);

        if (!response.ok) {
            throw new Error(data.detail || "Health check failed.");
        }

        syncHealthPresentation(data);
        elements.statusText.textContent = "Upload an image to begin crack segmentation.";
    } catch (error) {
        elements.apiStatus.textContent = "API offline";
        elements.apiStatus.classList.add("offline");
        elements.heroStatusLabel.textContent = "Backend unavailable";
        elements.modelValue.textContent = "Offline";
        elements.backendValue.textContent = "Offline";
        elements.healthMessage.textContent = "Start the FastAPI backend before using the web application.";
        elements.sideStatusValue.textContent = "Offline";
        elements.sideModelValue.textContent = "Unavailable";
        elements.sideBackendValue.textContent = "Unavailable";
        elements.statusText.textContent = "Start the FastAPI backend before running analysis.";
    }
}

function syncHealthPresentation(data) {
    const readyLabel = data.model_ready ? "Service ready" : "Fallback ready";
    const modelLabel = data.model_ready
        ? (data.model_status === "demo-trained" ? "ResU-Net demo weights" : "ResU-Net weights loaded")
        : "Fallback segmentation";
    const backendLabel = data.model_backend === "resunet" ? "Hybrid crack inference" : "Heuristic crack checks";

    elements.apiStatus.textContent = readyLabel;
    elements.apiStatus.classList.remove("offline");
    elements.apiStatus.classList.add("online");
    elements.heroStatusLabel.textContent = data.model_ready
        ? "Inference service online and ready"
        : "Fallback inference pathway online";
    elements.modelValue.textContent = modelLabel;
    elements.backendValue.textContent = backendLabel;
    elements.healthMessage.textContent = data.message || "Ready to analyze uploaded surface images and generate mask plus overlay outputs.";
    elements.sideStatusValue.textContent = readyLabel;
    elements.sideModelValue.textContent = modelLabel;
    elements.sideBackendValue.textContent = backendLabel;
}

function setLoading(isLoading) {
    elements.loader.classList.toggle("hidden", !isLoading);
    elements.analyzeButton.disabled = isLoading || !state.selectedFile;
    elements.analyzeLabel.textContent = isLoading ? "Analyzing..." : "Analyze image";
}

function showError(message) {
    elements.errorText.textContent = message;
    elements.errorBanner.classList.remove("hidden");
}

function hideError() {
    elements.errorBanner.classList.add("hidden");
}

function bindReveals() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        elements.reveals.forEach((element) => element.classList.add("is-visible"));
        return;
    }

    const observer = new IntersectionObserver((entries, currentObserver) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) {
                return;
            }

            entry.target.classList.add("is-visible");
            currentObserver.unobserve(entry.target);
        });
    }, {
        threshold: 0.18,
    });

    elements.reveals.forEach((element) => observer.observe(element));
}

function formatBytes(bytes) {
    if (bytes < 1024) {
        return `${bytes} B`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatLatency(milliseconds) {
    if (milliseconds >= 1000) {
        return `${(milliseconds / 1000).toFixed(2)} s`;
    }

    return `${Math.round(milliseconds)} ms`;
}

function humanizeMode(mode) {
    if (!mode) {
        return "-";
    }

    return mode
        .split("-")
        .map((chunk) => chunk.charAt(0).toUpperCase() + chunk.slice(1))
        .join(" ");
}

function humanizeStatus(status) {
    return status
        .split("-")
        .map((chunk) => chunk.charAt(0).toUpperCase() + chunk.slice(1))
        .join(" ");
}

function formatNumber(value) {
    return new Intl.NumberFormat().format(value);
}

init();
