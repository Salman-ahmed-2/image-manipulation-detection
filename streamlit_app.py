"""Streamlit web application for AI-origin and image manipulation detection."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

try:  # Pillow is used only to downscale previews embedded in theme.html.
    from PIL import Image
except ImportError:  # pragma: no cover - the app still works with raw bytes
    Image = None  # type: ignore[assignment]

from config import Config
from src.models.model_loader import ModelLoader
from src.services.detection_service import DetectionService
from src.services.ela_service import ELAService
from src.services.report_service import ReportService
from src.utils.exceptions import (
    CorruptImageError,
    ModelInferenceError,
    ModelNotLoadedError,
    PayloadTooLargeError,
    ReportGenerationError,
    ValidationError,
)
from src.utils.file_validator import cleanup_session_directory
from src.utils.logger import get_logger

logger = get_logger(__name__)


class StreamlitUploadAdapter:
    """Adapt Streamlit's UploadedFile to the FileStorage-like interface."""

    def __init__(self, uploaded_file: Any) -> None:
        """Wrap an uploaded file object with seekable stream and save support.

        Args:
            uploaded_file: File object returned by ``st.file_uploader``.
        """
        raw_bytes = uploaded_file.getvalue()
        self.filename: str = str(getattr(uploaded_file, "name", "") or "")
        self.stream: io.BytesIO = io.BytesIO(raw_bytes)
        self.content_length: int = len(raw_bytes)

    def save(self, destination: str | Path) -> None:
        """Write the buffered upload bytes to disk.

        Args:
            destination: Target filesystem path for the saved upload.
        """
        self.stream.seek(0)
        Path(destination).write_bytes(self.stream.read())


@st.cache_resource(show_spinner="Loading selected classification model(s)...")
def initialize_app_resources(model_choice: str) -> bool:
    """Initialize runtime directories and load only the requested model(s).

    Args:
        model_choice: Selected model identifier, including the combined option.

    Returns:
        True once directories and model weights have been initialized.
    """
    try:
        for secret_name, config_name in (
            ("KAGGLE_MODELS_DATASET", "KAGGLE_MODELS_DATASET"),
            ("KAGGLE_API_TOKEN", "KAGGLE_API_TOKEN"),
            ("KAGGLE_USERNAME", "KAGGLE_USERNAME"),
            ("KAGGLE_KEY", "KAGGLE_KEY"),
            ("KAGGLE_VIT_SUBDIR", "KAGGLE_VIT_SUBDIR"),
            ("KAGGLE_VIT_ARCHIVE_FILENAME", "KAGGLE_VIT_ARCHIVE_FILENAME"),
            ("KAGGLE_CNN_FILENAME", "KAGGLE_CNN_FILENAME"),
            ("KAGGLE_CNN_ARCHIVE_FILENAME", "KAGGLE_CNN_ARCHIVE_FILENAME"),
            ("HUGGINGFACE_FINETUNED_MODEL_ID", "HUGGINGFACE_FINETUNED_MODEL_ID"),
            ("HUGGINGFACE_FINETUNED_MODEL_REVISION", "HUGGINGFACE_FINETUNED_MODEL_REVISION"),
            ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"),
        ):
            secret_value = st.secrets.get(secret_name)
            if secret_value:
                setattr(Config, config_name, str(secret_value))
                if secret_name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
                    os.environ[secret_name] = str(secret_value)
    except StreamlitSecretNotFoundError:
        logger.debug("No Streamlit secrets.toml found; using local Config defaults.")

    Config.init_app()
    ModelLoader.load_selected_models((model_choice,))
    logger.info("Streamlit application resources initialized.")
    return True


def run_analysis(
    uploaded_file: Any,
    model_choice: str,
    session_id: str,
    include_ela: bool = True,
) -> Dict[str, Any]:
    """Execute validation, metadata inspection, ML inference, and optional ELA.

    Args:
        uploaded_file: File object returned by ``st.file_uploader``.
        model_choice: Selected model identifier from ``Config.APP_SUPPORTED_MODELS``.
        session_id: Session-scoped identifier for temporary artifacts.
        include_ela: Whether to generate an Error Level Analysis visualization.

    Returns:
        Dictionary containing ``DetectionService`` results, optional ``ela_image_path``,
        and compiled ``pdf_bytes`` when report generation succeeds.

    Raises:
        ValidationError: If no file is provided or validation fails.
        PayloadTooLargeError: If the uploaded image exceeds ``Config.MAX_CONTENT_LENGTH``.
        CorruptImageError: If the image file cannot be decoded.
        ModelNotLoadedError: If the selected model is unavailable.
        ModelInferenceError: If model inference fails.
    """
    if uploaded_file is None:
        raise ValidationError("Please upload a JPEG or PNG image before analyzing.")

    adapted_file = StreamlitUploadAdapter(uploaded_file)
    result = DetectionService(model_name=model_choice).analyze_image(
        adapted_file,
        session_id=session_id,
        model_choice=model_choice,
    )
    result["model_choice"] = model_choice

    ela_path: Optional[Path] = None
    if include_ela:
        try:
            ela_path = ELAService().generate_and_save(
                Path(result["original_image_path"]),
                session_id=session_id,
                quality=Config.ELA_QUALITY,
            )
            result["ela_image_path"] = str(ela_path)
            result["ela_disclaimer"] = Config.ELA_DISCLAIMER
        except (OSError, TypeError, ValueError, ValidationError) as error:
            logger.warning("ELA generation skipped for session %s: %s", session_id, error)
            result["ela_image_path"] = None

    try:
        result["pdf_bytes"] = ReportService.generate_pdf_report(
            results_data=result,
            original_image_path=Path(result["original_image_path"]),
            ela_image_path=ela_path,
        )
    except ReportGenerationError as error:
        logger.warning("PDF report generation skipped for session %s: %s", session_id, error)
        result["pdf_bytes"] = None

    return result


def _load_styles_css() -> Optional[str]:
    """Read the current ``styles.css`` contents."""
    css_path = Config.BASE_DIR / "styles.css"
    if not css_path.is_file():
        return None
    return css_path.read_text(encoding="utf-8")


def _load_theme_html() -> Optional[str]:
    """Read the current ``theme.html`` contents."""
    theme_path = Config.BASE_DIR / "theme.html"
    if not theme_path.is_file():
        return None
    return theme_path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_preview_data_url(raw_bytes: bytes, ext: str) -> Optional[str]:
    """Cache downscaled preview data URLs across model-switch reruns."""
    return _bytes_to_data_url(raw_bytes, ext=ext, max_side=640)


def _inject_styles() -> None:
    """Inject ``styles.css``.

    The embedded theme uses this stylesheet for matching native Streamlit controls.
    """
    css_content = _load_styles_css()
    if css_content is None:
        logger.warning("styles.css not found; running with default styling.")
        return
    st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def _short_session_id() -> str:
    """Return the short ``VL-XXXX`` session label used by theme.html."""
    raw = str(st.session_state.get("session_id", "")).replace("-", "")
    return f"VL-{raw[:4].upper()}" if raw else "VL-0000"


def _as_float(value: Any) -> Optional[float]:
    """Convert a value to float, returning ``None`` when not numeric."""
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _is_flagged(item: Dict[str, Any]) -> bool:
    """Decide whether a per-model prediction is a positive (AI / tampered) call."""
    code = item.get("verdict_code")
    if code is not None:
        try:
            return int(code) != 0
        except (TypeError, ValueError):
            pass
    label = str(item.get("verdict_label", "")).lower()
    return not any(word in label for word in ("real", "authentic", "verified"))


def _clear_session_callback() -> None:
    """Clear the active upload session and reset stored analysis state."""
    existing_session = st.session_state.get("session_id")
    if existing_session:
        cleanup_session_directory(existing_session)
    st.session_state["clear_upload_request"] = f"uploaded_file_{existing_session}"
    st.session_state["session_id"] = str(uuid4())
    st.session_state.pop("analysis_result", None)
    st.session_state["theme_refresh_requested"] = True


def _select_model_callback(model_name: str) -> None:
    """Switch the active classification model and clear stale results."""
    st.session_state["selected_model"] = model_name
    st.session_state.pop("analysis_result", None)


def _render_inline_controls() -> tuple[str, bool]:
    """Render the backend controls used by the embedded theme bridge.

    Returns:
        Tuple of ``(selected_model, include_ela)``.
    """
    model_options = list(Config.APP_SUPPORTED_MODELS)
    default_index = (
        model_options.index(Config.ACTIVE_MODEL)
        if Config.ACTIVE_MODEL in model_options
        else 0
    )

    c1, c2, c3 = st.columns([3, 1.4, 1.4])
    with c1:
        selected_model = st.selectbox(
            "Classification Model",
            options=model_options,
            index=default_index,
            format_func=lambda key: Config.MODEL_DISPLAY_NAMES.get(key, key),
            key="selected_model",
        )
    with c2:
        st.markdown('<div style="height:1.7rem"></div>', unsafe_allow_html=True)
        include_ela = st.checkbox("Generate ELA", value=True)
    with c3:
        st.markdown('<div style="height:1.7rem"></div>', unsafe_allow_html=True)
        st.button("Clear Session", use_container_width=True, on_click=_clear_session_callback)

    return selected_model, include_ela


def _bytes_to_data_url(
    raw_bytes: bytes,
    ext: str = "png",
    max_side: int = 1280,
    as_png: bool = False,
) -> Optional[str]:
    """Encode raw image bytes as a base64 data URL, downscaled for preview."""
    if not raw_bytes:
        return None
    if Image is not None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                img.thumbnail((max_side, max_side))
                buffer = io.BytesIO()
                if as_png:
                    img.convert("RGB").save(buffer, format="PNG", optimize=True)
                    mime = "png"
                else:
                    img.convert("RGB").save(buffer, format="JPEG", quality=88)
                    mime = "jpeg"
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/{mime};base64,{encoded}"
        except (OSError, ValueError) as error:
            logger.debug("Preview downscale failed: %s", error)

    clean_ext = ext.lower().lstrip(".") or "png"
    mime = "jpeg" if clean_ext in ("jpg", "jpeg") else clean_ext
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def _to_data_url(
    image_path: Optional[str],
    max_side: int = 1280,
    as_png: bool = False,
) -> Optional[str]:
    """Encode a local image as a base64 data URL, downscaled for the embedded preview.

    Previews are capped at ``max_side`` pixels so a 16 MB upload does not turn into a
    20 MB+ HTML payload. Falls back to the raw bytes when Pillow cannot decode the file.
    """
    if not image_path:
        return None
    path = Path(image_path)
    if not path.is_file():
        return None
    return _bytes_to_data_url(
        path.read_bytes(),
        ext=path.suffix,
        max_side=max_side,
        as_png=as_png,
    )


def _build_theme_payload(result: Dict[str, Any]) -> Dict[str, Any]:
    """Map a real analysis result onto the fields the theme.html workbench renders."""
    meta = result.get("metadata_assessment") or {}
    verdict_code = int(result.get("verdict_code", 0))

    individual: Dict[str, Any] = {}
    for key, item in (result.get("individual_predictions") or {}).items():
        if key in ("vit", "cnn") and item:
            individual[key] = {
                "prob": _as_float(item.get("raw_probability")),
                "label": str(item.get("verdict_label", "Unknown")),
                "flagged": _is_flagged(item),
            }

    choice = str(result.get("model_choice") or "")
    if individual:
        mode = "both"
    elif choice == getattr(Config, "MANIPULATION_MODEL_NAME", None) or "cnn" in choice.lower():
        mode = "cnn"
    else:
        mode = "vit"
    if not individual:
        individual[mode] = {
            "prob": _as_float(result.get("raw_probability")),
            "label": str(result.get("verdict_label", "Unknown")),
            "flagged": verdict_code != 0,
        }

    return {
        "mode": mode,
        "session": _short_session_id(),
        "filename": str(result.get("original_filename") or "uploaded_image"),
        "verdict_label": str(result.get("verdict_label", "Unknown")),
        "flagged": verdict_code != 0,
        "confidence": _as_float(result.get("confidence")),
        "threshold": _as_float(result.get("classification_threshold")),
        "latency_ms": _as_float(result.get("latency_ms")),
        "model": str(result.get("model_display_name") or ""),
        "individual": individual,
        "dimensions": str(result.get("image_dimensions") or "unknown"),
        "colorspace": str(result.get("input_colorspace") or "unknown"),
        "c2pa_state": str(meta.get("c2pa_validation_state", "unknown")),
        "trusted_ai": bool(meta.get("has_trusted_ai_claim", False)),
        "clues": [str(c) for c in (meta.get("metadata_clues") or [])][:3],
        "ela_quality": int(getattr(Config, "ELA_QUALITY", 90)),
        "has_pdf": bool(result.get("pdf_bytes")),
        "orig_url": _to_data_url(result.get("original_image_path")),
        "ela_url": _to_data_url(result.get("ela_image_path"), as_png=True),
    }


# Runs inside the theme.html iframe, after theme.html's own script. It
#   1. mirrors the theme toggle onto the parent page (data-vl-theme),
#   2. swaps the demo specimens for the real result when one exists,
#   3. forwards theme.html uploads to the Streamlit uploader, and
#   4. routes the PDF / Clear Session buttons to their real Streamlit twins.
# theme.html workbench globals are reused where available; the theme toggle updates both pages.
_HYDRATE_JS = r"""
<script>
(function () {
  var DATA = __PAYLOAD__;
    var MODEL_OPTIONS = __MODEL_OPTIONS__;
  var $ = function (id) { return document.getElementById(id); };
  function listen(id, eventName, handler, options) {
    var element = $(id);
    if (element) element.addEventListener(eventName, handler, options);
    else console.error('VeritasLens is missing #' + id + '; its control is disabled.');
  }
  var esc = function (v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  };
  var parentDoc = null;
  try { parentDoc = window.parent.document; } catch (e) {}
    document.body.classList.add('vl-embedded');
    var hiddenControls = parentDoc && parentDoc.querySelector('.st-key-vl-hidden-controls');
    if (hiddenControls) hiddenControls.setAttribute('aria-hidden', 'true');

    function resizeEmbeddedPage() {
        if (!parentDoc) return;
        var frame = parentDoc.querySelector(
            'iframe[title="streamlit.components.v1.html"], iframe[title="st.iframe"]'
        );
        if (!frame) return;
        var height = Math.max(
            480,
            window.parent.innerHeight || parentDoc.documentElement.clientHeight || 900
        );
        frame.style.setProperty('height', height + 'px', 'important');
        var container = frame.closest('[data-testid="stElementContainer"]');
        if (container) container.style.height = height + 'px';
        var savedScroll = window.parent && window.parent.__vlScrollState;
        if (!savedScroll && window.parent && typeof window.parent.__vlScrollY === 'number') {
            savedScroll = { frameY: window.parent.__vlScrollY, parentY: 0 };
        }
        if (savedScroll) {
            window.parent.__vlScrollState = null;
            window.parent.__vlScrollY = null;
            window.parent.__vlScrollPreserveUntil = 0;
            var restorePosition = function () {
                window.scrollTo({ top: savedScroll.frameY || 0, behavior: 'auto' });
                window.parent.scrollTo({ top: savedScroll.parentY || 0, behavior: 'auto' });
            };
            requestAnimationFrame(restorePosition);
            setTimeout(restorePosition, 120);
        }
    }
    function rememberScroll(force) {
        if (window.parent) {
            if (!force && Date.now() < (window.parent.__vlScrollPreserveUntil || 0)) return;
            window.parent.__vlScrollState = {
                frameY: window.scrollY || document.documentElement.scrollTop || 0,
                parentY: window.parent.scrollY ||
                    (parentDoc && parentDoc.documentElement.scrollTop) || 0
            };
        }
    }
    function preserveScrollForRerun() {
        rememberScroll(true);
        if (window.parent) window.parent.__vlScrollPreserveUntil = Date.now() + 2000;
    }
    if (window.parent) window.parent.addEventListener('resize', resizeEmbeddedPage);
    window.addEventListener('scroll', rememberScroll, { passive: true });
    if (window.parent) window.parent.addEventListener('scroll', rememberScroll, { passive: true });
    window.addEventListener('load', resizeEmbeddedPage);
    requestAnimationFrame(function () {
        requestAnimationFrame(resizeEmbeddedPage);
    });

    /* ---- 0. anchor navigation in the embedded studio -------------------- */
    document.querySelectorAll('a[href^="#"]').forEach(function (link) {
        link.addEventListener('click', function (e) {
            var href = link.getAttribute('href');
            if (!href || href === '#') return;
            var target = document.querySelector(href);
            if (!target) return;
            e.preventDefault();
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    });

  /* ---- 1. theme bridge ------------------------------------------------ */
  function pushTheme(theme) {
    if (parentDoc) {
      parentDoc.documentElement.setAttribute('data-vl-theme', theme);
      try { parentDoc.defaultView.localStorage.setItem('veritaslens-theme', theme); }
      catch (error) { /* The visible iframe theme still works without persistent storage. */ }
    }
    refreshPlaceholders();
  }
  var savedTheme = 'light';
  try {
    savedTheme = parentDoc.defaultView.localStorage.getItem('veritaslens-theme') ||
      parentDoc.documentElement.getAttribute('data-vl-theme') || 'light';
  } catch (error) {
    savedTheme = parentDoc.documentElement.getAttribute('data-vl-theme') || 'light';
  }
  var origApplyTheme = window.applyTheme;
  window.applyTheme = function (theme) {
    if (typeof origApplyTheme === 'function') origApplyTheme(theme);
    pushTheme(theme);
  };
  window.applyTheme(savedTheme);

  /* ---- shared helpers ------------------------------------------------- */
  var showReal = !!DATA;
  var pendingPreview = MODEL_OPTIONS.pending_preview || null;
  var backendUploadReady = !!(pendingPreview || DATA);
  var imgOrig = null, imgEla = null, imgPending = null;
  if (typeof window.setUploadPreview === 'function') {
    if (pendingPreview && pendingPreview.orig_url) {
      window.setUploadPreview(pendingPreview.orig_url, pendingPreview.filename);
    } else if (DATA && DATA.orig_url) {
      window.setUploadPreview(DATA.orig_url, DATA.filename);
    } else {
      window.setUploadPreview(null, null);
    }
  }
  if (pendingPreview) {
    setUploadStatus('Uploaded: ' + pendingPreview.filename + ' · ready to analyze');
  } else if (DATA) {
    setUploadStatus('Analysis complete: ' + DATA.filename);
  } else {
    setUploadStatus('No image uploaded yet. Choose a JPEG or PNG to begin.');
  }
  if (pendingPreview && pendingPreview.orig_url) {
    imgPending = loadImg(pendingPreview.orig_url, function () {
      if (!showReal && !customImageObj) {
        paint('stageOriginalCanvas', imgPending);
        paint('compareOrigCanvas', imgPending);
      }
    });
  }
    if (MODEL_OPTIONS.error) {
      setUploadStatus(MODEL_OPTIONS.error);
    }

  function setText(id, text) { var el = $(id); if (el) el.textContent = text; }
  function setUploadStatus(text, isLoading) {
    var status = $('uploadStatus');
    if (!status) return;
    status.textContent = text;
    status.classList.toggle('is-loading', !!isLoading);
  }
  function setAnalyzeButtonLoading(isLoading) {
    var button = $('analyzeImageBtn');
    if (!button) return;
    var label = button.querySelector('.vl-button-label');
    var spinner = button.querySelector('.vl-button-spinner');
    button.disabled = !!isLoading;
    button.setAttribute('aria-busy', isLoading ? 'true' : 'false');
    if (isLoading) {
      if (!spinner) {
        spinner = document.createElement('span');
        spinner.className = 'vl-button-spinner';
        spinner.setAttribute('aria-hidden', 'true');
        button.insertBefore(spinner, label || button.firstChild);
      }
      if (label) label.textContent = 'Analyzing…';
    } else {
      if (spinner) spinner.remove();
      if (label) label.textContent = 'Analyze Image';
    }
  }
  function tone(el, kind) {
    el.style.backgroundColor = kind === 'bad' ? 'var(--bad-bg)' : kind === 'ok' ? 'var(--ok-bg)' : 'var(--tint)';
    el.style.color = kind === 'bad' ? 'var(--bad)' : kind === 'ok' ? 'var(--ok)' : 'var(--mut)';
  }
  function loadImg(url, done) {
    if (!url) return null;
    var im = new Image();
    im.onload = done;
    im.src = url;
    return im;
  }
  function paint(canvasId, im) {
    var c = $(canvasId);
    if (!c || !im || !im.complete || !im.naturalWidth) return;
    delete c.dataset.placeholderText;
    c.width = im.naturalWidth;
    c.height = im.naturalHeight;
    c.getContext('2d').drawImage(im, 0, 0);
  }
  function placeholder(canvasId, text) {
    var c = $(canvasId);
    if (!c) return;
    c.dataset.placeholderText = text;
    c.width = 720; c.height = 460;
    var ctx = c.getContext('2d');
    var isDark = document.documentElement.getAttribute('data-vl-theme') === 'dark';
    ctx.fillStyle = isDark ? '#0E0F12' : '#2B1822';
    ctx.fillRect(0, 0, 720, 460);
    ctx.fillStyle = '#9A9CA6';
    ctx.font = '600 18px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(text, 360, 236);
  }
  function refreshPlaceholders() {
    ['stageOriginalCanvas', 'compareOrigCanvas', 'stageElaCanvas', 'compareElaCanvas'].forEach(function (id) {
      var c = $(id);
      if (c && c.dataset.placeholderText) placeholder(id, c.dataset.placeholderText);
    });
  }
  function renderProvenance(rows) {
    $('provenanceGrid').innerHTML = rows.map(function (r) {
      var bg = r.tone === 'ok' ? 'var(--ok-bg)' : r.tone === 'bad' ? 'var(--bad-bg)' : 'var(--bg)';
      var fg = r.tone === 'ok' ? 'var(--ok)' : r.tone === 'bad' ? 'var(--bad)' : 'var(--ink)';
      return '<div style="background:' + bg + ';color:' + fg + ';border-color:var(--ln);" class="p-3 rounded-xl border">' +
        '<div class="text-[10px] uppercase opacity-75">' + esc(r.label) + '</div>' +
        '<div class="font-semibold mt-0.5">' + esc(r.val) + '</div></div>';
    }).join('');
  }
  function styleModeCards(mode) {
    document.querySelectorAll('.mode-card').forEach(function (b) {
      var on = b.dataset.mode === mode;
      b.classList.toggle('active', on);
      b.style.borderColor = on ? 'var(--pk)' : 'var(--ln)';
      b.style.background = on ? 'var(--tint-soft)' : 'var(--sf)';
    });
  }
    activeMode = MODEL_OPTIONS.selected_mode || activeMode;
    styleModeCards(activeMode);
  function clearSpecimenHighlight() {
    document.querySelectorAll('.specimen-btn').forEach(function (b) {
      b.classList.remove('active');
      b.style.borderColor = 'var(--ln)';
      b.style.background = 'var(--sf)';
    });
  }
  function setEla(disabled) {
    var q = $('elaQualityRange');
    if (!q) return;
    q.disabled = disabled;
    q.title = disabled ? 'ELA quality is fixed for the analysed image' : '';
  }

  /* ---- 2. real result -------------------------------------------------- */
  if (DATA) {
    imgOrig = loadImg(DATA.orig_url, function () { if (showReal) paintReal(); });
    imgEla = loadImg(DATA.ela_url, function () { if (showReal) paintReal(); });
  }

  function paintReal() {
    if (imgOrig && imgOrig.complete && imgOrig.naturalWidth) {
      paint('stageOriginalCanvas', imgOrig);
      paint('compareOrigCanvas', imgOrig);
    } else {
      placeholder('stageOriginalCanvas', 'Loading uploaded image...');
      placeholder('compareOrigCanvas', 'Loading uploaded image...');
    }
    if (imgEla && imgEla.complete && imgEla.naturalWidth) {
      paint('stageElaCanvas', imgEla);
      paint('compareElaCanvas', imgEla);
    } else {
      placeholder('stageElaCanvas', DATA && DATA.ela_url ? 'Loading ELA...' : 'ELA was not generated for this run');
      placeholder('compareElaCanvas', DATA && DATA.ela_url ? 'Loading ELA...' : 'ELA was not generated for this run');
    }
  }

  function applyReal() {
    setAnalyzeButtonLoading(false);
    var flagged = !!DATA.flagged;
    activeMode = DATA.mode;
    styleModeCards(DATA.mode);
    clearSpecimenHighlight();
    setEla(true);
    var q = $('elaQualityRange');
    if (q) q.value = DATA.ela_quality;
    setText('elaQualityReadout', 'q' + DATA.ela_quality);
    setText('reticleTag', 'ELA · q' + DATA.ela_quality + ' LENS');
    setText('sessionIdText', DATA.session);
    setText('stageSpecimenName', DATA.filename);
    setUploadStatus('Analysis complete: ' + DATA.filename);
    $('downloadPdfSummaryBtn').disabled = !DATA.has_pdf;
    paintReal();

    var conf = DATA.confidence;
    var gauge = $('confidenceGauge');
    gauge.style.setProperty('--p', (conf == null ? 100 : conf).toFixed(1));
    gauge.style.setProperty('--ring-color', flagged ? 'var(--bad)' : 'var(--ok)');
    setText('confidenceNumber', conf == null ? 'Verified' : conf.toFixed(1) + '%');
    var sub = $('confidenceSubLabel');
    sub.textContent = (flagged ? 'Above decision threshold' : 'Within authentic range') +
      (DATA.threshold != null ? ' · τ ' + DATA.threshold.toFixed(2) : '');
    sub.style.color = flagged ? 'var(--bad)' : 'var(--ok)';

    var chip = $('verdictStatusChip');
    chip.textContent = (flagged ? '● ' : '✓ ') + String(DATA.verdict_label).toUpperCase();
    tone(chip, flagged ? 'bad' : 'ok');
    setText('verdictLatencyChip', DATA.latency_ms == null ? 'Latency n/a' : 'Latency ' + Math.round(DATA.latency_ms) + ' ms');
    setText('verdictSummaryTitle', DATA.verdict_label + (DATA.model ? ' · ' + DATA.model : ''));

    ['vit', 'cnn'].forEach(function (k) {
      var card = $(k + 'ScoreCard');
      var item = DATA.individual[k];
      if (!item) { card.style.display = 'none'; return; }
      card.style.display = 'block';
      var pill = $(k + 'ScorePill');
      pill.textContent = item.label + (item.prob == null ? '' : ' · ' + item.prob.toFixed(3));
      tone(pill, item.flagged ? 'bad' : 'ok');
      var bar = $(k + 'ScoreBar');
      bar.style.width = (item.prob == null ? 0 : item.prob * 100).toFixed(1) + '%';
      bar.style.background = item.flagged ? 'var(--bad)' : 'var(--ok)';
    });

    var state = String(DATA.c2pa_state || 'unknown');
    var verified = /^(valid|verified)/i.test(state);
    var c2paKind = DATA.trusted_ai ? 'bad' : verified ? 'ok' : 'neutral';
    var pillC2pa = $('c2paPill');
    pillC2pa.textContent = DATA.trusted_ai ? 'AI claim found in metadata' : 'C2PA · ' + state;
    tone(pillC2pa, c2paKind);

    var rows = [
      { label: 'C2PA Content Credentials', val: state, tone: c2paKind },
      { label: 'Trusted AI Claim', val: DATA.trusted_ai ? 'Yes' : 'No', tone: DATA.trusted_ai ? 'bad' : 'neutral' },
      { label: 'Dimensions · Colorspace', val: DATA.dimensions + ' · ' + DATA.colorspace, tone: 'neutral' }
    ];
    if (DATA.clues.length) {
      DATA.clues.forEach(function (c) { rows.push({ label: 'Metadata clue', val: c, tone: 'bad' }); });
    } else {
      rows.push({ label: 'Metadata clues', val: 'No AI-generator clues detected', tone: 'ok' });
    }
    renderProvenance(rows);
  }

  /* A local upload that has not been analysed yet must not show invented scores. */
  function applyPending() {
    setEla(false);
    var hasPending = !!(customImageObj || pendingPreview);
    var pendingName = customImageMeta
      ? customImageMeta.filename
      : (pendingPreview ? pendingPreview.filename : 'No image selected');
    var chip = $('verdictStatusChip');
    chip.textContent = '◌ AWAITING ANALYSIS';
    tone(chip, 'neutral');
        $('downloadPdfSummaryBtn').disabled = true;
        $('downloadPdfSummaryBtn').title = 'Available after backend analysis';
    setText('verdictLatencyChip', 'Latency —');
        setText(
            'verdictSummaryTitle',
            hasPending
                ? 'Image preview ready. Run backend analysis to see verified results.'
                : 'Upload an image and run backend analysis to see results.'
        );
    setText('confidenceNumber', '—');
    $('confidenceGauge').style.setProperty('--p', '0');
        $('confidenceGauge').style.setProperty('--ring-color', 'var(--mut)');
    var sub = $('confidenceSubLabel');
    sub.textContent = 'Not analysed yet';
    sub.style.color = 'var(--mut)';
        setText('stageSpecimenName', pendingName);
        setText('reticleTag', 'ELA · pending analysis');
        if (imgPending && imgPending.complete && imgPending.naturalWidth && !customImageObj) {
            paint('stageOriginalCanvas', imgPending);
            paint('compareOrigCanvas', imgPending);
        } else if (!hasPending) {
            placeholder('stageOriginalCanvas', 'Upload an image to begin');
            placeholder('compareOrigCanvas', 'Upload an image to begin');
        }
        placeholder(
            'stageElaCanvas',
            hasPending ? 'Backend ELA pending analysis' : 'ELA appears after analysis'
        );
        placeholder(
            'compareElaCanvas',
            hasPending ? 'Backend ELA pending analysis' : 'ELA appears after analysis'
        );
    ['vit', 'cnn'].forEach(function (k) {
      var pill = $(k + 'ScorePill');
      pill.textContent = 'Pending';
      tone(pill, 'neutral');
      $(k + 'ScoreBar').style.width = '0%';
    });
    var c2 = $('c2paPill');
    c2.textContent = 'Pending analysis';
    tone(c2, 'neutral');
        renderProvenance([
            {
                label: 'Analysis state',
                val: hasPending ? 'Awaiting backend analysis' : 'No image analyzed',
                tone: 'neutral'
            }
        ]);
  }

  function applyRunning() {
    setEla(true);
    var analyzingName = pendingPreview
      ? pendingPreview.filename
      : (DATA ? DATA.filename : 'uploaded image');
    setAnalyzeButtonLoading(true);
    var chip = $('verdictStatusChip');
    chip.textContent = '◌ ANALYZING…';
    tone(chip, 'neutral');
    $('downloadPdfSummaryBtn').disabled = true;
    $('downloadPdfSummaryBtn').title = 'Available after backend analysis';
    setText('verdictLatencyChip', 'Processing');
    setText('verdictSummaryTitle', 'Running real-model analysis. Please wait…');
    setUploadStatus('Analyzing ' + analyzingName +
      ' with ' + (MODEL_OPTIONS[activeMode] || 'the selected model') + '…', true);
    setText('confidenceNumber', '—');
    $('confidenceGauge').style.setProperty('--p', '0');
    $('confidenceGauge').style.setProperty('--ring-color', 'var(--pk)');
    setText('confidenceSubLabel', 'Analyzing image');
    $('confidenceSubLabel').style.color = 'var(--pk)';
    ['vit', 'cnn'].forEach(function (k) {
      var pill = $(k + 'ScorePill');
      pill.textContent = 'Running';
      tone(pill, 'neutral');
      $(k + 'ScoreBar').style.width = '18%';
      $(k + 'ScoreBar').style.background = 'var(--pk)';
    });
    $('c2paPill').textContent = 'Inspecting provenance';
    tone($('c2paPill'), 'neutral');
    renderProvenance([
      { label: 'Analysis state', val: 'Image validation and model inference in progress', tone: 'neutral' }
    ]);
  }

  var origRefresh = refreshWorkbench;
  refreshWorkbench = function (withSkeleton) {
    if (MODEL_OPTIONS.running) {
      origRefresh(false);
      applyRunning();
    } else if (showReal && DATA) {
      applyReal();
    } else {
      origRefresh(withSkeleton);
      applyPending();
    }
  };

    refreshWorkbench(false);

  var lastServerRunId = '';
  var lastServerErrorRunId = '';
  function syncServerResult() {
    if (!parentDoc) return;
    var resultNode = parentDoc.getElementById('vl-analysis-result-data');
    if (resultNode) {
      var resultJson = resultNode.textContent || '';
      var resultRunId = resultNode.getAttribute('data-run-id') || resultJson;
      if (resultJson && resultRunId !== lastServerRunId) {
        lastServerRunId = resultRunId;
        try {
          DATA = JSON.parse(resultJson);
          showReal = true;
          pendingPreview = null;
          backendUploadReady = true;
          activeMode = DATA.mode || activeMode;
          imgOrig = loadImg(DATA.orig_url, function () { if (showReal) paintReal(); });
          imgEla = loadImg(DATA.ela_url, function () { if (showReal) paintReal(); });
          applyReal();
        } catch (error) {
          setUploadStatus('The analysis finished, but its result could not be displayed.');
          showToast('Analysis finished, but the result could not be displayed.');
          console.error('Could not apply analysis result:', error);
        }
      }
    }

    var errorNode = parentDoc.getElementById('vl-analysis-error-data');
    if (errorNode) {
      var errorJson = errorNode.textContent || '';
      var errorRunId = errorNode.getAttribute('data-run-id') || errorJson;
      if (errorJson && errorRunId !== lastServerErrorRunId) {
        lastServerErrorRunId = errorRunId;
        try {
          var message = JSON.parse(errorJson);
          setAnalyzeButtonLoading(false);
          setUploadStatus(message);
        } catch (error) {
          console.error('Could not read analysis error:', error);
        }
      }
    }
  }
  if (parentDoc && window.MutationObserver) {
    var resultObserver = new MutationObserver(syncServerResult);
    resultObserver.observe(parentDoc.body, {
      childList: true,
      characterData: true,
      attributes: true,
      attributeFilter: ['data-run-id'],
      subtree: true
    });
    syncServerResult();
  }

  function leaveReal() {
    showReal = false;
    setEla(false);
  }

  document.querySelectorAll('.specimen-btn').forEach(function (b) {
    b.addEventListener('click', function () {
      leaveReal();
      refreshWorkbench(false);
      if (DATA) showToast('Showing a sample specimen. Run Analyze Image for your own result.');
    });
  });
  document.querySelectorAll('.mode-card').forEach(function (b) {
    b.addEventListener('click', function () {
      activeMode = b.dataset.mode || 'both';
      styleModeCards(activeMode);
      if (showReal && DATA) {
        DATA.mode = activeMode;
      }
      refreshWorkbench(false);
    });
  });

  var hiddenSpecimens = $('specimenPresetGroup');
  if (hiddenSpecimens) hiddenSpecimens.hidden = true;

  /* ---- 3. uploads -> Streamlit uploader -------------------------------- */
  function uploaderInput() {
    if (!parentDoc) return null;
    return parentDoc.querySelector('[data-testid="stFileUploaderDropzone"] input[type="file"]') ||
      parentDoc.querySelector('input[type="file"]');
  }
  function forward(file) {
    var input = uploaderInput();
    if (!input) return false;
    try {
      preserveScrollForRerun();
      var dt = new window.parent.DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new window.parent.Event('input', { bubbles: true }));
      input.dispatchEvent(new window.parent.Event('change', { bubbles: true }));
      return true;
    } catch (e) { return false; }
  }
  function onUserFile(file) {
    if (!file) return;
    leaveReal();
    var ok = forward(file);
    backendUploadReady = ok;
    if (!ok) {
      setUploadStatus('Image preview loaded, but upload failed. Choose the image again.');
      setTimeout(function () {
        var retryOk = forward(file);
        backendUploadReady = retryOk;
        setUploadStatus(retryOk
          ? 'Uploaded: ' + file.name + ' · ready to analyze'
          : 'Upload failed. Choose the image again.');
        showToast(retryOk ? 'Image uploaded and ready to analyze.'
                         : 'Upload could not be forwarded. Please try again.');
      }, 200);
      return;
    }
    setUploadStatus('Uploaded: ' + file.name + ' · ready to analyze');
    setTimeout(function () {
      showToast('Image uploaded and ready to analyze.');
    }, 350);
    var anchor = parentDoc && parentDoc.getElementById('vl-studio');
    if (ok && anchor) anchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  listen('fileUploadInput', 'change', function (e) {
    onUserFile(e.target.files && e.target.files[0]);
  });
  listen('dropZoneLabel', 'dragover', function (e) {
    e.preventDefault();
  });
  listen('dropZoneLabel', 'drop', function (e) {
    e.preventDefault();
    e.stopPropagation();
    onUserFile(e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]);
  });

  /* ---- 4. buttons that have a real Streamlit twin ----------------------- */
  function parentButton(label) {
    if (!parentDoc) return null;
    var expected = String(label || '').replace(/\s+/g, ' ').trim();
    var btns = parentDoc.querySelectorAll('button, a[download]');
    for (var i = 0; i < btns.length; i++) {
      var actual = (btns[i].innerText || btns[i].textContent || '')
        .replace(/\s+/g, ' ').trim();
      if (actual === expected || actual.indexOf(expected) !== -1) return btns[i];
    }
    return null;
  }
  function parentButtonByKey(key) {
    if (!parentDoc) return null;
    var wrapper = parentDoc.querySelector('.st-key-' + key);
    return wrapper ? wrapper.querySelector('button') : null;
  }
  listen('downloadPdfSummaryBtn', 'click', function (e) {
    if (!(showReal && DATA && DATA.has_pdf)) return;
    var twin = parentButton('Download PDF Summary Report');
    if (twin) {
      e.stopImmediatePropagation();
      twin.click();
      showToast('Forensic PDF report downloading');
    }
  }, true);
  listen('clearSessionBtn', 'click', function (e) {
    backendUploadReady = false;
    var twin = parentButton('Clear Session');
    if (twin) {
      e.preventDefault();
      e.stopImmediatePropagation();
      preserveScrollForRerun();
      twin.click();
      setUploadStatus('Session cleared. Upload another image to begin.');
      showToast('Session and temporary files cleared.');
    }
  }, true);
  listen('analyzeNewImageBtn', 'click', function (e) {
    backendUploadReady = false;
    var uploadAnchor = $('dropZoneLabel') || $('fileUploadInput');
    var twin = parentButton('Clear Session');
    if (uploadAnchor && window.parent) {
      var uploadTop = uploadAnchor.getBoundingClientRect().top + window.scrollY - 120;
      window.parent.__vlScrollState = {
        frameY: Math.max(0, uploadTop),
        parentY: window.parent.scrollY || 0
      };
      window.parent.__vlScrollPreserveUntil = Date.now() + 2000;
    }
    if (twin) {
      e.stopImmediatePropagation();
      twin.click();
      return;
    }
    var fileInput = $('fileUploadInput');
    if (fileInput) fileInput.value = '';
    customImageObj = null;
    customImageMeta = null;
    refreshWorkbench(true);
    if (uploadAnchor) uploadAnchor.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  listen('analyzeImageBtn', 'click', function () {
    if (!backendUploadReady) {
      setUploadStatus('Upload a JPEG or PNG image before starting analysis.');
      showToast('Upload an image before analyzing.');
      return;
    }
    var modeButtonMap = {
      both: ['Analyze: both_models', 'analyze_both_models'],
      vit: ['Analyze: huggingface_vit', 'analyze_huggingface_vit'],
      cnn: ['Analyze: casia_cnn', 'analyze_casia_cnn']
    };
    var target = modeButtonMap[activeMode] || ['Analyze Image', 'analyze_selected'];
    var twin = parentButtonByKey(target[1]) || parentButton(target[0]) ||
      parentButtonByKey('analyze_selected') || parentButton('Analyze Image');
    if (!twin) {
      showToast('Analyzer is unavailable. Reload the page and try again.');
      return;
    }
    setUploadStatus('Analyzing ' +
      (pendingPreview ? pendingPreview.filename : (DATA ? DATA.filename : 'uploaded image')) +
      ' with ' + (MODEL_OPTIONS[activeMode] || activeMode.toUpperCase()) + '…');
    applyRunning();
    preserveScrollForRerun();
    twin.click();
  });
})();
</script>
"""


def _render_exact_theme_html(
    result: Optional[Dict[str, Any]] = None,
    selected_model: Optional[str] = None,
    pending_preview: Optional[Dict[str, Any]] = None,
) -> None:
    """Embed theme.html and bridge it to Streamlit.

    The bridge script is always injected so the theme toggle and upload forwarding
    work before any analysis has run. When ``result`` is given, the page shows the
    real verdict, scores, provenance and ELA instead of demo data.
    """
    html_content = _load_theme_html()
    if html_content is None:
        st.warning("theme.html not found in project root.")
        return

    payload = _build_theme_payload(result) if result else None
    # "</" is escaped so uploaded-file text can never close the <script> element.
    payload_json = json.dumps(payload).replace("</", "<\\/")
    supported_models = list(Config.APP_SUPPORTED_MODELS)
    if selected_model not in supported_models:
        selected_model = (
            Config.ACTIVE_MODEL if Config.ACTIVE_MODEL in supported_models else supported_models[0]
        )
    selected_mode = {
        Config.BOTH_MODELS_NAME: "both",
        Config.MANIPULATION_MODEL_NAME: "cnn",
        Config.HUGGINGFACE_MODEL_NAME: "vit",
    }[selected_model]
    model_options = {
        "both": Config.MODEL_DISPLAY_NAMES[Config.BOTH_MODELS_NAME],
        "vit": Config.MODEL_DISPLAY_NAMES[Config.HUGGINGFACE_MODEL_NAME],
        "cnn": Config.MODEL_DISPLAY_NAMES[Config.MANIPULATION_MODEL_NAME],
        "selected_mode": selected_mode,
        "running": bool(st.session_state.get("analysis_running", False)),
        "error": str(st.session_state.pop("analysis_error", "")),
        "pending_preview": pending_preview,
    }
    model_options_json = json.dumps(model_options).replace("</", "<\\/")
    script = _HYDRATE_JS.replace("__PAYLOAD__", payload_json).replace(
        "__MODEL_OPTIONS__", model_options_json
    )

    # theme.html contains a literal "</body>" inside a JS template string, so only
    # the *last* occurrence (the real closing tag) may be replaced.
    head, sep, tail = html_content.rpartition("</body>")
    html_content = f"{head}{script}{sep}{tail}" if sep else html_content + script

    st.iframe(html_content, height=900)


def _run_analyze(uploaded_file: Any, selected_model: str, include_ela: bool) -> None:
    """Run the pipeline for the current upload and store the result."""
    session_id = st.session_state["session_id"]
    st.session_state["analysis_run_id"] = uuid4().hex
    st.session_state["analysis_running"] = True
    st.session_state.pop("analysis_result", None)
    try:
        if uploaded_file is None:
            raise ValidationError("Please upload a JPEG or PNG image before analyzing.")
        initialize_app_resources(selected_model)
        result = run_analysis(
            uploaded_file=uploaded_file,
            model_choice=selected_model,
            session_id=session_id,
            include_ela=include_ela,
        )
        st.session_state["analysis_result"] = result
        st.toast(f"Verdict: {result['verdict_label']}", icon="🔎")
    except PayloadTooLargeError as error:
        st.session_state["analysis_error"] = f"File too large: {error}"
    except (ValidationError, CorruptImageError) as error:
        st.session_state["analysis_error"] = f"Invalid image upload: {error}"
    except ModelNotLoadedError as error:
        logger.error("Selected model is unavailable: %s", error)
        st.session_state["analysis_error"] = (
            "Model unavailable. Please check the model setup and try again."
        )
    except (ModelInferenceError, OSError) as error:
        st.session_state["analysis_error"] = f"Analysis failed: {error}"
    finally:
        st.session_state["analysis_running"] = False


def main() -> None:
    """Render the main Streamlit application."""
    st.set_page_config(
        page_title="VeritasLens — AI Origin & Image Manipulation Detection Studio",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid4())

    _inject_styles()
    _render_interactive_surface()


def _render_interactive_surface() -> None:
    """Render the persistent theme surface and isolated Streamlit controls."""
    query_model = st.query_params.get("model")
    query_model_map = {
        "both": Config.BOTH_MODELS_NAME,
        "vit": Config.HUGGINGFACE_MODEL_NAME,
        "cnn": Config.MANIPULATION_MODEL_NAME,
    }
    supported_models = list(Config.APP_SUPPORTED_MODELS)
    if (
        "selected_model" not in st.session_state
        and query_model in query_model_map
        and query_model_map[query_model] in supported_models
    ):
        st.session_state["selected_model"] = query_model_map[query_model]
    clear_upload_request = st.session_state.pop("clear_upload_request", None)
    if clear_upload_request:
        st.session_state.pop(clear_upload_request, None)

    default_model = (
        Config.ACTIVE_MODEL if Config.ACTIVE_MODEL in supported_models else supported_models[0]
    )
    if "selected_model" not in st.session_state:
        query_selection = query_model_map.get(query_model)
        st.session_state["selected_model"] = (
            query_selection if query_selection in supported_models else default_model
        )

    selected_model = st.session_state.get("selected_model", default_model)
    analysis_result = st.session_state.get("analysis_result")
    if analysis_result and analysis_result.get("model_choice") != selected_model:
        analysis_result = None
    upload_key = f"uploaded_file_{st.session_state['session_id']}"
    uploaded_file = st.session_state.get(upload_key)
    pending_preview: Optional[Dict[str, Any]] = None
    if uploaded_file is not None and analysis_result is None:
        pending_preview = {
            "filename": str(getattr(uploaded_file, "name", "uploaded_image")),
            "orig_url": _cached_preview_data_url(
                uploaded_file.getvalue(),
                Path(str(getattr(uploaded_file, "name", ""))).suffix,
            ),
        }

    _render_exact_theme_html(
        analysis_result,
        selected_model,
        pending_preview=pending_preview,
    )
    _render_hidden_controls_fragment()


@st.fragment
def _render_hidden_controls_fragment() -> None:
    """Handle Streamlit controls without replacing the theme during interaction."""
    supported_models = list(Config.APP_SUPPORTED_MODELS)
    with st.container(key="vl-hidden-controls"):
        selected_model, include_ela = _render_inline_controls()
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG — max 16 MB)",
            type=sorted(Config.ALLOWED_EXTENSIONS),
            accept_multiple_files=False,
            key=f"uploaded_file_{st.session_state['session_id']}",
        )
        analyze_mode: Optional[str] = None
        for model_name in supported_models:
            if st.button(
                f"Analyze: {model_name}",
                key=f"analyze_{model_name}",
                on_click=_select_model_callback,
                args=(model_name,),
            ):
                analyze_mode = model_name
        if st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True,
            key="analyze_selected",
        ):
            analyze_mode = selected_model

        if analyze_mode is not None:
            selected_model = analyze_mode

        if analyze_mode is not None:
            _run_analyze(uploaded_file, selected_model, include_ela)

        stored_result = st.session_state.get("analysis_result")
        if stored_result and stored_result.get("model_choice") == selected_model:
            if stored_result.get("pdf_bytes"):
                st.download_button(
                    label="Download PDF Summary Report",
                    data=stored_result["pdf_bytes"],
                    file_name=f"forensic_report_{str(stored_result.get('session_id', ''))[:8]}.pdf",
                    mime="application/pdf",
                    key=f"download_pdf_{stored_result.get('session_id', 'report')}",
                )
            result_json = json.dumps(
                _build_theme_payload(stored_result), separators=(",", ":")
            ).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            st.markdown(
                f'<div id="vl-analysis-result-data" '
                f'data-run-id="{st.session_state.get("analysis_run_id", "")}">'
                f'{result_json}</div>',
                unsafe_allow_html=True,
            )

        analysis_error = st.session_state.pop("analysis_error", "")
        if analysis_error:
            error_json = json.dumps(analysis_error).replace("<", "\\u003c")
            st.markdown(
                f'<div id="vl-analysis-error-data" '
                f'data-run-id="{st.session_state.get("analysis_run_id", "")}">'
                f'{error_json}</div>',
                unsafe_allow_html=True,
            )

    if st.session_state.pop("theme_refresh_requested", False):
        st.rerun()


if __name__ == "__main__":
    main()
