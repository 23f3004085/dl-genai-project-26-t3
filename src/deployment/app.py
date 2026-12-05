import base64
import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any

import spaces
import gradio as gr

from deployment.config import CLASS_NAMES, HubSettings
from deployment.inference import InferenceError, Model3Predictor
from deployment.model_loader import load_model
from deployment.postprocessing import validate_postprocessing_params


logger = logging.getLogger("deployment")
logging.basicConfig(level=logging.INFO)

POSTPROCESSING_PATH = Path(__file__).with_name("postprocessing.json")
HERO_TEXTURE_PATH = Path(__file__).with_name("assets") / "steel-texture.jpg"
_PREDICTOR: Model3Predictor | None = None


def _load_postprocessing_params() -> dict[str, Any]:
    try:
        with POSTPROCESSING_PATH.open(encoding="utf-8") as file:
            data = json.load(file)
        params = data["params"]
        validate_postprocessing_params(params)
        return params
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        logger.exception("Invalid Model3 post-processing configuration.")
        raise RuntimeError("The Model3 post-processing configuration is invalid.") from error


def _prepare_downloads(result: dict[str, Any]) -> tuple[str, str, str, list[str]]:
    output_dir = Path(tempfile.gettempdir()) / "industrial-defect-detection" / uuid.uuid4().hex
    output_dir.mkdir(parents=True, exist_ok=False)

    import cv2

    def save_image(filename: str, image: Any) -> str:
        path = output_dir / filename
        image_to_write = (
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if image.ndim == 3 and image.shape[2] == 3
            else image
        )
        if not cv2.imwrite(str(path), image_to_write):
            raise OSError(f"Could not write result file {filename}.")
        return str(path)

    combined_path = save_image("combined_mask.png", result["combined_mask"])
    overlay_path = save_image("overlay.png", result["overlay"])
    class_paths = [
        save_image(f"{class_name}_mask.png", mask)
        for class_name, mask in zip(CLASS_NAMES, result["class_masks"])
    ]
    summary_path = output_dir / "prediction_summary.json"
    summary_path.write_text(json.dumps(result["summary"], indent=2), encoding="utf-8")
    return combined_path, overlay_path, str(summary_path), class_paths


def _format_class_label(class_name: str) -> str:
    return class_name.replace("_", " ").title()


def _build_file_pill(image_path: str | None) -> str:
    if not image_path:
        return ""
    path = Path(image_path)
    image_size = path.stat().st_size if path.exists() else 0
    return (
        f'<div class="file-pill"><span class="file-icon">▧</span>'
        f'<span><strong>{path.name}</strong><small>{image_size / 1024:.1f} KB · Ready</small></span>'
        f'<span class="file-check">✓</span></div>'
    )


def _build_metric_cards(
    *,
    detected_text: str = "—",
    pixels_text: str = "—",
    timing_text: str = "—",
    status_text: str = "Awaiting inspection",
    status_style: str = "awaiting",
    status_icon: str = "ⓘ",
) -> tuple[str, str, str, str]:
    detected_card = (
        '<div class="metric-card"><span class="metric-icon">▦</span>'
        '<span><small>Detected classes</small>'
        f'<strong>{detected_text}</strong></span></div>'
    )
    pixels_card = (
        '<div class="metric-card"><span class="metric-icon">▧</span>'
        '<span><small>Defect pixels</small>'
        f'<strong>{pixels_text}</strong></span></div>'
    )
    timing_card = (
        '<div class="metric-card"><span class="metric-icon">◷</span>'
        '<span><small>Inference time</small>'
        f'<strong>{timing_text}</strong></span></div>'
    )
    status_card = (
        f'<div class="metric-card metric-status-card {status_style}">'
        f'<span class="metric-icon status-icon">{status_icon}</span>'
        '<span><small>Overall status</small>'
        f'<strong>{status_text}</strong></span></div>'
    )
    return detected_card, pixels_card, timing_card, status_card


def _initial_summary_rows(params: dict[str, Any]) -> list[list[Any]]:
    return [
        [
            _format_class_label(class_name),
            0,
            0.0,
            "Pending",
            params[class_name]["tau"],
        ]
        for class_name in CLASS_NAMES
    ]


@spaces.GPU
def _callback(image_path: str | None) -> tuple[Any, ...]:
    if not image_path:
        raise gr.Error("Upload an industrial surface image before running inspection.")
    predictor = _PREDICTOR
    if predictor is None:
        raise gr.Error("The inspection model has not been initialized.")
    try:
        result = predictor.predict(image_path)
        combined_path, overlay_path, summary_path, class_paths = _prepare_downloads(result)
    except (InferenceError, ValueError, OSError) as error:
        logger.warning("Inspection request was rejected or failed: %s", error)
        raise gr.Error(str(error)) from error
    except Exception as error:
        logger.exception("Unexpected error while preparing inspection results.")
        raise gr.Error("Inspection failed. Check the application logs for details.") from error

    rows = [
        [
            _format_class_label(item["class"]),
            int(item["pixels"]),
            round(float(item["area_percentage"]), 3),
            "Detected" if item["detected"] else "Not detected",
            item["probability_threshold"],
        ]
        for item in result["summary"]["classes"]
    ]
    detected = ", ".join(
        _format_class_label(item["class"])
        for item in result["summary"]["classes"]
        if item["detected"]
    )
    status = detected or "No defects detected above configured thresholds"
    detected_count = sum(1 for item in result["summary"]["classes"] if item["detected"])
    total_pixels = sum(int(item["pixels"]) for item in result["summary"]["classes"])
    mask_updates = [
        gr.update(value=mask, visible=item["detected"])
        for mask, item in zip(result["class_masks"], result["summary"]["classes"])
    ]
    if detected_count == 0:
        masks_empty_update = gr.update(
            value=(
                '<div class="masks-empty-state clear">'
                '<span class="masks-empty-icon">✓</span>'
                '<div><strong>No defects detected</strong>'
                '<span>All four defect classes are clear above configured thresholds.</span></div>'
                '</div>'
            ),
            visible=True,
        )
    else:
        masks_empty_update = gr.update(visible=False)
    image_info = _build_file_pill(image_path)
    status_style = "detected" if detected_count else "clear"
    status_icon = "⚠" if detected_count else "✓"
    detected_card, pixels_card, timing_card, status_card = _build_metric_cards(
        detected_text=f"{detected_count} of {len(CLASS_NAMES)}",
        pixels_text=f"{total_pixels:,}",
        timing_text=f'{result["summary"]["inference_time_ms"]:.2f} ms',
        status_text=result["summary"]["detection_status"],
        status_style=status_style,
        status_icon=status_icon,
    )
    return (
        result["original_rgb"],
        result["overlay"],
        result["combined_mask"],
        *mask_updates,
        masks_empty_update,
        rows,
        status,
        timing_card,
        combined_path,
        overlay_path,
        class_paths,
        summary_path,
        detected_card,
        pixels_card,
        status_card,
        image_info,
    )


def build_demo() -> gr.Blocks:
    global _PREDICTOR
    hero_texture = base64.b64encode(HERO_TEXTURE_PATH.read_bytes()).decode("ascii")
    hero_texture_url = f"data:image/jpeg;base64,{hero_texture}"
    settings = HubSettings.from_environment()
    model, device = load_model(settings)
    params = _load_postprocessing_params()
    _PREDICTOR = Model3Predictor(
        params=params,
        model=model,
        device=device,
    )

    with gr.Blocks(
        title="Industrial Quality Inspection Dashboard",
        theme=gr.themes.Soft(
            primary_hue="orange",
            secondary_hue="orange",
            neutral_hue="slate",
        ).set(
            body_background_fill="#fffaf5",
            body_background_fill_dark="#fffaf5",
            body_text_color="#2b2520",
            body_text_color_dark="#2b2520",
            body_text_color_subdued="#766e66",
            body_text_color_subdued_dark="#766e66",
            background_fill_primary="#fffaf5",
            background_fill_primary_dark="#fffaf5",
            background_fill_secondary="#ffffff",
            background_fill_secondary_dark="#ffffff",
            block_background_fill="#ffffff",
            block_background_fill_dark="#ffffff",
            block_border_color="#eadfd4",
            block_border_color_dark="#eadfd4",
            block_label_background_fill="#f8fafc",
            block_label_background_fill_dark="#f8fafc",
            block_label_text_color="#2b2520",
            block_label_text_color_dark="#2b2520",
            block_title_background_fill="#f8fafc",
            block_title_background_fill_dark="#f8fafc",
            block_title_text_color="#2b2520",
            block_title_text_color_dark="#2b2520",
            input_background_fill="#ffffff",
            input_background_fill_dark="#ffffff",
            input_border_color="#e4d7c8",
            input_border_color_dark="#e4d7c8",
            input_placeholder_color="#8a8178",
            input_placeholder_color_dark="#8a8178",
            button_primary_background_fill="#c2410c",
            button_primary_background_fill_dark="#c2410c",
            button_primary_background_fill_hover="#9a3412",
            button_primary_background_fill_hover_dark="#9a3412",
            button_primary_text_color="#ffffff",
            button_primary_text_color_dark="#ffffff",
            button_secondary_background_fill="#ffffff",
            button_secondary_background_fill_dark="#ffffff",
            button_secondary_background_fill_hover="#fff5ec",
            button_secondary_background_fill_hover_dark="#fff5ec",
            button_secondary_border_color="#e4d7c8",
            button_secondary_border_color_dark="#e4d7c8",
            button_secondary_text_color="#5f554b",
            button_secondary_text_color_dark="#5f554b",
            table_border_color="#eadfd4",
            table_border_color_dark="#eadfd4",
            table_even_background_fill="#ffffff",
            table_even_background_fill_dark="#ffffff",
            table_odd_background_fill="#f7f9fa",
            table_odd_background_fill_dark="#f7f9fa",
            table_text_color="#2b2520",
            table_text_color_dark="#2b2520",
        ),
        css=(
            """
        :root { color-scheme:light; --ink:#2b2520; --muted:#766e66; --steel:#c2410c; --teal:#ea580c; --line:#eadfd4; --page:#fffaf5; }
        body, .gradio-container { background:var(--page)!important;color:var(--ink)!important;color-scheme:light!important;font-family:Inter,"Segoe UI",Roboto,Arial,sans-serif!important; }
        .gradio-container { max-width:1440px!important;padding:18px 24px 44px!important;font-size:14px!important;line-height:1.5!important;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility; }
        .gradio-container, .gradio-container * { color-scheme:light;box-sizing:border-box; }
        .gradio-container h1, .gradio-container h2, .gradio-container h3,
        .gradio-container label, .gradio-container p, .gradio-container .prose,
        .gradio-container th, .gradio-container td { color:var(--ink); }
        .gradio-container .prose, .gradio-container .block-info { color:var(--muted)!important; }
        footer { display:none!important; }
        .site-header { display:flex;align-items:center;justify-content:space-between;gap:20px;margin:0 0 18px;padding:15px 20px;background:#fff;border:1px solid var(--line);border-radius:14px;box-shadow:0 3px 14px rgba(92,61,38,.05); }
        .brand-lockup { display:flex;align-items:center;gap:13px;min-width:0; }
        .brand-symbol { display:grid;place-items:center;width:44px;height:44px;flex:none;border:1px solid #f2d2bd;border-radius:12px;background:#fff1e6;color:var(--steel); }
        .brand-symbol svg { width:25px;height:25px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round; }
        .brand-name { margin:0;font-size:15px;font-weight:800;letter-spacing:-.01em;color:var(--ink)!important; }
        .brand-subtitle { margin:3px 0 0;font-size:12px;line-height:1.3;color:var(--muted)!important; }
        .ready-chip { display:flex;align-items:center;gap:8px;padding:7px 11px;border:1px solid #d4e9e3;border-radius:999px;background:#f0f8f5;color:#2a725c!important;font-size:11px;font-weight:750;letter-spacing:.05em;text-transform:uppercase;white-space:nowrap; }
        .ready-chip:before { content:"";width:7px;height:7px;border-radius:50%;background:#289b77; }
        .hero-banner { position:relative;overflow:hidden;min-height:210px;margin:0 0 20px;padding:30px 34px;border:1px solid #eadfd4;border-left:5px solid #ea580c;border-radius:16px;background-color:#fff!important;background-image:linear-gradient(90deg,rgba(255,255,255,.98) 0%,rgba(255,255,255,.94) 55%,rgba(255,247,237,.74) 100%),url("__STEEL_TEXTURE__");background-position:center;background-size:cover; }
        .hero-copy { position:relative;z-index:1;max-width:660px; }
        .hero-kicker { display:inline-flex;align-items:center;gap:8px;margin:0 0 13px;color:var(--steel)!important;font-size:11px;font-weight:800;letter-spacing:.12em;text-transform:uppercase; }
        .hero-kicker:before { content:"";width:20px;height:2px;background:var(--teal); }
        .hero-title { margin:0;color:#2b2520!important;font-size:clamp(30px,3.3vw,42px);font-weight:800;letter-spacing:-.035em;line-height:1.06; }
        .hero-lede { max-width:570px;margin:12px 0 0;color:#686058!important;font-size:15.5px;line-height:1.55; }
        .hero-tags { display:flex;flex-wrap:wrap;gap:8px;margin-top:19px; }
        .hero-tag { padding:6px 10px;border:1px solid rgba(194,65,12,.16);border-radius:999px;background:rgba(255,247,237,.92);color:#9a3412!important;font-size:11px;font-weight:700; }
        .surface-panel { min-width:0;padding:20px;background:#fff!important;border:1px solid var(--line)!important;border-radius:14px!important;box-shadow:0 4px 16px rgba(92,61,38,.055)!important; }
        .workspace-grid { display:grid!important;grid-template-columns:minmax(285px,.78fr) minmax(0,1.8fr)!important;gap:18px!important;align-items:start!important; }
        .workspace-grid > * { width:100%!important;min-width:0!important;flex:initial!important; }
        .panel-heading { display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin:0 0 17px; }
        .panel-heading-main { display:flex;align-items:flex-start;gap:11px;min-width:0; }
        .step-index { display:grid;place-items:center;width:27px;height:27px;flex:none;border-radius:9px;background:#fff1e6;color:var(--steel)!important;font-size:11px;font-weight:800; }
        .panel-heading h2 { margin:1px 0 0;color:var(--ink)!important;font-size:16px;font-weight:800;letter-spacing:-.015em;line-height:1.25; }
        .panel-heading p { margin:5px 0 0;color:var(--muted)!important;font-size:12.5px;line-height:1.45; }
        .native-size { padding:6px 9px;border:1px solid #f0d1bd;border-radius:8px;background:#fff7f0;color:#9a3412!important;font-size:10.5px;font-weight:750;white-space:nowrap; }
        #image-upload { margin:0 0 13px!important;color:var(--ink)!important; }
        #image-upload.block { min-height:140px!important;border:1.5px dashed #dfb99a!important;border-radius:12px!important;background:#fffaf6!important;box-shadow:none!important; }
        #image-upload label { background:#fffaf6!important;color:#6b5545!important;border:0!important;box-shadow:none!important;font-size:12.5px!important;font-weight:750!important; }
        #image-upload button { color:#3e5b6e!important;background:transparent!important;border:0!important;font-weight:650!important; }
        #image-upload > button { height:140px!important;min-height:140px!important;max-height:140px!important;box-sizing:border-box!important; }
        #image-upload > button:hover { background:#fff3e8!important; }
        #image-upload .icon-wrap, #image-upload svg { color:var(--steel)!important;stroke:var(--steel)!important; }
        #image-upload .or { color:#7a8d9b!important; }
        #image-upload input[type=file] { display:none; }
        .action-row { display:grid!important;grid-template-columns:minmax(0,1.45fr) minmax(90px,.8fr)!important;gap:10px!important;margin:0 0 13px!important; }
        .action-row > * { width:100%!important;min-width:0!important;flex:initial!important; }
        .inspect-button { min-height:46px!important;padding:0 16px!important;border:1px solid #c2410c!important;border-radius:9px!important;background:#c2410c!important;color:#fff!important;font-size:14px!important;font-weight:800!important;letter-spacing:.01em;white-space:nowrap!important;box-shadow:0 4px 10px rgba(194,65,12,.16)!important; }
        .inspect-button:hover { background:#9a3412!important;transform:translateY(-1px); }
        .inspect-button, .reset-button { transition:background .16s ease,transform .16s ease,box-shadow .16s ease!important; }
        .reset-button { min-height:46px!important;border:1px solid #e4d7c8!important;border-radius:9px!important;background:#fff!important;color:#5f554b!important;font-weight:750!important; }
        .reset-button:hover { background:#fff5ec!important; }
        .upload-guidance { margin:0!important;padding:12px 13px;border:1px solid #f1dfd0;border-radius:9px;background:#fffaf5!important;color:#766e66!important;font-size:11.5px!important;line-height:1.65!important; }
        .upload-guidance strong { color:#5a4b3f!important; }
        .file-pill { display:flex;align-items:center;gap:10px;margin:0 0 13px;padding:9px 11px;min-height:54px;border:1px solid var(--line);border-radius:10px;background:#fff;color:var(--ink); }
        .file-pill strong,.file-pill small { display:block }.file-pill strong { overflow:hidden;color:var(--ink);font-size:12px;text-overflow:ellipsis;white-space:nowrap; }.file-pill small { margin-top:3px;color:var(--muted);font-size:10px; }
        .file-icon { display:grid;place-items:center;width:30px;height:30px;flex:none;border-radius:8px;background:#edf4f7;color:var(--steel);font-size:15px; }
        .file-check { margin-left:auto;color:var(--teal);font-weight:800; }
        .compare-grid { display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:12px!important;align-items:stretch!important; }
        .compare-grid > * { width:100%!important;min-width:0!important;flex:initial!important; }
        .compare-grid .block { border:1px solid #eadfd4!important;border-radius:11px!important;background:#fffdfb!important;overflow:hidden; }
        .compare-grid label { color:#5f554b!important;background:#fffdfb!important;font-size:12.5px!important;font-weight:750!important; }
        #preview-original .empty, #preview-overlay .empty, #combined-mask .empty { height:118px!important;min-height:118px!important;background:#f7f9fa!important;border:1px dashed #d5e0e7;border-radius:8px;margin:8px; }
        #preview-original img, #preview-overlay img, #combined-mask img { width:100%!important;max-height:180px!important;aspect-ratio:800/128;object-fit:contain!important;background:#f7f9fa; }
        .class-legend { display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin:13px 0 0;color:#5f554b!important;font-size:12px;font-weight:650; }
        .class-legend span { display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border:1px solid #eadfd4;border-radius:999px;background:#fffaf5; }
        .class-legend i { width:9px;height:9px;border-radius:50%;flex:none; }
        .legend-a { background:#ff3c3c; }.legend-b { background:#3cdc3c; }
        .legend-c { background:#3c78ff; }.legend-d { background:#e5ad00; }
        .secondary-output { margin-top:12px!important;border:1px solid var(--line)!important;border-radius:10px!important;background:#fbfcfd!important; }
        .secondary-output summary { color:#42596b!important;font-size:12px!important;font-weight:750!important; }
        .section-heading { display:flex;align-items:flex-start;gap:11px;margin:30px 0 14px;padding:0 2px; }
        .section-heading h2 { margin:1px 0 0;color:var(--ink)!important;font-size:17px;font-weight:800;letter-spacing:-.015em; }
        .section-heading p { margin:4px 0 0;color:var(--muted)!important;font-size:12.5px;line-height:1.45; }
        .metrics-grid, .downloads-grid { display:grid!important;grid-template-columns:repeat(4,minmax(0,1fr))!important;gap:13px!important;align-items:stretch!important; }
        .masks-grid { display:grid!important;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr))!important;gap:14px!important;align-items:stretch!important; }
        .masks-grid > *, .metrics-grid > *, .downloads-grid > * { width:100%!important;max-width:none!important;min-width:0!important;flex:initial!important;justify-self:stretch!important; }
        .mask-card { padding:14px!important;border:1px solid var(--line)!important;border-radius:11px!important;background:#fff!important; }
        .mask-card label { color:#344f62!important;font-size:12px!important;font-weight:750!important; }
        .mask-card .empty { height:96px!important;min-height:96px!important;background:#f7f9fa!important; }
        .mask-card img { width:100%!important;max-height:180px!important;aspect-ratio:800/128;object-fit:contain!important;background:#0b0f14;border-radius:6px; }
        .masks-empty-state { display:flex;align-items:center;gap:12px;padding:16px 18px;border:1px dashed #cbd8e0;border-radius:12px;background:#fff;color:var(--ink); }
        .masks-empty-state.clear { border-style:solid;border-color:#cde7dc;background:#f6fbf8; }
        .masks-empty-icon { display:grid;place-items:center;width:32px;height:32px;flex:none;border-radius:9px;background:#eef3f6;color:var(--steel);font-size:15px;font-weight:700; }
        .masks-empty-state.clear .masks-empty-icon { background:#e2f3eb;color:#247858; }
        .masks-empty-state strong { display:block;font-size:13px;color:var(--ink); }
        .masks-empty-state.clear strong { color:#247858; }
        .masks-empty-state span { display:block;margin-top:2px;font-size:12px;color:var(--muted); }
        .metric-card { display:flex!important;align-items:center;gap:11px;min-height:76px;padding:13px;border:1px solid var(--line);border-radius:11px;background:#fff; }
        .metric-icon { display:grid;place-items:center;width:33px;height:33px;flex:none;border-radius:9px;background:#fff1e6;color:var(--steel)!important;font-size:17px; }
        .metric-card small { display:block;margin-bottom:3px;color:var(--muted)!important;font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:.035em; }
        .metric-card strong { color:#3d332b!important;font-size:16px;line-height:1.3;overflow-wrap:anywhere; }
        .metric-status-card.awaiting .status-icon { background:#eef3f6;color:#546c7d!important; }
        .metric-status-card.awaiting strong { color:#395264!important;font-size:13px; }
        .metric-status-card.clear { border-color:#cde7dc;background:#f6fbf8; }
        .metric-status-card.clear .status-icon { background:#e2f3eb;color:#247858!important; }
        .metric-status-card.clear strong { color:#247858!important;font-size:13px; }
        .metric-status-card.detected { border-color:#f0dec2;background:#fffbf4; }
        .metric-status-card.detected .status-icon { background:#fdf0db;color:#a95a00!important; }
        .metric-status-card.detected strong { color:#a95a00!important;font-size:13px; }
        .summary-card { margin-top:13px!important;padding:12px!important;border:1px solid var(--line)!important;border-radius:12px!important;background:#fff!important; }
        .summary-card table { width:100%;border-collapse:separate!important;border-spacing:0!important;background:#fff!important;color:var(--ink)!important;font-size:12.5px!important; }
        .summary-card th { background:#fff7f0!important;color:#5f554b!important;font-weight:800!important; }
        .summary-card td { background:#fff!important;color:#3d332b!important; }
        .summary-card td, .summary-card th { border:1px solid #eadfd4!important;padding:10px 12px!important;text-align:left!important; }
        .prediction-note { margin:10px 2px 0;color:#6b7f8e!important;font-size:11px;line-height:1.5; }
        .download-card { padding:11px!important;border:1px solid var(--line)!important;border-radius:11px!important;background:#fff!important; }
        .download-card label { color:#5f554b!important;background:#fffaf5!important;font-size:11.5px!important;font-weight:750!important; }
        .download-card .block { background:#fff!important;color:var(--ink)!important; }
        .download-card .empty { min-height:42px!important; }
        .download-card a, .download-card button { min-height:38px!important;border:1px solid #eadfd4!important;border-radius:8px!important;background:#fff!important;color:#5f554b!important;font-size:11px!important;font-weight:700!important; }
        .download-card a:hover, .download-card button:hover { background:#fff5ec!important; }
        .gradio-container button:focus-visible, .gradio-container a:focus-visible, .gradio-container input:focus-visible { outline:3px solid rgba(234,88,12,.24)!important;outline-offset:2px; }
        @media(max-width:980px) {
          .workspace-grid { grid-template-columns:minmax(0,1fr)!important; }
          .compare-grid { grid-template-columns:repeat(2,minmax(0,1fr))!important; }
          .metrics-grid, .downloads-grid { grid-template-columns:repeat(2,minmax(0,1fr))!important; }
        }
        @media(max-width:560px) {
          .gradio-container { padding:12px 12px 30px!important; }
          .site-header { padding:12px 13px;gap:10px; }
          .brand-symbol { width:38px;height:38px; }
          .brand-name { font-size:13px;white-space:nowrap; }.brand-subtitle { font-size:10px;white-space:nowrap; }
          .ready-chip { display:none; }
          .hero-banner { min-height:200px;padding:24px 20px;background-image:linear-gradient(90deg,rgba(247,249,250,.96),rgba(247,249,250,.82)),url("__STEEL_TEXTURE__"); }
          .hero-title { font-size:29px; }.hero-lede { font-size:13px; }
          .surface-panel { padding:15px!important; }
          .panel-heading { flex-wrap:wrap; }.native-size { margin-left:38px; }
          .compare-grid { grid-template-columns:minmax(0,1fr)!important; }
          .metrics-grid, .downloads-grid { grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:9px!important; }
          .action-row { grid-template-columns:minmax(0,1.4fr) minmax(80px,.8fr)!important; }
        }
        @media(max-width:380px) {
          .ready-chip { display:none; }
          .metrics-grid, .downloads-grid { grid-template-columns:minmax(0,1fr)!important; }
          .hero-tags { gap:6px; }.hero-tag { font-size:10px; }
        }
        """
            .replace("__STEEL_TEXTURE__", hero_texture_url)
        ),
    ) as demo:
        gr.HTML(
            """
            <header class="site-header">
              <div class="brand-lockup">
                <span class="brand-symbol" aria-hidden="true">
                  <svg viewBox="0 0 24 24">
                    <path d="M3.5 20V10.5L9 13.7V9.5l5 3V5h6.5v15z"></path>
                    <path d="M7 17h1.5m3 0H13m3.2 0h1.5"></path>
                    <circle cx="17.75" cy="8" r="1"></circle>
                  </svg>
                </span>
                <div>
                  <p class="brand-name">Industrial Defect Detection</p>
                  <p class="brand-subtitle">Model 3 · Steel Surface Quality Control</p>
                </div>
              </div>
              <span class="ready-chip">Model ready</span>
            </header>
            <section class="hero-banner">
              <div class="hero-copy">
                <p class="hero-kicker">Industrial quality control</p>
                <h1 class="hero-title">AI-Powered Surface Inspection</h1>
                <p class="hero-lede">Detect and analyze industrial surface defects using deep learning.</p>
                <div class="hero-tags">
                  <span class="hero-tag">Model 3 · FPN (EfficientNet-B3)</span>
                  <span class="hero-tag">4 defect classes (A–D)</span>
                  <span class="hero-tag">128 × 800 px native</span>
                </div>
              </div>
            </section>
            """
        )
        with gr.Row(elem_classes="workspace-grid"):
            with gr.Column(elem_classes="surface-panel upload-panel"):
                gr.HTML(
                    '<div class="panel-heading"><div class="panel-heading-main">'
                    '<span class="step-index">01</span><div><h2>Upload a surface image</h2>'
                    '<p>Choose an inspection image to begin.</p></div></div></div>'
                )
                image_upload = gr.File(
                    label="Surface image",
                    file_types=[".png", ".jpg", ".jpeg"],
                    type="filepath",
                    elem_id="image-upload",
                )
                image_info = gr.HTML()
                with gr.Row(elem_classes="action-row"):
                    inspect_button = gr.Button(
                        "Inspect Image",
                        variant="primary",
                        elem_classes="inspect-button",
                    )
                    clear_button = gr.Button(
                        "Reset",
                        variant="secondary",
                        elem_classes="reset-button",
                    )
                gr.Markdown(
                    "**Image requirements**  \n"
                    "Drag and drop or browse. PNG, JPG, or JPEG · maximum 15 MB. "
                    "Required size: **128 px high × 800 px wide**. Images are not resized.",
                    elem_classes="upload-guidance",
                )
            with gr.Column(elem_classes="surface-panel preview-panel"):
                gr.HTML(
                    '<div class="panel-heading"><div class="panel-heading-main">'
                    '<span class="step-index">02</span><div><h2>Original vs. prediction</h2>'
                    '<p>Compare the uploaded surface with the model segmentation overlay.</p>'
                    '</div></div><span class="native-size">Preview · native proportions</span></div>'
                )
                with gr.Row(elem_classes="compare-grid"):
                    original_view = gr.Image(
                        label="Original image",
                        interactive=False,
                        elem_id="preview-original",
                    )
                    overlay_view = gr.Image(
                        label="Predicted overlay",
                        interactive=False,
                        elem_id="preview-overlay",
                    )
                gr.HTML(
                    '<div class="class-legend"><span><i class="legend-a"></i>Defect A</span>'
                    '<span><i class="legend-b"></i>Defect B</span>'
                    '<span><i class="legend-c"></i>Defect C</span>'
                    '<span><i class="legend-d"></i>Defect D</span></div>'
                )
                with gr.Accordion(
                    "Combined segmentation mask",
                    open=False,
                    elem_classes="secondary-output",
                ):
                    combined_view = gr.Image(
                        label="Combined class mask",
                        interactive=False,
                        elem_id="combined-mask",
                    )

        gr.HTML(
            '<div class="section-heading"><span class="step-index">03</span>'
            '<div><h2>Class segmentation masks</h2>'
            '<p>Detected defect masks above configured thresholds.</p></div></div>'
        )
        initial_masks_empty_html = (
            '<div class="masks-empty-state">'
            '<span class="masks-empty-icon">▥</span>'
            '<div><strong>Awaiting inspection</strong>'
            '<span>Detected defect class masks will appear here after inspection.</span></div>'
            '</div>'
        )
        masks_empty_state = gr.HTML(initial_masks_empty_html, visible=True)
        with gr.Row(elem_classes="masks-grid"):
            class_views = [
                gr.Image(
                    label=_format_class_label(class_name),
                    interactive=False,
                    visible=False,
                    elem_classes="surface-card mask-card",
                )
                for class_name in CLASS_NAMES
            ]

        gr.HTML(
            '<div class="section-heading"><span class="step-index">04</span>'
            '<div><h2>Prediction summary</h2>'
            '<p>Classifications and measured areas from the final segmentation masks.</p></div></div>'
        )
        initial_detected_card, initial_pixels_card, initial_timing_card, initial_status_card = _build_metric_cards()
        initial_rows = _initial_summary_rows(params)
        with gr.Row(elem_classes="metrics-grid"):
            detected_count = gr.HTML(initial_detected_card)
            total_pixels = gr.HTML(initial_pixels_card)
            timing_output = gr.HTML(initial_timing_card)
            status_card = gr.HTML(initial_status_card)
        summary_table = gr.Dataframe(
            value=initial_rows,
            headers=[
                "Defect class",
                "Defect pixels",
                "Area (%)",
                "Prediction",
                "Configured threshold",
            ],
            datatype=["str", "number", "number", "str", "number"],
            label="Per-class model prediction",
            interactive=False,
            elem_classes="surface-card summary-card",
        )
        # gr.Markdown(
        #     "The configured threshold is a decision cutoff, **not a confidence score**. "
        #     "The current model output does not expose per-image confidence scores.",
        #     elem_classes="prediction-note",
        # )
        status_output = gr.Textbox(visible=False)

        gr.HTML(
            '<div class="section-heading"><span class="step-index">05</span>'
            '<div><h2>Download inspection results</h2>'
            '<p>Save the segmentation maps and machine-readable summary.</p></div></div>'
        )
        with gr.Row(elem_classes="downloads-grid"):
            combined_download = gr.File(label="Combined Mask (PNG)", elem_classes="surface-card download-card")
            overlay_download = gr.File(label="Overlay (PNG)", elem_classes="surface-card download-card")
            class_downloads = gr.File(label="Individual Class Masks (PNG)", file_count="multiple", elem_classes="surface-card download-card")
            summary_download = gr.File(label="Prediction Summary (JSON)", elem_classes="surface-card download-card")

        outputs = [
            original_view,
            overlay_view,
            combined_view,
            *class_views,
            masks_empty_state,
            summary_table,
            status_output,
            timing_output,
            combined_download,
            overlay_download,
            class_downloads,
            summary_download,
            detected_count,
            total_pixels,
            status_card,
            image_info,
        ]
        def _on_image_change(image_path: str | None) -> tuple[Any, ...]:
            ready_status = "Ready to inspect" if image_path else "Awaiting inspection"
            d_card, p_card, t_card, s_card = _build_metric_cards(status_text=ready_status)
            return (
                image_path,
                None,
                None,
                *(gr.update(value=None, visible=False) for _ in CLASS_NAMES),
                gr.update(value=initial_masks_empty_html, visible=True),
                initial_rows,
                "",
                t_card,
                None,
                None,
                None,
                None,
                d_card,
                p_card,
                s_card,
                _build_file_pill(image_path),
            )

        def _on_clear() -> tuple[Any, ...]:
            return (None, *_on_image_change(None))

        image_upload.change(
            fn=_on_image_change,
            inputs=image_upload,
            outputs=outputs,
            queue=False,
        )
        inspect_button.click(
            fn=_callback,
            inputs=image_upload,
            outputs=outputs,
        )
        clear_button.click(
            fn=_on_clear,
            inputs=None,
            outputs=[image_upload, *outputs],
            queue=False,
        )

    return demo


def launch() -> None:
    demo = build_demo()
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False,
    )


if __name__ == "__main__":
    launch()
