"""
HTML and JSON Report Generator for Furqan Evaluation Framework (Phase 4).

Renders Jinja2 HTML benchmark reports and exports structured JSON datasets.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Optional, Tuple, Union

import jinja2

DEFAULT_TEMPLATE_PATH = (
    Path(__file__).parent.parent / "templates" / "report_template.html"
)


def get_template_path(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolves and returns the Jinja2 report template file path."""
    if custom_path:
        path = Path(custom_path)
        if path.exists():
            return path
    if DEFAULT_TEMPLATE_PATH.exists():
        return DEFAULT_TEMPLATE_PATH

    # Search fallback locations
    root_templates = Path.cwd() / "evals" / "templates" / "report_template.html"
    if root_templates.exists():
        return root_templates
    cwd_templates = Path.cwd() / "templates" / "report_template.html"
    if cwd_templates.exists():
        return cwd_templates

    raise FileNotFoundError(f"Report template not found at {DEFAULT_TEMPLATE_PATH}")


def render_html_report(
    results: Dict[str, Any], template_path: Optional[Union[str, Path]] = None
) -> str:
    """
    Renders structured evaluation results into an HTML report using Jinja2.

    Args:
        results: Structured evaluation payload containing metadata, summary, and question_logs.
        template_path: Optional path to Jinja2 template file.

    Returns:
        Rendered HTML string.
    """
    tmpl_file = get_template_path(template_path)
    with open(tmpl_file, "r", encoding="utf-8") as f:
        template_content = f.read()

    env = jinja2.Environment(autoescape=True)
    template = env.from_string(template_content)

    metadata = results.get("metadata", {})
    summary = results.get("summary", {})
    question_logs = results.get("question_logs", [])

    return template.render(
        metadata=metadata,
        summary=summary,
        question_logs=question_logs,
        results=results,
    )


def export_json_report(
    results: Dict[str, Any], output_path: Union[str, Path]
) -> Path:
    """
    Exports structured evaluation results as a formatted JSON file.

    Args:
        results: Structured evaluation dictionary.
        output_path: Target path for JSON report.

    Returns:
        Path to generated JSON file.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return out_file


def generate_report(
    results: Dict[str, Any], output_dir: Union[str, Path] = "reports"
) -> Tuple[Path, Path]:
    """
    Generates timestamped HTML and JSON benchmark reports and updates report_latest files.

    Args:
        results: Complete benchmark evaluation results payload.
        output_dir: Target directory path for reports (default 'reports').

    Returns:
        Tuple of (latest_html_path, latest_json_path).
    """
    out_dir = Path(output_dir)
    # Handle evals/ relative paths if executed inside or outside evals directory
    if not out_dir.is_absolute() and Path.cwd().name == "evals" and str(out_dir).startswith("evals/"):
        out_dir = Path(str(out_dir)[len("evals/") :])

    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    timestamped_html = out_dir / f"report_{timestamp_str}.html"
    timestamped_json = out_dir / f"report_{timestamp_str}.json"
    latest_html = out_dir / "report_latest.html"
    latest_json = out_dir / "report_latest.json"

    # Render HTML content
    html_content = render_html_report(results)
    with open(timestamped_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    # Export JSON report
    export_json_report(results, timestamped_json)

    # Copy / update report_latest files
    shutil.copyfile(timestamped_html, latest_html)
    shutil.copyfile(timestamped_json, latest_json)

    return latest_html, latest_json
