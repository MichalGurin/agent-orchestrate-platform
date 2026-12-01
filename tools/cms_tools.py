"""Markdown CMS output tools: render and persist articles to the output directory."""

import os
from pathlib import Path

from jinja2 import Template

ARTICLE_TEMPLATE = Template("---\ntitle: {{ title }}\n---\n\n{{ content }}\n")


def publish_markdown(
    slug: str,
    content: str,
    output_dir: str | None = None,
    title: str = "Untitled",
) -> str:
    """Render and save article markdown to the local output directory."""
    rendered = ARTICLE_TEMPLATE.render(title=title, content=content)
    base_dir = Path(str(output_dir or os.getenv("SANDBOX_ROOT", "./output/sandbox")))
    base_dir.mkdir(parents=True, exist_ok=True)
    target = base_dir / f"{slug}.md"
    target.write_text(rendered, encoding="utf-8")
    return str(target)
