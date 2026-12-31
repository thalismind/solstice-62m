"""Check that every relative link, image and #heading in the Markdown files resolves, and that the images are small
enough for this repository. Offline.

    python tools/check_links.py
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE = 2_000_000   # bytes
FENCE = re.compile(r"^(```|~~~).*?^\1", re.M | re.S)
LINK = re.compile(r"""\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)|(?:src|href)=["']([^"']+)["']""")


def anchors(text):
    """The ids GitHub gives a file's headings, and the ones written as HTML."""
    found, seen = set(re.findall(r"""(?:id|name)=["']([^"']+)["']""", text)), {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*$", FENCE.sub("", text), re.M):
        plain = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", heading)).replace("`", "")
        slug = re.sub(r"[^\w\- ]", "", plain.replace("*", "").strip().lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        found.add(f"{slug}-{n}" if n else slug)
    return found


def problems(root=ROOT):
    files = [p for p in sorted(root.rglob("*.md")) if not {"runs", ".venv", "venv", "node_modules"} & set(p.relative_to(root).parts)]
    out = []
    for file in files:
        text = re.sub(r"`[^`\n]*`", "", FENCE.sub("", file.read_text()))
        for match in LINK.finditer(text):
            link = unquote(match[1] or match[2])
            if re.match(r"[a-z][a-z0-9+.-]*:", link):
                continue
            path, _, anchor = link.partition("#")
            target = (file.parent / path).resolve() if path else file
            name = file.relative_to(root)
            if not target.exists():
                out.append(f"{name}: {link} does not exist")
            elif not target.is_relative_to(root):
                out.append(f"{name}: {link} leaves the repository")
            elif anchor and target.suffix == ".md" and anchor not in anchors(target.read_text()):
                out.append(f"{name}: {link} has no such heading")
    out += [f"{p.relative_to(root)}: {p.stat().st_size:,} bytes; resize it or keep it on Hugging Face"
            for p in sorted((root / "images").rglob("*")) if p.is_file() and p.stat().st_size > MAX_IMAGE]
    return files, out


if __name__ == "__main__":
    checked, found = problems()
    print("\n".join(found) or f"{len(checked)} Markdown files: every relative link resolves")
    sys.exit(bool(found))
