"""Bundle the Reveal.js talk and synthetic results as a portable HTML file."""
import base64
from pathlib import Path
import re
import sys

ROOT = Path(__file__).with_name("presentation")


def uri(name, mime):
    payload = base64.b64encode((ROOT / name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def bundle():
    doc = (ROOT / "index.html").read_text()
    doc = re.sub(r' *<link rel="preload".*?>\n', '', doc)
    doc = doc.replace('href="assets/fields.csv" download',
                      f'href="{uri("assets/fields.csv", "text/csv")}" download="fields.csv"')
    for name, mime in [("assets/brain.png", "image/png"), ("assets/mark.svg", "image/svg+xml")]:
        doc = doc.replace(name, uri(name, mime))
    for name in ("vendor/reveal/reveal.css", "style.css"):
        css = (ROOT / name).read_text()
        css = re.sub(r'url\((vendor/fonts/[^)]+\.woff2)\)',
                     lambda m: f'url({uri(m[1], "font/woff2")})', css)
        doc = doc.replace(f'<link rel="stylesheet" href="{name}">', f"<style>{css}</style>")

    def script(match):
        source = (ROOT / match[1]).read_text().replace("</script", r"<\/script")
        return f"<script>{source}</script>"

    doc = doc.replace('<script src="vendor/reveal/notes.js"></script>', '')
    doc = re.sub(r'<script src="([^"]+)"></script>', script, doc)
    doc = doc.replace('plugins:[RevealNotes]', 'plugins:[]')
    # Opaque file origins cannot exchange Reveal's speaker-window messages.
    # Always make notes readable locally, including offline without a server.
    local_notes = """
    <dialog id="localNotes" aria-label="Speaker notes">
      <form method="dialog"><button style="float:right;padding:8px">Close</button></form>
      <h2>Speaker notes</h2><p style="font-size:18px;line-height:1.55"></p>
    </dialog>
    <script>
      document.addEventListener('keydown', function(ev) {
        if (ev.key.toLowerCase() !== 's' || ev.ctrlKey || ev.metaKey ||
            ev.altKey || document.querySelector('dialog[open]')) return;
        ev.stopImmediatePropagation();
        ev.preventDefault();
        const dialog = document.getElementById('localNotes');
        dialog.querySelector('p').textContent = Reveal.getCurrentSlide().querySelector('aside.notes').textContent;
        dialog.showModal();
      }, true);
    </script>"""
    doc = doc.replace('keyboardCondition:e=>!menu.open', "keyboardCondition:e=>!document.querySelector('dialog[open]')")
    licenses = [ROOT / "vendor/reveal/LICENSE", *sorted((ROOT / "vendor/fonts").glob("*LICENSE.txt"))]
    notices = "\n".join(f"{p.name}\n{p.read_text()}" for p in licenses)
    return doc.replace("</body>", local_notes + f"\n<!--\n{notices}\n-->\n</body>")


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(bundle())
