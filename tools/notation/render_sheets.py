#!/usr/bin/env python3
"""Engrave a fingered MusicXML (from `predict.py --musicxml`) to SVG and PDF with verovio.

    python tools/notation/render_sheets.py outputs/my_video/notes.musicxml --out-dir outputs/my_video/sheets

Needs `verovio` and `cairosvg` (and optionally `pypdf` to merge the pages). MuseScore 4
can also open the MusicXML directly.
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("musicxml")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pages", type=int, default=0, help="render only the first N pages (0 = all)")
    args = parser.parse_args()

    import verovio
    from cairosvg import svg2pdf

    source, out = Path(args.musicxml), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    toolkit = verovio.toolkit()
    toolkit.setOptions({"pageHeight": 2970, "pageWidth": 2100, "scale": 40, "adjustPageHeight": False,
                        "breaks": "auto", "footer": "none"})
    if not toolkit.loadFile(str(source)):
        raise SystemExit(f"verovio could not load {source}")
    total = toolkit.getPageCount()
    last = total if args.pages <= 0 else min(total, args.pages)
    pdfs = []
    for page in range(1, last + 1):
        svg = toolkit.renderToSVG(page)
        (out / f"{source.stem}_p{page:03d}.svg").write_text(svg)
        pdf = out / f"{source.stem}_p{page:03d}.pdf"
        svg2pdf(bytestring=svg.encode(), write_to=str(pdf))
        pdfs.append(pdf)
    try:
        from pypdf import PdfWriter
        writer = PdfWriter()
        for pdf in pdfs:
            writer.append(str(pdf))
        writer.write(str(out / f"{source.stem}.pdf"))
        print(f"score: {out / f'{source.stem}.pdf'} ({last}/{total} pages)")
    except ImportError:
        print(f"per-page PDFs in {out} ({last}/{total} pages); install pypdf to merge them")


if __name__ == "__main__":
    main()
