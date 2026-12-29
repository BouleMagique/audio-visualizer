"""Image files → PIL images ready for upload. Bitmaps go through Pillow, SVG through
QtSvg (already shipped with PySide6), rasterised large enough to stay sharp in 4K."""
from pathlib import Path

from PIL import Image

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tiff *.svg *.svgz)"

_SVG_BG_SIDE = 3840       # longest side, background
_SVG_CENTER_SIDE = 2048   # square canvas, centre image


def is_svg(path: str) -> bool:
    return Path(path).suffix.lower() in (".svg", ".svgz")


def open_image(path: str, mode: str) -> Image.Image:
    """mode: 'RGB' (background) or 'RGBA' (centre image). Raises on unreadable files."""
    if is_svg(path):
        return _rasterize_svg(path, mode)
    return Image.open(path).convert(mode)


def is_readable(path: str) -> bool:
    """Cheap check before handing a user-picked file to the renderers."""
    try:
        if is_svg(path):
            from PySide6.QtSvg import QSvgRenderer
            return QSvgRenderer(str(path)).isValid()
        with Image.open(path):
            return True
    except Exception:
        return False


def _rasterize_svg(path: str, mode: str) -> Image.Image:
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    svg = QSvgRenderer(str(path))
    size = svg.viewBoxF().size()
    if size.isEmpty():
        size = svg.defaultSize().toSizeF()
    if not svg.isValid() or size.isEmpty():
        raise ValueError(f"SVG illisible : {Path(path).name}")

    side = _SVG_CENTER_SIDE if mode == "RGBA" else _SVG_BG_SIDE
    k = side / max(size.width(), size.height())
    w, h = max(1, round(size.width() * k)), max(1, round(size.height() * k))
    # Centre: the shaders map the texture onto a circle's bounding square, so a
    # non-square logo is centred on a transparent square instead of being stretched.
    cw, ch = (side, side) if mode == "RGBA" else (w, h)

    # Premultiplied on purpose: most modes read the centre's rgb without its alpha,
    # and transparent areas must then be plain black with smooth edges.
    img = QImage(cw, ch, QImage.Format_RGBA8888_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    svg.render(p, QRectF((cw - w) / 2, (ch - h) / 2, w, h))
    p.end()
    pil = Image.frombytes("RGBA", (cw, ch), bytes(img.constBits()), "raw", "RGBA",
                          img.bytesPerLine())
    return pil if mode == "RGBA" else pil.convert("RGB")
