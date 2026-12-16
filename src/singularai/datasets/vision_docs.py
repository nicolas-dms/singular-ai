"""Classification d'images de documents : corpus synthétique ``docimg_v1``.

Pourquoi synthétique : les corpus publics de référence (RVL-CDIP, Tobacco-3482) viennent
d'archives de procès du tabac, sans licence explicite (« other ») et avec des données
personnelles réelles ; leurs droits de diffusion ne sont pas établis. Ce générateur produit
des pages fictives, sans aucune donnée réelle, reproductibles depuis une graine.

Huit classes proches deux à deux (facture / bon de commande, courrier / note interne,
relevé bancaire / ticket de caisse, formulaire / CV). Chaque classe a plusieurs *familles de
mise en page* (marges, alignements, logo, style de tableau, colonnes...). Comme pour le texte,
la partition se fait par famille : la validation et le test ne contiennent que des mises en
page jamais vues à l'entraînement. Chaque page subit ensuite des dégradations de
numérisation (rotation, flou, bruit, contraste, recadrage, tampons, annotations).

Sortie : niveaux de gris ``uint8`` de taille ``image_size × image_size`` (page A4 étirée au
carré, comme l'usage sur RVL-CDIP).
"""

from __future__ import annotations

import hashlib
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from singularai.datasets.base import SPLITS, Writer

CLASSES = ["facture", "bon_de_commande", "releve_bancaire", "ticket_de_caisse",
           "courrier", "note_interne", "formulaire", "cv"]

W, H = 620, 877  # page A4 à environ 75 dpi

WORDS = {
    "fr": ("le la les des une pour avec dans sur par votre notre client service date montant total "
           "objet référence commande livraison adresse paiement compte période contrat merci suite "
           "demande dossier projet équipe document délai article quantité prix remise conditions").split(),
    "en": ("the a of to and for with in on by your our customer service date amount total subject "
           "reference order delivery address payment account period contract thanks following request "
           "file project team document deadline item quantity price discount terms").split(),
}
TITLES = {
    "facture": {"fr": ["FACTURE", "Facture"], "en": ["INVOICE", "Invoice"]},
    "bon_de_commande": {"fr": ["BON DE COMMANDE", "Commande"], "en": ["PURCHASE ORDER", "Order"]},
    "releve_bancaire": {"fr": ["Relevé de compte", "RELEVÉ"], "en": ["Account statement", "STATEMENT"]},
    "ticket_de_caisse": {"fr": ["TICKET", "MAGASIN"], "en": ["RECEIPT", "STORE"]},
    "courrier": {"fr": ["Objet :", "Madame, Monsieur,"], "en": ["Subject:", "Dear Sir or Madam,"]},
    "note_interne": {"fr": ["NOTE INTERNE", "Note de service"], "en": ["MEMORANDUM", "Internal memo"]},
    "formulaire": {"fr": ["FORMULAIRE", "Demande"], "en": ["APPLICATION FORM", "Request form"]},
    "cv": {"fr": ["Curriculum vitae", "Expérience"], "en": ["Curriculum vitae", "Experience"]},
}

_FONTS: dict[int, ImageFont.ImageFont] = {}


def font(size: int):
    if size not in _FONTS:
        try:
            _FONTS[size] = ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1 : police bitmap unique
            _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def ascii_fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _seed_int(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16)


# --- Familles de mise en page -----------------------------------------------------------------

def family_style(cls: str, fam: int, seed: int) -> dict:
    """Paramètres fixés pour une famille ; seule la mise en page varie d'une famille à l'autre."""
    r = random.Random(_seed_int(seed, "family", cls, fam))
    return {
        "margin": r.randint(30, 80),
        "align": r.choice(["left", "center", "right"]),
        "logo": r.choice([None, "left", "right", "center"]),
        "logo_shape": r.choice(["box", "circle", "bars"]),
        "title_size": r.randint(16, 30),
        "text_size": r.randint(9, 13),
        "line_gap": r.uniform(1.3, 1.9),
        "table_style": r.choice(["grid", "rows", "zebra", "plain"]),
        "header_bar": r.random() < 0.5,
        "columns": r.choice([3, 4, 5, 6]),
        "two_column": r.random() < 0.4,
        "rule": r.random() < 0.6,
        "footer": r.random() < 0.6,
        "title_case": r.random() < 0.5,
        "boxed_blocks": r.random() < 0.4,
        "receipt_width": r.uniform(0.32, 0.5),
        "order": r.random() < 0.5,  # variante d'ordre des blocs
    }


class Page:
    def __init__(self, st: dict, r: random.Random, lang: str):
        self.st, self.r, self.lang = st, r, lang
        self.img = Image.new("L", (W, H), 255)
        self.d = ImageDraw.Draw(self.img)
        self.y = st["margin"] + r.randint(-8, 8)
        self.x0 = st["margin"] + r.randint(-6, 6)
        self.x1 = W - st["margin"] + r.randint(-6, 6)

    # Petits éléments --------------------------------------------------------------------------
    def words(self, n: int) -> str:
        return ascii_fold(" ".join(self.r.choice(WORDS[self.lang]) for _ in range(n)))

    def number(self) -> str:
        return f"{self.r.randint(1, 9999)},{self.r.randint(0, 99):02d}"

    def text(self, x: int, s: str, size: int | None = None, ink: int = 20) -> None:
        s = ascii_fold(s)  # la police intégrée de Pillow n'a pas les accents
        self.d.text((x, self.y), s, fill=ink + self.r.randint(0, 40), font=font(size or self.st["text_size"]))

    def advance(self, size: int | None = None, k: float = 1.0) -> None:
        self.y += int((size or self.st["text_size"]) * self.st["line_gap"] * k)

    def paragraph(self, lines: int, x0: int | None = None, x1: int | None = None) -> None:
        x0, x1 = x0 or self.x0, x1 or self.x1
        size = self.st["text_size"]
        per_line = max(3, (x1 - x0) // (size * 4))
        for i in range(lines):
            n = per_line if i < lines - 1 else self.r.randint(2, per_line)
            self.text(x0, self.words(n))
            self.advance()
        self.advance(k=0.6)

    def logo(self) -> None:
        pos = self.st["logo"]
        if pos is None:
            return
        w, h = self.r.randint(60, 120), self.r.randint(30, 60)
        x = {"left": self.x0, "right": self.x1 - w, "center": (W - w) // 2}[pos]
        shape = self.st["logo_shape"]
        g = self.r.randint(60, 160)
        if shape == "box":
            self.d.rectangle([x, self.y, x + w, self.y + h], fill=g)
        elif shape == "circle":
            self.d.ellipse([x, self.y, x + h, self.y + h], fill=g)
            self.d.text((x + h + 6, self.y + h // 3), self.words(1).upper(), fill=30, font=font(14))
        else:
            for i in range(4):
                self.d.rectangle([x + i * (w // 4), self.y + i * 6, x + i * (w // 4) + w // 6, self.y + h], fill=g)
        self.y += h + 12

    def title(self, cls: str) -> None:
        if self.r.random() < 0.15:  # titre absent : seule la mise en page renseigne la classe
            return
        t = self.r.choice(TITLES[cls][self.lang])
        t = ascii_fold(t.title() if self.st["title_case"] else t)
        size = self.st["title_size"]
        tw = self.d.textlength(t, font=font(size))
        x = {"left": self.x0, "center": (W - tw) / 2, "right": self.x1 - tw}[self.st["align"]]
        self.d.text((x, self.y), t, fill=10, font=font(size))
        self.advance(size, 1.2)
        if self.st["rule"]:
            self.d.line([self.x0, self.y, self.x1, self.y], fill=80, width=self.r.randint(1, 3))
            self.advance(k=0.6)

    def address(self, x: int, lines: int | None = None) -> None:
        y = self.y
        box = self.st["boxed_blocks"]
        for _ in range(lines or self.r.randint(3, 5)):
            self.text(x, self.words(self.r.randint(2, 4)))
            self.advance()
        if box:
            self.d.rectangle([x - 6, y - 6, x + 200, self.y], outline=90)
        self.advance(k=0.5)

    def table(self, rows: int, cols: int, x0: int | None = None, x1: int | None = None,
              numeric_cols: int = 2, size: int | None = None) -> None:
        x0, x1 = x0 or self.x0, x1 or self.x1
        size = size or self.st["text_size"]
        rh = int(size * 1.7)
        widths = np.array([3.0] + [1.0] * (cols - 1))
        edges = x0 + np.concatenate([[0], np.cumsum(widths / widths.sum() * (x1 - x0))]).astype(int)
        style = self.st["table_style"]
        top = self.y
        if self.st["header_bar"]:
            self.d.rectangle([x0, self.y, x1, self.y + rh], fill=self.r.randint(150, 210))
        for c in range(cols):
            self.d.text((edges[c] + 4, self.y + 2), self.words(1).upper(), fill=20, font=font(size))
        self.y += rh
        for i in range(rows):
            if style == "zebra" and i % 2 == 0:
                self.d.rectangle([x0, self.y, x1, self.y + rh], fill=232)
            for c in range(cols):
                s = self.number() if c >= cols - numeric_cols else self.words(self.r.randint(1, 3) if c == 0 else 1)
                self.d.text((edges[c] + 4, self.y + 2), s[: max(3, (edges[c + 1] - edges[c]) // (size // 2 + 1))], fill=40, font=font(size))
            self.y += rh
            if style == "rows":
                self.d.line([x0, self.y, x1, self.y], fill=150)
        if style == "grid":
            self.d.rectangle([x0, top, x1, self.y], outline=60)
            for e in edges[1:-1]:
                self.d.line([e, top, e, self.y], fill=110)
            for yy in range(top + rh, self.y, rh):
                self.d.line([x0, yy, x1, yy], fill=150)
        self.advance(k=0.8)

    def totals(self, n: int = 3) -> None:
        x = self.x1 - 200
        for _ in range(n):
            self.text(x, self.words(1).upper())
            self.text(self.x1 - 70, self.number())
            self.advance()
        self.d.rectangle([x - 6, self.y - 4, self.x1, self.y - 2], fill=60)
        self.advance()

    def signature(self, x: int) -> None:
        pts = [(x + i * 8, self.y + 20 + self.r.randint(-14, 14)) for i in range(self.r.randint(6, 14))]
        self.d.line(pts, fill=30, width=2)
        self.y += 45

    def footer(self) -> None:
        if self.st["footer"]:
            y, self.y = self.y, H - self.st["margin"] - 20
            self.d.line([self.x0, self.y - 6, self.x1, self.y - 6], fill=150)
            self.text(self.x0, self.words(12), size=max(8, self.st["text_size"] - 3))
            self.y = y


# --- Gabarits par classe -------------------------------------------------------------------

def _facture(p: Page):
    p.logo()
    p.address(p.x0)
    p.title("facture")
    p.address(p.x1 - 220)
    p.table(p.r.randint(2, 3), 2, x1=p.x0 + 260, numeric_cols=1)
    p.table(p.r.randint(3, 12), p.st["columns"])
    p.totals(p.r.randint(2, 4))
    p.paragraph(p.r.randint(1, 3))
    p.footer()


def _bon_de_commande(p: Page):
    p.logo()
    p.title("bon_de_commande")
    mid = (p.x0 + p.x1) // 2
    y = p.y
    p.address(p.x0)
    p.y = y
    p.address(mid + 10)
    p.table(p.r.randint(1, 2), 3, numeric_cols=1)
    p.table(p.r.randint(4, 14), max(3, p.st["columns"] - 1), numeric_cols=1)
    if p.r.random() < 0.4:
        p.totals(1)
    for x in (p.x0, mid + 10):
        p.d.rectangle([x, p.y, x + 200, p.y + 60], outline=80)
    p.y += 30
    p.signature(p.x0 + 20)
    p.footer()


def _releve(p: Page):
    p.logo()
    p.title("releve_bancaire")
    p.address(p.x0, 3)
    p.table(2, 4, numeric_cols=2)
    p.table(p.r.randint(18, 34), max(4, p.st["columns"]), numeric_cols=3, size=max(8, p.st["text_size"] - 2))
    p.totals(2)
    p.footer()


def _ticket(p: Page):
    w = int(W * p.st["receipt_width"])
    x0 = (W - w) // 2 + p.r.randint(-60, 60)
    p.img.paste(p.r.randint(150, 215), [0, 0, W, H])  # fond (scanner, bureau)
    top = p.r.randint(20, 120)
    length = p.r.randint(420, H - top - 10)
    p.d.rectangle([x0, top, x0 + w, top + length], fill=250)
    p.x0, p.x1, p.y = x0 + 10, x0 + w - 10, top + 12
    p.title("ticket_de_caisse")
    size = max(8, p.st["text_size"] - 1)
    while p.y < top + length - 90:
        p.text(p.x0, p.words(p.r.randint(1, 2))[:14], size=size)
        p.text(p.x1 - 50, p.number(), size=size)
        p.advance(size)
    p.d.line([p.x0, p.y, p.x1, p.y], fill=60)
    p.advance(size)
    for i in range(int(w * 0.7) // 3):
        if p.r.random() < 0.6:
            p.d.line([p.x0 + 3 * i, p.y, p.x0 + 3 * i, p.y + 35], fill=20, width=p.r.randint(1, 2))


def _courrier(p: Page):
    p.logo()
    p.address(p.x0)
    p.y += 10
    p.address(p.x1 - 220 if p.st["align"] != "left" else p.x0 + 300)
    p.text(p.x1 - 160, p.words(2))
    p.advance(k=2)
    t = p.r.choice(TITLES["courrier"][p.lang])
    p.text(p.x0, t + " " + p.words(4), size=p.st["text_size"] + 1, ink=5)
    p.advance(k=2)
    for _ in range(p.r.randint(3, 5)):
        p.paragraph(p.r.randint(2, 6))
    p.signature(p.x1 - 200)
    p.footer()


def _note(p: Page):
    p.title("note_interne")
    labels = {"fr": ["De", "À", "Objet", "Date", "Copie"], "en": ["From", "To", "Subject", "Date", "Cc"]}[p.lang]
    for lab in labels[: p.r.randint(3, 5)]:
        p.text(p.x0, lab + " :", ink=5)
        p.text(p.x0 + 90, p.words(p.r.randint(2, 5)))
        p.advance()
    p.d.line([p.x0, p.y, p.x1, p.y], fill=40, width=2)
    p.advance()
    for _ in range(p.r.randint(2, 4)):
        if p.r.random() < 0.3:
            for _ in range(p.r.randint(2, 4)):
                p.d.ellipse([p.x0 + 6, p.y + 4, p.x0 + 11, p.y + 9], fill=30)
                p.text(p.x0 + 20, p.words(p.r.randint(4, 9)))
                p.advance()
        p.paragraph(p.r.randint(2, 5))
    p.footer()


def _formulaire(p: Page):
    p.logo()
    p.title("formulaire")
    while p.y < H - 160:
        if p.st["header_bar"]:
            p.d.rectangle([p.x0, p.y, p.x1, p.y + 18], fill=p.r.randint(170, 220))
        p.text(p.x0 + 4, p.words(2).upper(), ink=5)
        p.advance(k=1.4)
        for _ in range(p.r.randint(2, 5)):
            kind = p.r.random()
            p.text(p.x0, p.words(p.r.randint(1, 3)) + " :")
            if kind < 0.5:
                p.d.line([p.x0 + 160, p.y + 12, p.x1, p.y + 12], fill=90)
            elif kind < 0.8:
                for i in range(p.r.randint(6, 14)):
                    p.d.rectangle([p.x0 + 160 + i * 18, p.y, p.x0 + 174 + i * 18, p.y + 14], outline=70)
            else:
                for i in range(p.r.randint(2, 4)):
                    xx = p.x0 + 160 + i * 110
                    p.d.rectangle([xx, p.y + 2, xx + 10, p.y + 12], outline=40)
                    p.d.text((xx + 16, p.y), p.words(1), fill=50, font=font(p.st["text_size"]))
            p.advance(k=1.5)
        p.advance()
    p.signature(p.x1 - 220)


def _cv(p: Page):
    side = p.st["two_column"]
    if side:
        sw = int((p.x1 - p.x0) * 0.32)
        p.d.rectangle([0, 0, p.x0 + sw, H], fill=p.r.randint(200, 235))
        y = p.y
        if p.r.random() < 0.6:
            p.d.rectangle([p.x0 + 10, p.y, p.x0 + 90, p.y + 100], fill=120)
            p.y += 115
        for _ in range(p.r.randint(3, 5)):
            p.text(p.x0 + 6, p.words(1).upper(), ink=5)
            p.advance()
            p.paragraph(p.r.randint(2, 4), x0=p.x0 + 6, x1=p.x0 + sw - 6)
        p.y, p.x0 = y, p.x0 + sw + 20
    p.text(p.x0, p.words(2).title(), size=p.st["title_size"], ink=0)
    p.advance(p.st["title_size"])
    p.text(p.x0, p.words(4))
    p.advance(k=1.5)
    while p.y < H - 140:
        p.text(p.x0, p.r.choice(TITLES["cv"][p.lang]).upper() if p.r.random() < 0.4 else p.words(1).upper(),
               size=p.st["text_size"] + 3, ink=5)
        p.advance(k=1.3)
        if p.st["rule"]:
            p.d.line([p.x0, p.y - 4, p.x1, p.y - 4], fill=120)
        for _ in range(p.r.randint(2, 3)):
            p.text(p.x0, f"{p.r.randint(1995, 2025)}", ink=5)
            p.text(p.x0 + 60, p.words(p.r.randint(3, 6)))
            p.advance()
            for _ in range(p.r.randint(1, 3)):
                p.d.ellipse([p.x0 + 66, p.y + 4, p.x0 + 70, p.y + 8], fill=40)
                p.text(p.x0 + 78, p.words(p.r.randint(4, 8)))
                p.advance()
        p.advance()


TEMPLATES = {"facture": _facture, "bon_de_commande": _bon_de_commande, "releve_bancaire": _releve,
             "ticket_de_caisse": _ticket, "courrier": _courrier, "note_interne": _note,
             "formulaire": _formulaire, "cv": _cv}


# --- Dégradations de numérisation ------------------------------------------------------------

def degrade(img: Image.Image, r: random.Random, nrng: np.random.Generator, cfg: dict) -> Image.Image:
    d = ImageDraw.Draw(img)
    if r.random() < cfg["stamp_probability"]:  # tampon ou annotation manuscrite
        x, y = r.randint(0, W - 150), r.randint(0, H - 80)
        if r.random() < 0.5:
            d.ellipse([x, y, x + r.randint(70, 140), y + r.randint(50, 80)], outline=r.randint(60, 140), width=3)
        else:
            d.line([(x + i * 12, y + r.randint(0, 30)) for i in range(r.randint(4, 12))], fill=r.randint(30, 90), width=2)
    angle = r.uniform(-cfg["max_rotation"], cfg["max_rotation"])
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=r.randint(200, 255))
    crop = cfg["max_crop"]
    box = (r.uniform(0, crop) * W, r.uniform(0, crop) * H, W - r.uniform(0, crop) * W, H - r.uniform(0, crop) * H)
    img = img.crop(tuple(int(v) for v in box))
    if r.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, cfg["max_blur"])))
    size = cfg["image_size"]
    arr = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32)
    contrast, bright = r.uniform(0.6, 1.1), r.uniform(-25, 15)
    arr = (arr - 128) * contrast + 128 + bright
    arr += nrng.normal(0, r.uniform(0, cfg["max_noise"]), arr.shape)
    if r.random() < cfg["binarize_probability"]:  # fax ou photocopie
        arr = np.where(arr > np.percentile(arr, r.uniform(4, 15)), 255.0, 0.0)
    return np.clip(arr, 0, 255).astype(np.uint8)


def render(cls: str, fam: int, idx: int, seed: int, cfg: dict) -> tuple[np.ndarray, str]:
    st = family_style(cls, fam, seed)
    r = random.Random(_seed_int(seed, "page", cls, fam, idx))
    lang = r.choice(["fr", "en"])
    page = Page(st, r, lang)
    TEMPLATES[cls](page)
    nrng = np.random.default_rng(_seed_int(seed, "noise", cls, fam, idx))
    return degrade(page.img, r, nrng, cfg), lang


# --- Préparation ------------------------------------------------------------------------------

def assign_families(n_families: int, n_val: int, n_test: int, cls: str, seed: int) -> dict[int, str]:
    fams = sorted(range(n_families), key=lambda f: _seed_int(seed, "split", cls, f))
    return {f: ("test" if i < n_test else "validation" if i < n_test + n_val else "train") for i, f in enumerate(fams)}


def prepare(spec: dict, root: Path, out_dir: Path, manifests_dir: Path | None) -> dict:
    seed = int(spec["seed"])
    g = spec["generation"]
    cfg = {**spec["degradation"], "image_size": int(spec["image_size"])}
    writer = Writer(out_dir, spec["id"], CLASSES)
    split_of = {cls: assign_families(g["families_per_class"], g["validation_families"], g["test_families"], cls, seed)
                for cls in CLASSES}
    for split in SPLITS:
        xs, ys, meta = [], [], []
        per_family = int(g["pages_per_family"][split])
        for c, cls in enumerate(CLASSES):
            for fam in sorted(f for f, s in split_of[cls].items() if s == split):
                for i in range(per_family):
                    x, lang = render(cls, fam, i, seed, cfg)
                    xs.append(x)
                    ys.append(c)
                    meta.append({"id": f"{cls}/{fam}/{i}", "group": f"{cls}/{fam}", "language": lang})
            print(f"  {split} : {cls} ({len(xs)} pages)", file=sys.stderr)
        writer.write_arrays(split, np.stack(xs), np.asarray(ys, dtype=np.int16), meta)
    import PIL
    return writer.finish(spec, {
        "layout_families": {cls: {s: sorted(f for f, v in m.items() if v == s) for s in SPLITS} for cls, m in split_of.items()},
        "image": {"size": [cfg["image_size"], cfg["image_size"]], "dtype": "uint8", "layout": "(exemples, hauteur, largeur), 255 = blanc"},
        "renderer": {"pillow": PIL.__version__,
                     "note": "Le rendu des polices dépend de la version de Pillow : les empreintes des images peuvent varier d'une version à l'autre ; la partition (split_ids_sha256) non."},
    }, manifests_dir)
