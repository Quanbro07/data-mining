"""Self-contained WordCloud implementation using only Pillow, NumPy, and Matplotlib.

Provides a drop-in compatible interface (`WordCloud`, `STOPWORDS`) matching the
initialization, text-processing logic, and visual layout behavior of the
`wordcloud` package:
- `WordCloud(...).generate(text)`
- `WordCloud(...).generate_from_frequencies(freq_dict)`
- Direct display via `plt.imshow(wc)` / `ax.imshow(wc)` through `__array__`
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping
import re

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Colormap
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


# Standard English function-word stopwords (matching standard WordCloud scope,
# avoiding overly broad lists that drop domain/raw EDA tokens like 'co', 'will', 'now', 'call').
STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an",
    "and", "any", "are", "aren't", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "can't", "cannot",
    "com", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing",
    "don't", "down", "during", "each", "else", "ever", "few", "for", "from",
    "further", "get", "had", "hadn't", "has", "hasn't", "have", "haven't", "having",
    "he", "he'd", "he'll", "he's", "hence", "her", "here", "here's", "hers",
    "herself", "him", "himself", "his", "how", "how's", "however", "http", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "just", "k", "let's", "like", "me", "more", "most", "mustn't",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "otherwise", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "r", "same", "shall", "shan't", "she", "she'd", "she'll", "she's", "should",
    "shouldn't", "since", "so", "some", "such", "than", "that", "that's", "the",
    "their", "theirs", "them", "themselves", "then", "there", "there's", "these",
    "they", "they'd", "they'll", "they're", "they've", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd",
    "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when",
    "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why",
    "why's", "with", "won't", "would", "wouldn't", "www", "you", "you'd", "you'll",
    "you're", "you've", "your", "yours", "yourself", "yourselves",
})


class WordCloud:
    """Custom WordCloud generator built on Pillow + NumPy + Matplotlib.

    Uses a 2D integral image (summed-area table) over glyph-level pixel masks
    to pack words tightly into empty pockets — including concave spaces inside
    large letters — without overlapping.

    Parameters
    ----------
    font_path : str | None, default=None
        Path to a TrueType/OpenType font file. Uses Matplotlib's bundled
        DejaVu Sans if None (cross-platform safe).
    width : int, default=400
        Width of the output canvas in pixels.
    height : int, default=200
        Height of the output canvas in pixels.
    margin : int, default=2
        Minimum pixel gap around each placed word.
    prefer_horizontal : float, default=0.9
        Probability of trying horizontal orientation before vertical (90 deg).
    min_font_size : int, default=6
        Smallest font size (in pixels) allowed when placing words.
    max_font_size : int | None, default=None
        Largest font size (in pixels). Automatically scaled to canvas height if None.
    font_step : int, default=2
        Minimum step size when shrinking a font that does not fit.
    max_words : int, default=200
        Maximum number of words to display.
    stopwords : Iterable[str] | None, default=None
        Words to ignore when calling `.generate(text)`. Defaults to `STOPWORDS`.
    background_color : str | tuple[int, int, int], default="black"
        Background color for the word cloud image.
    colormap : str | Colormap, default="viridis"
        Matplotlib colormap name or Colormap instance used to color words.
    relative_scaling : float, default=0.5
        Weight of relative word frequency vs rank when scaling font sizes
        (0 = rank-only, 1 = strictly proportional to frequency, 0.5 = balanced).
    normalize_plurals : bool, default=True
        Merge trailing-'s' plural forms into their singular form in `.process_text()`.
    include_numbers : bool, default=False
        Whether to keep purely numeric tokens in `.process_text()`.
    min_word_length : int, default=0
        Minimum character length of tokens kept in `.process_text()`.
    random_state : int | None, default=None
        Random seed for reproducible word placement and coloring.
    """

    def __init__(
        self,
        font_path: str | None = None,
        width: int = 400,
        height: int = 200,
        margin: int = 2,
        prefer_horizontal: float = 0.9,
        min_font_size: int = 6,
        max_font_size: int | None = None,
        font_step: int = 2,
        max_words: int = 200,
        stopwords: Iterable[str] | None = None,
        background_color: str | tuple[int, int, int] = "black",
        colormap: str | Colormap = "viridis",
        relative_scaling: float = 0.5,
        normalize_plurals: bool = True,
        include_numbers: bool = False,
        min_word_length: int = 0,
        random_state: int | None = None,
    ) -> None:
        self.font_path = font_path
        self.width = int(width)
        self.height = int(height)
        self.margin = int(margin)
        self.prefer_horizontal = float(prefer_horizontal)
        self.min_font_size = int(min_font_size)
        self.max_font_size = int(max_font_size) if max_font_size is not None else None
        self.font_step = max(1, int(font_step))
        self.max_words = int(max_words)
        self.stopwords = stopwords
        self.background_color = background_color
        self.colormap = colormap
        self.relative_scaling = float(relative_scaling)
        self.normalize_plurals = bool(normalize_plurals)
        self.include_numbers = bool(include_numbers)
        self.min_word_length = int(min_word_length)
        self.random_state = random_state

        # Populated after calling generate / generate_from_frequencies
        self.words_: dict[str, float] = {}
        self.layout_: list[tuple[str, int, tuple[int, int], int, tuple[int, int, int]]] = []
        self._image: Image.Image | None = None

    def _resolve_font_path(self) -> str:
        if self.font_path is not None:
            return self.font_path
        return font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="normal")
        )

    def _parse_background_rgb(self) -> tuple[int, int, int]:
        if self.background_color is None:
            return (255, 255, 255)
        if isinstance(self.background_color, str):
            rgb = ImageColor.getrgb(self.background_color.lower())
            return (rgb[0], rgb[1], rgb[2])
        return tuple(int(c) for c in self.background_color[:3])

    @staticmethod
    def _compute_integral(occupied: np.ndarray) -> np.ndarray:
        """Build 2D summed-area table (H+1, W+1) for O(1) rectangle sum queries."""
        integral = np.zeros(
            (occupied.shape[0] + 1, occupied.shape[1] + 1), dtype=np.int32
        )
        np.cumsum(occupied, axis=0, out=integral[1:, 1:])
        np.cumsum(integral[1:, 1:], axis=1, out=integral[1:, 1:])
        return integral

    @staticmethod
    def _find_position(
        integral: np.ndarray,
        box_w: int,
        box_h: int,
        rng: np.random.Generator,
    ) -> tuple[int, int] | None:
        """Find a random collision-free `(x, y)` for a `(box_w, box_h)` region."""
        h = integral.shape[0] - 1
        w = integral.shape[1] - 1
        if box_w <= 0 or box_h <= 0 or box_w > w or box_h > h:
            return None

        area_sum = (
            integral[box_h:, box_w:]
            - integral[:-box_h, box_w:]
            - integral[box_h:, :-box_w]
            + integral[:-box_h, :-box_w]
        )
        free_flat = np.flatnonzero(area_sum == 0)
        if free_flat.size == 0:
            return None

        idx = int(free_flat[rng.integers(0, free_flat.size)])
        y, x = divmod(idx, area_sum.shape[1])
        return x, y

    @staticmethod
    def _pick_color(
        cmap: Colormap,
        bg_luma: float,
        rng: np.random.Generator,
    ) -> tuple[int, int, int]:
        """Sample an RGB color from colormap with gentle contrast protection."""
        rgba = cmap(float(rng.uniform(0.0, 1.0)))
        r, g, b = (int(c * 255) for c in rgba[:3])

        fg_luma = 0.299 * r + 0.587 * g + 0.114 * b
        if bg_luma > 220 and fg_luma > 235:
            r, g, b = int(r * 0.78), int(g * 0.78), int(b * 0.78)
        elif bg_luma < 35 and fg_luma < 35:
            r = int(r + (255 - r) * 0.45)
            g = int(g + (255 - g) * 0.45)
            b = int(b + (255 - b) * 0.45)
        return (r, g, b)

    def process_text(self, text: str) -> dict[str, int]:
        """Tokenize text, remove stopwords, normalize plurals, and preserve top casing."""
        sw_source = self.stopwords if self.stopwords is not None else STOPWORDS
        sw = {w.lower() for w in sw_source}

        raw_tokens = re.findall(r"\w[\w']*", text)
        case_groups: dict[str, Counter[str]] = defaultdict(Counter)

        for tok in raw_tokens:
            tok = tok.strip("'")
            if not tok:
                continue
            if tok.lower().endswith("'s"):
                tok = tok[:-2]
                if not tok:
                    continue
            if not self.include_numbers and tok.isdigit():
                continue
            if len(tok) < self.min_word_length:
                continue
            low = tok.lower()
            if low in sw:
                continue
            case_groups[low][tok] += 1

        # Merge simple 's' plurals into singular form when singular already exists
        if self.normalize_plurals:
            for low in list(case_groups.keys()):
                if (
                    len(low) > 3
                    and low.endswith("s")
                    and not low.endswith("ss")
                    and low[:-1] in case_groups
                ):
                    singular = low[:-1]
                    case_groups[singular].update(case_groups.pop(low))

        # Keep the most frequent capitalization as display label for each word group
        counts: dict[str, int] = {}
        for variants in case_groups.values():
            best_form = variants.most_common(1)[0][0]
            counts[best_form] = sum(variants.values())
        return counts

    def generate_from_frequencies(
        self,
        frequencies: Mapping[str, float],
        max_font_size: int | None = None,
    ) -> "WordCloud":
        """Create a word cloud from a dictionary of `{word: frequency}`."""
        bg_rgb = self._parse_background_rgb()
        bg_luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        img = Image.new("RGB", (self.width, self.height), color=bg_rgb)

        valid_items = [(str(w), float(f)) for w, f in frequencies.items() if f > 0]
        if not valid_items:
            self.words_ = {}
            self.layout_ = []
            self._image = img
            return self

        top_words = sorted(valid_items, key=lambda item: item[1], reverse=True)[
            : self.max_words
        ]
        max_freq = top_words[0][1]
        self.words_ = {w: f / max_freq for w, f in top_words}
        self.layout_ = []

        occupied = np.zeros((self.height, self.width), dtype=np.int32)
        integral = self._compute_integral(occupied)
        rng = np.random.default_rng(self.random_state)
        font_path = self._resolve_font_path()
        cmap = plt.get_cmap(self.colormap) if isinstance(self.colormap, str) else self.colormap

        # Temporary draw handle for measuring glyph bounding boxes
        measure_draw = ImageDraw.Draw(Image.new("L", (1, 1), 0))
        font_cache: dict[int, ImageFont.FreeTypeFont] = {}

        def get_font(size: int) -> ImageFont.FreeTypeFont:
            if size not in font_cache:
                font_cache[size] = ImageFont.truetype(font_path, size)
            return font_cache[size]

        cur_max_fs = (
            max_font_size
            or self.max_font_size
            or max(self.min_font_size + 10, int(self.height * 0.48))
        )
        font_size = cur_max_fs
        last_freq = 1.0

        for idx, (word, raw_freq) in enumerate(top_words):
            rel_freq = raw_freq / max_freq

            if idx == 0:
                font_size = cur_max_fs
            else:
                rs = self.relative_scaling
                ratio = rel_freq / last_freq if last_freq > 0 else 1.0
                font_size = int(round((rs * ratio + (1.0 - rs)) * font_size))
                font_size = max(self.min_font_size, min(font_size, cur_max_fs))

            prefer_horiz = rng.random() < self.prefer_horizontal
            orientations = (0, 90) if prefer_horiz else (90, 0)
            color = self._pick_color(cmap, bg_luma, rng)

            trial_fs = font_size
            placed = False

            while trial_fs >= self.min_font_size and not placed:
                font = get_font(trial_fs)
                bbox = measure_draw.textbbox((0, 0), word, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                if tw <= 0 or th <= 0:
                    break

                for orient in orientations:
                    if orient == 0:
                        draw_w, draw_h = tw, th
                    else:
                        draw_w, draw_h = th, tw

                    box_w = draw_w + 2 * self.margin
                    box_h = draw_h + 2 * self.margin

                    # Quick skip if word exceeds canvas dimensions
                    if box_w > self.width or box_h > self.height:
                        continue

                    pos = self._find_position(integral, box_w, box_h, rng)
                    if pos is None:
                        continue

                    x, y = pos
                    # Render exact anti-aliased glyph mask
                    mask_img = Image.new("L", (tw, th), 0)
                    ImageDraw.Draw(mask_img).text(
                        (-bbox[0], -bbox[1]), word, font=font, fill=255
                    )
                    if orient == 90:
                        mask_img = mask_img.rotate(90, expand=True)

                    px = x + self.margin
                    py = y + self.margin
                    mw, mh = mask_img.size

                    # Stamp colored glyphs onto canvas and mark ONLY ink pixels as occupied
                    img.paste(color, (px, py, px + mw, py + mh), mask_img)
                    glyph_mask = np.asarray(mask_img) > 0
                    occupied[py : py + mh, px : px + mw] |= glyph_mask.astype(np.int32)
                    integral = self._compute_integral(occupied)

                    self.layout_.append((word, trial_fs, (x, y), orient, color))
                    font_size = trial_fs
                    last_freq = rel_freq
                    placed = True
                    break

                if not placed:
                    next_fs = min(trial_fs - self.font_step, int(trial_fs * 0.9))
                    trial_fs = next_fs if next_fs < trial_fs else trial_fs - 1

        self._image = img
        return self

    def fit_words(self, frequencies: Mapping[str, float]) -> "WordCloud":
        """Alias for `generate_from_frequencies`."""
        return self.generate_from_frequencies(frequencies)

    def generate(self, text: str) -> "WordCloud":
        """Generate a word cloud directly from a raw text string."""
        return self.generate_from_frequencies(self.process_text(text))

    def to_image(self) -> Image.Image:
        """Return the generated PIL Image."""
        if self._image is None:
            raise RuntimeError("WordCloud has not been generated yet. Call .generate() first.")
        return self._image

    def to_array(self) -> np.ndarray:
        """Convert the generated word cloud image to a uint8 RGB NumPy array."""
        return np.asarray(self.to_image())

    def to_file(self, filename: str) -> "WordCloud":
        """Save the generated word cloud image to disk."""
        self.to_image().save(filename)
        return self

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """NumPy array protocol so `plt.imshow(wc)` works directly."""
        arr = self.to_array()
        if copy is True:
            return np.array(arr, dtype=dtype, copy=True)
        if dtype is not None:
            return np.asarray(arr, dtype=dtype)
        return arr
