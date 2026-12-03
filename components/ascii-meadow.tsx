"use client";

import { useEffect, useRef, useState } from "react";

const FONT_SIZE = 12;
const LINE_HEIGHT = 13;
const FPS = 30;
// How far, in cells, the meadow can pan as the mouse moves.
const PAN_X = 10;
const PAN_Y = 4;
// The longest line of butterflies (or birds, or stars) that can trail the cursor.
const MAX_TRAIL = 24;

// Catch this many in a level to move on: meadow -> sky -> Earth orbit, then home to the meadow.
const GOALS = [12, 12, 15];
const LEVEL_NAMES = ["butterflies", "birds", "stars \u00b7 orbit"];
const ZOOM_SECONDS = 2.8;
const SPACE = "#03040a";
const RAMP = " .:-=+*#%@";

const SKY = "#26452b";
const SOIL = "#0f2010";

// Blades by lean, from hard left to hard right. Each column is a stylistic variant.
const BLADES = [
  ["\\", "\\", "`", "\\"],
  ["\\", "'", "\\", ";"],
  ["|", "!", "|", "'"],
  ["|", "|", ",", "!"],
  ["/", ",", "/", ";"],
  ["/", "/", ",", "/"],
];
const WING_RAMP = ".:-=+*#%@";

// Light, mid and deep (vein) tones, after the butterflies in a summer meadow.
const BUTTERFLY_COLORS = [
  ["#ffc77a", "#f08a2c", "#3b2412"], // monarch
  ["#fff0a8", "#f2cf55", "#2e2614"], // swallowtail
  ["#d6e4ff", "#86a9ee", "#3f5799"], // common blue
  ["#f3fbe2", "#cde8a4", "#e8892b"], // orange tip
  ["#ffd3e1", "#f28fb2", "#8a3a5a"], // painted pink
];

// Lavender is listed twice so it shows up most, like in the photo.
const FLOWERS = [
  { color: "#b9a0ec", chars: ["i", "!"] },
  { color: "#b9a0ec", chars: ["i", ":"] },
  { color: "#f5a6c6", chars: ["*", "o"] },
  { color: "#f7b58c", chars: ["@", "o"] },
  { color: "#f4d65e", chars: ["*", "o"] },
  { color: "#f6f2e4", chars: ["*", "o"] },
  { color: "#9ab8f2", chars: [":", "*"] },
];

// A napping tuxedo cat. The mask colours each character: k black fur, w white, e eye, f body fill.
const CAT = [
  "            /\\_/\\",
  "   ,-\"\"\"\"\"\"( -.- )",
  "  /         `-^-'\\",
  " (          ;:::; )",
  "  `-.__.--(_)(_)'~~",
];
const CAT_MASK = [
  "            kkkkk",
  "   kkkkkkkkkfewefk",
  "  kfffffffffwwwwwk",
  " kffffffffffwwwwwfk",
  "  kkkkkkkkwwwwwwkkk",
];
const CAT_COLORS = { k: "#7d828b", w: "#f1eee6", e: "#aeb3bb", f: "#2a2c30", open: "#cfe06a" };
const CAT_HEAD_COL = 11;

type Catchable = {
  kind?: "butterfly" | "bird" | "star";
  vx?: number;
  // Birds are drawn in profile: 1 flies right, -1 flies left.
  facing?: number;
  vy?: number;
  x: number;
  y: number;
  baseY: number;
  speed: number;
  size: number;
  phase: number;
  flap: number;
  seed: number;
  colors: string[];
};

type Cell = { i: number; j: number; ch: string; color: string };
type Progress = { level: number; n: number; goal: number; zooming: string | null };
type Bucket = { color: string; xs: number[]; ys: number[]; chs: string[] };
type Span = [number, number];

function hash(x: number, y: number) {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function valueNoise(x: number, y: number) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi);
  const b = hash(xi + 1, yi);
  const c = hash(xi, yi + 1);
  const d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

function pick<T>(items: T[]) {
  return items[Math.floor(Math.random() * items.length)];
}

function spawnButterfly(width: number, height: number, onScreen: boolean): Catchable {
  const baseY = height * (0.12 + Math.random() * 0.72);
  return {
    x: onScreen ? Math.random() * width : -40 - Math.random() * width * 0.5,
    y: baseY,
    baseY,
    speed: 22 + Math.random() * 26,
    size: 24 + Math.random() * 12,
    phase: Math.random() * Math.PI * 2,
    flap: Math.random() * Math.PI * 2,
    seed: Math.random() * 100,
    colors: pick(BUTTERFLY_COLORS),
  };
}

// Rasterize a butterfly into character cells around its centre. `open` is 0 (wings shut) to 1 (spread).
function butterflyCells(size: number, open: number, colors: string[], cellW: number): Cell[] {
  const [light, mid, deep] = colors;
  const cells: Cell[] = [];
  const ni = Math.ceil((size * 1.3) / cellW);
  const nj = Math.ceil(size / LINE_HEIGHT);
  const wx = Math.max(open, 0.05);

  for (let j = -nj; j <= nj; j++) {
    for (let i = -ni; i <= ni; i++) {
      const px = i * cellW;
      const py = j * LINE_HEIGHT;
      const ax = Math.abs(px);

      if (i === 0 && Math.abs(py) < size * 0.6) {
        cells.push({ i, j, ch: py < -size * 0.45 ? "'" : "|", color: deep });
        continue;
      }

      const upper = ((ax - size * 0.62 * wx) / (size * 0.62 * wx)) ** 2 + ((py + size * 0.28) / (size * 0.5)) ** 2;
      const lower = ((ax - size * 0.42 * wx) / (size * 0.42 * wx)) ** 2 + ((py - size * 0.38) / (size * 0.36)) ** 2;
      const inside = Math.min(upper, lower);
      if (inside >= 1) continue;

      const density = 1 - inside;
      const ch = WING_RAMP[Math.min(WING_RAMP.length - 1, Math.floor(density * WING_RAMP.length * 1.15))];
      cells.push({ i, j, ch, color: density > 0.55 ? light : density > 0.2 ? mid : deep });
    }
  }
  return cells;
}

function wingOpen(flap: number, gliding: boolean) {
  return gliding ? 0.85 : 0.15 + 0.85 * Math.abs(Math.cos(flap));
}

// Body, wing, tail and wing-stripe tones.
const BIRD_COLORS = [
  ["#d3d8df", "#737a86", "#25282e", "#f7f5ee"], // mockingbird
  ["#c9d4ee", "#36467a", "#141a30", "#e9edf7"], // swallow
  ["#f3c49b", "#5b8fd6", "#22385e", "#a9c8f2"], // bluebird
  ["#e6d3b5", "#8a6a48", "#3b2a1a", "#f1e6d2"], // sparrow
];

function spawnBird(width: number, height: number, onScreen: boolean): Catchable {
  const facing = Math.random() < 0.7 ? 1 : -1;
  const baseY = height * (0.1 + Math.random() * 0.58);
  const offScreenX = facing > 0 ? -70 - Math.random() * width * 0.4 : width + 70 + Math.random() * width * 0.4;
  return {
    kind: "bird",
    facing,
    vx: facing * (45 + Math.random() * 40),
    x: onScreen ? Math.random() * width : offScreenX,
    y: baseY,
    baseY,
    speed: 0,
    size: 44 + Math.random() * 8,
    phase: Math.random() * Math.PI * 2,
    flap: Math.random() * Math.PI * 2,
    seed: Math.random() * 100,
    colors: pick(BIRD_COLORS),
  };
}

// A bird in profile, facing right, in three wingbeats. Row 3 is the body in every frame.
// Masks: w wing, p wing stripe, t tail, b body, e eye, k beak.
const BIRD_FRAMES = {
  up: {
    art: ["   \\\\\\", "    \\\\\\\\", "     \\\\\\\\\\__", " ==--=====( o>", "         `--'"],
    mask: ["   www", "    pppp", "     wwwwwbb", " ttttbbbbbb ek", "         bbbb"],
  },
  glide: {
    art: ["", "    .______.", "   /_====_/ __", " ==--=====( o>", "         `--'"],
    mask: ["", "    wwwwwwww", "   wwppppww bb", " ttttbbbbbb ek", "         bbbb"],
  },
  down: {
    art: ["", "", "          __", " ==--=====( o>", "     ////`--'", "    ////", "   ///"],
    mask: ["", "", "          bb", " ttttbbbbbb ek", "     wwwwbbbb", "    pppp", "   www"],
  },
};
const BIRD_BODY_ROW = 3;
// Every frame is centred on the body so the bird holds still as its wings beat.
const BIRD_WIDTH = BIRD_FRAMES.up.art[BIRD_BODY_ROW].length;
// Characters that point the other way when a bird flies left.
const MIRROR: Record<string, string> = { "\\": "/", "/": "\\", "(": ")", ")": "(", "<": ">", ">": "<", "`": "'", "'": "`" };

// Which wingbeat to draw: flapping birds cycle up, level and down; gliding birds hold their wings level.
function birdFrame(flap: number, gliding: boolean) {
  const lift = Math.sin(flap);
  if (gliding || Math.abs(lift) < 0.35) return BIRD_FRAMES.glide;
  return lift > 0 ? BIRD_FRAMES.up : BIRD_FRAMES.down;
}

// Cells around the bird's centre, mirrored when it flies left (`facing` -1).
function birdCells(frame: { art: string[]; mask: string[] }, colors: string[], facing: number): Cell[] {
  const [light, mid, deep, patch] = colors;
  const tones: Record<string, string> = { w: mid, p: patch, t: deep, b: light, e: deep, k: deep };
  const cells: Cell[] = [];
  frame.art.forEach((line, j) => {
    for (let i = 0; i < line.length; i++) {
      if (line[i] === " ") continue;
      const ch = facing > 0 ? line[i] : (MIRROR[line[i]] ?? line[i]);
      const col = Math.round(i - BIRD_WIDTH / 2);
      cells.push({ i: facing > 0 ? col : -col, j: j - BIRD_BODY_ROW, ch, color: tones[frame.mask[j][i]] });
    }
  });
  return cells;
}

// Core and ray colours for catchable stars.
const STAR_COLORS = [
  ["#fff6c9", "#f4d65e"],
  ["#ffffff", "#9ab8f2"],
  ["#ffe0ec", "#f5a6c6"],
  ["#efe6ff", "#b9a0ec"],
];

function spawnStar(width: number, height: number): Catchable {
  const a = Math.random() * Math.PI * 2;
  const v = 6 + Math.random() * 10;
  const y = Math.random() * height;
  return {
    kind: "star",
    x: Math.random() * width,
    y,
    baseY: y,
    vx: Math.cos(a) * v,
    vy: Math.sin(a) * v,
    speed: 0,
    size: 18 + Math.random() * 14,
    phase: Math.random() * Math.PI * 2,
    flap: 0,
    seed: Math.random() * 100,
    colors: pick(STAR_COLORS),
  };
}

// A twinkling four-point star. `glow` is 0 (dim) to 1 (bright).
function starCells(size: number, glow: number, colors: string[]): Cell[] {
  const [core, ray] = colors;
  const v = Math.max(1, Math.round((size / 13) * (0.55 + 0.45 * glow)));
  const h = Math.round(v * 1.8);
  const cells: Cell[] = [{ i: 0, j: 0, ch: glow > 0.6 ? "@" : "*", color: core }];
  for (let k = 1; k <= v; k++) {
    const ch = k === v ? (k === 1 ? "|" : ":") : "|";
    cells.push({ i: 0, j: -k, ch, color: ray }, { i: 0, j: k, ch, color: ray });
  }
  for (let k = 1; k <= h; k++) {
    const ch = k === h ? "-" : "=";
    cells.push({ i: -k, j: 0, ch: k === h ? "-" : ch, color: k === 1 ? core : ray });
    cells.push({ i: k, j: 0, ch: k === h ? "-" : ch, color: k === 1 ? core : ray });
  }
  if (v >= 2) {
    cells.push(
      { i: -1, j: -1, ch: "\\", color: ray },
      { i: 1, j: 1, ch: "\\", color: ray },
      { i: 1, j: -1, ch: "/", color: ray },
      { i: -1, j: 1, ch: "/", color: ray },
    );
  }
  return cells;
}

// Lightness steps for each kind of surface, darkest first.
const shades = (h: number, s: number, l0: number, l1: number, n = 6) =>
  Array.from({ length: n }, (_, k) => `hsl(${h}, ${s}%, ${l0 + ((l1 - l0) * k) / (n - 1)}%)`);
const EARTH = {
  ocean: shades(214, 62, 16, 58),
  land: shades(108, 38, 14, 52),
  dry: shades(42, 42, 22, 62),
  ice: shades(210, 30, 50, 95),
  cloud: shades(210, 25, 40, 96),
  moon: shades(40, 6, 22, 82),
};

// A sunset over the woods past the meadow, with clouds lit lilac up high and peach from below.
const SKY_STOPS = ["#2c3a6b", "#77679a", "#f2a571"];
const CLOUD_HIGH = shades(255, 32, 68, 97);
const CLOUD_LOW = shades(24, 72, 72, 97);
const PINE_COLORS = ["#16271c", "#1d3324"];
// How puffy the noise must be to draw a cloud. Higher is a clearer sky.
const CLOUD_THRESHOLD = 0.53;

const BG_STARS = ["#ffffff", "#cfdcff", "#fff1c9", "#ffd3e1"];
const LIGHT_DIR = (() => {
  const v = [-0.55, -0.45, 0.7];
  const m = Math.hypot(...v);
  return v.map((x) => x / m);
})();

export function AsciiMeadow() {
  const backRef = useRef<HTMLCanvasElement>(null);
  const frontRef = useRef<HTMLCanvasElement>(null);
  const resetRef = useRef<() => void>(() => {});
  const [progress, setProgress] = useState<Progress | null>(null);
  const [finale, setFinale] = useState(false);

  useEffect(() => {
    const back = backRef.current;
    const front = frontRef.current;
    const ctx = back?.getContext("2d");
    const fctx = front?.getContext("2d");
    if (!back || !front || !ctx || !fctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const font = `${FONT_SIZE}px ui-monospace, Menlo, Monaco, Consolas, monospace`;

    let width = 0;
    let height = 0;
    let cellW = 7;
    let cols = 0;
    let rows = 0;
    // The static fields are padded so there is meadow to reveal when it pans.
    let fieldCols = 0;
    let shade = new Float32Array(0);
    let hue = new Uint8Array(0);
    let variant = new Uint8Array(0);
    let jitter = new Float32Array(0);
    let flower = new Int8Array(0);
    let pollen = new Float32Array(0);
    // Per-frame stamps of butterflies and the cat, in screen cells.
    let overlayChar: (string | null)[] = [];
    let overlayColor: string[] = [];
    let shadow = new Float32Array(0);
    let sky: CanvasGradient | null = null;
    let sunset: CanvasGradient | null = null;
    let fieldStars = new Float32Array(0);
    // Rows of pine at the bottom of the sky, per column, and the character on top of each.
    let pineHeight = new Uint8Array(0);
    let pineTop: string[] = [];

    // Grass palette: 3 green families x 20 lightness steps, drawn in batches by colour.
    const palette = [92, 108, 128].map((h, k) =>
      Array.from({ length: 20 }, (_, l) => `hsl(${h}, ${44 - k * 4}%, ${10 + l * 3.1}%)`),
    );
    const buckets: Bucket[] = [
      ...palette.flat().map((color) => ({ color, xs: [], ys: [], chs: [] })),
      ...FLOWERS.map(({ color }) => ({ color, xs: [], ys: [], chs: [] })),
      { color: "#fff3b0", xs: [], ys: [], chs: [] },
      { color: "#c9b968", xs: [], ys: [], chs: [] },
    ];
    const FLOWER_BUCKET = palette.length * 20;
    const POLLEN_BUCKET = FLOWER_BUCKET + FLOWERS.length;

    let wild: Catchable[] = [];
    let stars: Catchable[] = [];
    let birds: Catchable[] = [];
    const trail: Catchable[] = [];
    // 0 meadow, 1 sky, 2 Earth orbit.
    let level = 0;
    let zoom: { from: number; to: number; t: number } | null = null;
    let finished = false;
    // Seconds the closing quote stays up before zooming home on its own.
    let homeIn = 0;
    const zs: { x: number; y: number; age: number }[] = [];
    let zTimer = 0;
    let catBox = { x: 0, y: 0, w: 0, h: 0 };
    let catAwake = false;

    const pointer = { x: -9999, y: -9999, mouse: false };
    // Eased camera pan (in cells) and wind bias that follow the mouse.
    const camera = { x: 0, y: 0, lean: 0 };

    function sizeCanvas(canvas: HTMLCanvasElement, context: CanvasRenderingContext2D, dpr: number) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.font = font;
      context.textBaseline = "middle";
      context.textAlign = "center";
    }

    function resize() {
      const rect = back!.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      sizeCanvas(back!, ctx!, dpr);
      sizeCanvas(front!, fctx!, dpr);
      cellW = Math.max(5, ctx!.measureText("M").width);
      cols = Math.ceil(width / cellW);
      rows = Math.ceil(height / LINE_HEIGHT);
      sky = ctx!.createLinearGradient(0, 0, 0, height);
      sky.addColorStop(0, SKY);
      sky.addColorStop(1, SOIL);
      sunset = ctx!.createLinearGradient(0, 0, 0, height);
      SKY_STOPS.forEach((color, k) => sunset!.addColorStop(k / (SKY_STOPS.length - 1), color));

      fieldCols = cols + PAN_X * 2 + 2;
      const fieldRows = rows + PAN_Y * 2 + 2;
      const n = cols * rows;
      const fn = fieldCols * fieldRows;
      shade = new Float32Array(fn);
      hue = new Uint8Array(fn);
      variant = new Uint8Array(fn);
      jitter = new Float32Array(fn);
      flower = new Int8Array(fn).fill(-1);
      pollen = new Float32Array(fn).fill(-1);
      overlayChar = new Array(n).fill(null);
      overlayColor = new Array(n).fill("");
      shadow = new Float32Array(n);

      for (let r = 0; r < fieldRows; r++) {
        for (let c = 0; c < fieldCols; c++) {
          const i = r * fieldCols + c;
          // Big soft clumps of dark and light grass, with flowers gathering in the sunny patches.
          const clump = valueNoise(c * 0.045, r * 0.09) * 0.7 + valueNoise(c * 0.16, r * 0.3) * 0.3;
          shade[i] = clump;
          hue[i] = Math.min(2, Math.floor(valueNoise(c * 0.03 + 50, r * 0.06) * 3));
          variant[i] = Math.floor(hash(c, r) * 4);
          jitter[i] = (hash(c + 7, r + 3) - 0.5) * 0.9;
          const bloom = valueNoise(c * 0.08 + 20, r * 0.16 + 9);
          const roll = hash(c + 91, r + 17);
          if (roll < 0.09 * bloom * bloom && clump > 0.4) flower[i] = Math.floor(hash(c, r + 5) * FLOWERS.length);
          else if (roll > 0.994) pollen[i] = hash(c + 3, r) * Math.PI * 2;
        }
      }

      fieldStars = new Float32Array(fn).fill(-1);
      for (let i = 0; i < fn; i++) if (hash(i % fieldCols, Math.floor(i / fieldCols) + 400) > 0.975) fieldStars[i] = hash(i, 9) * 40;

      wild = Array.from({ length: Math.max(3, Math.round(width / 240)) }, () => spawnButterfly(width, height, true));
      stars = Array.from({ length: Math.max(5, Math.round(width / 170)) }, () => spawnStar(width, height));
      birds = Array.from({ length: Math.max(3, Math.round(width / 260)) }, () => spawnBird(width, height, true));

      // A ragged line of pines: each tree is a triangle, and a column takes the tallest tree over it.
      pineHeight = new Uint8Array(cols);
      pineTop = new Array(cols).fill("^");
      for (let p = -6; p < cols + 6; p += 4 + Math.floor(hash(p, 31) * 6)) {
        const treeRows = 4 + Math.floor(hash(p, 37) * 7);
        for (let c = Math.max(0, p - treeRows); c < Math.min(cols, p + treeRows); c++) {
          const h = 2 + treeRows - Math.abs(c - p);
          if (h <= pineHeight[c]) continue;
          pineHeight[c] = h;
          pineTop[c] = c === p ? "^" : c < p ? "/" : "\\";
        }
      }
    }

    function readCovers() {
      const rects: DOMRect[] = [];
      document.querySelectorAll("[data-meadow-cover]").forEach((el) => {
        const r = el.getBoundingClientRect();
        if (r.width > 0 && r.bottom > 0 && r.top < height) rects.push(r);
      });
      return rects;
    }

    function covered(rects: DOMRect[], x: number, y: number) {
      return rects.some((r) => x > r.left && x < r.right && y > r.top && y < r.bottom);
    }

    // Whether the cursor, already leading a trail with room to grow, is touching something at (x, y).
    function withinReach(rects: DOMRect[], x: number, y: number, radius: number) {
      return (
        pointer.mouse &&
        trail.length > 0 &&
        trail.length < MAX_TRAIL &&
        Math.hypot(x - pointer.x, y - pointer.y) < radius &&
        !covered(rects, x, y)
      );
    }

    function wind(x: number, y: number, t: number) {
      const ripple = Math.sin(x * 0.045 - t * 1.4 + y * 0.02) * 0.5 + Math.sin(x * 0.11 + y * 0.07 - t * 2.3) * 0.25;
      // A slow gust sweeping across the meadow from left to right.
      const g = Math.sin(x * 0.012 - y * 0.004 - t * 0.55);
      const gust = Math.max(0, g) ** 3;
      return { lean: ripple * 0.55 + gust * 1.4, gust };
    }

    function updateCamera(dt: number) {
      const active = pointer.x > -9999;
      // Panning opposite the mouse makes the meadow feel like it sits below the page.
      const tx = active ? -(pointer.x / width - 0.5) * 2 * PAN_X : 0;
      const ty = active ? -(pointer.y / height - 0.5) * 2 * PAN_Y : 0;
      const tl = active ? (pointer.x / width - 0.5) * 0.8 : 0;
      const ease = 1 - Math.exp(-dt * 2.5);
      camera.x += (tx - camera.x) * ease;
      camera.y += (ty - camera.y) * ease;
      camera.lean += (tl - camera.lean) * ease;
    }

    function stamp(c: number, r: number, ch: string, color: string) {
      if (c < 0 || r < 0 || c >= cols || r >= rows) return;
      overlayChar[r * cols + c] = ch;
      overlayColor[r * cols + c] = color;
    }

    function stampCat(rects: DOMRect[], dt: number) {
      // Napping in the grass to the left of the cards, where it is easy to miss.
      const artW = Math.max(...CAT.map((line) => line.length));
      const gutter = (width - 860) / 2;
      const x = Math.max(cellW * 2, gutter - artW * cellW - 24) + camera.x * cellW;
      const y = height - (CAT.length + 3) * LINE_HEIGHT + camera.y * LINE_HEIGHT;
      const c0 = Math.round(x / cellW);
      const r0 = Math.round(y / LINE_HEIGHT);
      catBox = { x: c0 * cellW, y: r0 * LINE_HEIGHT, w: artW * cellW, h: CAT.length * LINE_HEIGHT };

      const hovered =
        pointer.x > catBox.x && pointer.x < catBox.x + catBox.w && pointer.y > catBox.y - 10 && pointer.y < catBox.y + catBox.h;
      catAwake = hovered && !covered(rects, pointer.x, pointer.y);

      CAT.forEach((line, j) => {
        const art = catAwake && j === 1 ? line.replace("-.-", "-.o") : line;
        for (let i = 0; i < art.length; i++) {
          const kind = CAT_MASK[j][i] as keyof typeof CAT_COLORS | " ";
          if (kind === " ") continue;
          // Grass grows in front of the bottom of the cat, but not over its white paws.
          if (j === CAT.length - 1 && kind !== "w" && hash(i, 7) < 0.4) continue;
          if (kind === "f") stamp(c0 + i, r0 + j, (i + j) % 2 ? "." : " ", CAT_COLORS.f);
          else stamp(c0 + i, r0 + j, art[i], art[i] === "o" ? CAT_COLORS.open : CAT_COLORS[kind]);
        }
      });

      // Little z's drift up from the cat's head while it sleeps.
      zTimer += dt;
      if (!catAwake && zTimer > 2.4) {
        zTimer = 0;
        zs.push({ x: catBox.x + (CAT_HEAD_COL + 6) * cellW, y: catBox.y - 4, age: 0 });
      }
      for (const z of zs) {
        z.age += dt;
        z.y -= 9 * dt;
        z.x += (5 + Math.sin(z.age * 3) * 6) * dt;
      }
      while (zs.length && zs[0].age > 3.2) zs.shift();
    }

    function updateWild(rects: DOMRect[], t: number, dt: number, live: boolean) {
      for (const b of wild) {
        // Drift right, bob, and wander a little.
        b.x += b.speed * dt;
        b.y = b.baseY + Math.sin(t * 1.3 + b.phase) * 14 + (valueNoise(t * 0.3 + b.seed, b.seed) - 0.5) * 40;
        if (b.x > width + 50) Object.assign(b, spawnButterfly(width, height, false));
        b.flap += dt * (Math.sin(t * 0.8 + b.seed) > 0.75 ? 2 : 13 + Math.sin(t + b.seed) * 3);

        // Touching a visible butterfly with the cursor adds it to the end of the trail.
        const bx = b.x + camera.x * cellW * 1.3;
        const by = b.y + camera.y * LINE_HEIGHT * 1.3;
        if (live && withinReach(rects, bx, by, b.size * 0.9)) {
          trail.push({ ...b, x: bx, y: by });
          Object.assign(b, spawnButterfly(width, height, false));
          caught();
        }
      }
    }

    function stampWild(t: number) {
      shadow.fill(0);
      for (const b of wild) {
        const bx = b.x + camera.x * cellW * 1.3;
        const by = b.y + camera.y * LINE_HEIGHT * 1.3;
        const open = wingOpen(b.flap, Math.sin(t * 0.8 + b.seed) > 0.75);
        const c0 = Math.round(bx / cellW - 0.5);
        const r0 = Math.round(by / LINE_HEIGHT - 0.5);
        for (const cell of butterflyCells(b.size, open, b.colors, cellW)) stamp(c0 + cell.i, r0 + cell.j, cell.ch, cell.color);

        // A soft shadow on the grass below and behind.
        const s = b.size;
        const sx = bx - 10;
        const sy = by + s * 1.8;
        const sc0 = Math.max(0, Math.floor((sx - s) / cellW));
        const sc1 = Math.min(cols - 1, Math.ceil((sx + s) / cellW));
        const sr0 = Math.max(0, Math.floor((sy - s * 0.5) / LINE_HEIGHT));
        const sr1 = Math.min(rows - 1, Math.ceil((sy + s * 0.5) / LINE_HEIGHT));
        for (let r = sr0; r <= sr1; r++) {
          for (let c = sc0; c <= sc1; c++) {
            const nx = ((c + 0.5) * cellW - sx) / (s * open + 4);
            const ny = ((r + 0.5) * LINE_HEIGHT - sy) / (s * 0.45);
            const fall = 1 - (nx * nx + ny * ny);
            if (fall > 0) shadow[r * cols + c] = Math.max(shadow[r * cols + c], fall * 0.6);
          }
        }
      }
    }

    function report() {
      // The hero hint reads this to say what to catch next.
      // The portfolio hides itself while we are up in the sky or out in space (see globals.css).
      document.documentElement.dataset.level = finished ? "done" : String(level);
      const zooming = zoom
        ? zoom.to === 0
          ? "back home\u2026"
          : zoom.to === 1
            ? "up to the sky\u2026"
            : "zooming out\u2026"
        : null;
      setProgress(trail.length || zooming ? { level, n: trail.length, goal: GOALS[level], zooming } : null);
    }

    function caught() {
      report();
      if (zoom || trail.length < GOALS[level]) return;
      if (level < 2) {
        // On to the next, bigger world. The trail drifts off and something new lands on the cursor.
        zoom = { from: level, to: level + 1, t: 0 };
        level += 1;
        trail.length = 0;
        report();
      } else if (!finished) {
        finished = true;
        homeIn = 9;
        setFinale(true);
        report();
      }
    }

    resetRef.current = () => {
      setFinale(false);
      if (level === 0 || zoom) return;
      zoom = { from: level, to: 0, t: 0 };
      level = 0;
      finished = false;
      trail.length = 0;
      report();
    };

    function drawMeadow(t: number, dt: number, rects: DOMRect[], live: boolean) {
      ctx!.fillStyle = sky ?? SOIL;
      ctx!.fillRect(0, 0, width, height);
      updateWild(rects, t, dt, live);
      overlayChar.fill(null);
      stampCat(rects, dt);
      stampWild(t);

      for (const bucket of buckets) {
        bucket.xs.length = 0;
        bucket.ys.length = 0;
        bucket.chs.length = 0;
      }
      const push = (k: number, x: number, y: number, ch: string) => {
        buckets[k].xs.push(x);
        buckets[k].ys.push(y);
        buckets[k].chs.push(ch);
      };

      // Vertical pan is uniform; horizontal pan grows toward the bottom rows, which read as closer.
      const panY = camera.y + PAN_Y;
      const rowShift = Math.floor(panY);
      const offY = (panY - rowShift) * LINE_HEIGHT;

      for (let r = 0; r < rows; r++) {
        const y = (r + 0.5) * LINE_HEIGHT - offY;
        const spans: Span[] = [];
        for (const rect of rects) if (y > rect.top && y < rect.bottom) spans.push([rect.left, rect.right]);
        const panX = camera.x * (0.45 + 0.55 * (r / rows)) + PAN_X;
        const colShift = Math.floor(panX);
        const offX = (panX - colShift) * cellW;
        const fieldRow = (r + rowShift) * fieldCols + colShift;
        // Distant rows are hazier and brighter, like the far side of the field.
        const haze = (1 - r / rows) * 0.14;

        for (let c = 0; c < cols; c++) {
          const x = (c + 0.5) * cellW - offX;
          if (spans.length && spans.some(([l, rt]) => x > l && x < rt)) continue;
          const i = fieldRow + c;
          const o = r * cols + c;

          const over = overlayChar[o];
          if (over) {
            ctx!.fillStyle = overlayColor[o];
            ctx!.fillText(over, (c + 0.5) * cellW, (r + 0.5) * LINE_HEIGHT);
            continue;
          }

          // Wind is sampled in meadow space so the waves travel with the grass as it pans.
          let { lean, gust } = wind((c + colShift) * cellW, (r + rowShift) * LINE_HEIGHT, t);
          lean += jitter[i] + camera.lean;
          // Grass parts around the cursor.
          const px = x - pointer.x;
          const py = y - pointer.y;
          const pd = px * px + py * py;
          if (pd < 4900) lean += Math.sign(px) * (1 - pd / 4900) * 1.6;

          if (flower[i] >= 0) {
            const f = FLOWERS[flower[i]];
            push(FLOWER_BUCKET + flower[i], x + lean * 1.5, y, f.chars[gust > 0.4 ? 1 : 0]);
            continue;
          }
          if (pollen[i] >= 0) {
            const tw = Math.sin(t * 2.2 + pollen[i]);
            if (tw > 0.2) {
              push(POLLEN_BUCKET + (tw > 0.8 ? 0 : 1), x, y, tw > 0.8 ? "+" : ".");
              continue;
            }
          }

          const slot = Math.max(0, Math.min(BLADES.length - 1, Math.floor(((lean + 1.5) / 3) * BLADES.length)));
          const light =
            shade[i] * 0.8 + gust * 0.35 + haze + (hash(c + colShift, r + rowShift) - 0.5) * 0.25 - shadow[o];
          const level = Math.max(0, Math.min(19, Math.floor(light * 20)));
          if (level < 2) continue;
          push(hue[i] * 20 + level, x, y, BLADES[slot][variant[i]]);
        }
      }

      for (const bucket of buckets) {
        if (!bucket.xs.length) continue;
        ctx!.fillStyle = bucket.color;
        for (let k = 0; k < bucket.xs.length; k++) ctx!.fillText(bucket.chs[k], bucket.xs[k], bucket.ys[k]);
      }

      ctx!.fillStyle = CAT_COLORS.w;
      if (catAwake) {
        ctx!.fillText("mrrp?", catBox.x + (CAT_HEAD_COL + 4) * cellW, catBox.y - LINE_HEIGHT);
      }
      const alpha = ctx!.globalAlpha;
      for (const z of zs) {
        if (covered(rects, z.x, z.y)) continue;
        ctx!.globalAlpha = alpha * Math.max(0, 1 - z.age / 3.2);
        ctx!.fillText(z.age > 1.4 ? "Z" : "z", z.x, z.y);
      }
      ctx!.globalAlpha = alpha;
    }

    // ---------- Earth orbit ----------

    // Earth, lit from the upper left, with drifting clouds and city lights on the night side.
    function earthCell(dx: number, dy: number, R: number, t: number) {
      const nx = dx / R;
      const ny = dy / R;
      const d2 = nx * nx + ny * ny;
      if (d2 >= 1) {
        if (d2 < 1.1 && hash(Math.round(dx), Math.round(dy)) > 0.55) return { ch: ".", color: "#5d8fe0" };
        return null;
      }
      const nz = Math.sqrt(1 - d2);
      const lum = nx * LIGHT_DIR[0] + ny * LIGHT_DIR[1] + nz * LIGHT_DIR[2];
      const lon = Math.atan2(nx, nz) + t * 0.12;
      const lat = Math.asin(ny);
      const cl = lon + t * 0.05;
      const land =
        valueNoise(Math.cos(lon) * 1.7 + 10, Math.sin(lon) * 1.7 + lat * 2.4) * 0.65 +
        valueNoise(Math.cos(lon) * 4 + 3, Math.sin(lon) * 4 + lat * 6) * 0.35;
      const cloud = valueNoise(Math.cos(cl) * 2.6 + 40, Math.sin(cl) * 2.6 + lat * 4);
      const isLand = land > 0.53;

      if (lum < 0.06) {
        if (isLand && hash(Math.round(lon * 60), Math.round(lat * 60)) > 0.86) return { ch: ".", color: "#ffd98a" };
        return { ch: ".", color: "#0b1530" };
      }
      const surface =
        Math.abs(lat) > 1.15 ? EARTH.ice : cloud > 0.72 ? EARTH.cloud : isLand ? (land > 0.66 ? EARTH.dry : EARTH.land) : EARTH.ocean;
      const l = Math.min(0.999, lum);
      return { ch: RAMP[1 + Math.floor(l * (RAMP.length - 1))] ?? "@", color: surface[Math.floor(l * surface.length)] };
    }

    function moonCell(dx: number, dy: number, R: number) {
      const nx = dx / R;
      const ny = dy / R;
      const d2 = nx * nx + ny * ny;
      if (d2 >= 1) return null;
      const nz = Math.sqrt(1 - d2);
      const crater = valueNoise(nx * 4 + 70, ny * 4) > 0.62 ? 0.7 : 1;
      const lum = Math.max(0, nx * LIGHT_DIR[0] + ny * LIGHT_DIR[1] + nz * LIGHT_DIR[2]) * crater;
      if (lum < 0.05) return { ch: ".", color: "#1c1c22" };
      const l = Math.min(0.999, lum);
      return { ch: RAMP[1 + Math.floor(l * (RAMP.length - 1))] ?? "@", color: EARTH.moon[Math.floor(l * EARTH.moon.length)] };
    }

    function updateStars(rects: DOMRect[], t: number, dt: number, live: boolean) {
      for (const s of stars) {
        s.x += (s.vx ?? 0) * dt;
        s.y += (s.vy ?? 0) * dt;
        if (s.x < -60) s.x = width + 50;
        if (s.x > width + 60) s.x = -50;
        if (s.y < -60) s.y = height + 50;
        if (s.y > height + 60) s.y = -50;

        const sx = s.x + camera.x * cellW * 1.3;
        const sy = s.y + camera.y * LINE_HEIGHT * 1.3;
        if (live && withinReach(rects, sx, sy, s.size * 0.9)) {
          trail.push({ ...s, x: sx, y: sy });
          Object.assign(s, spawnStar(width, height));
          // New stars fade in from the edge rather than popping up under the cursor.
          s.x = Math.random() < 0.5 ? -40 : width + 40;
          caught();
        }
      }
    }

    function drawStarAt(context: CanvasRenderingContext2D, s: Catchable, x: number, y: number, t: number, rects: DOMRect[]) {
      const glow = 0.5 + 0.5 * Math.sin(t * 3 + s.seed);
      for (const cell of starCells(s.size, glow, s.colors)) {
        const px = x + cell.i * cellW;
        const py = y + cell.j * LINE_HEIGHT;
        if (rects.length && covered(rects, px, py)) continue;
        context.fillStyle = cell.color;
        context.fillText(cell.ch, px, py);
      }
    }

    // Characters are drawn in batches by colour, since switching fillStyle for every one is slow.
    const colorBuckets = new Map<string, Bucket>();

    function clearBuckets() {
      for (const b of colorBuckets.values()) {
        b.xs.length = 0;
        b.ys.length = 0;
        b.chs.length = 0;
      }
    }

    function put(color: string, x: number, y: number, ch: string) {
      let b = colorBuckets.get(color);
      if (!b) colorBuckets.set(color, (b = { color, xs: [], ys: [], chs: [] }));
      b.xs.push(x);
      b.ys.push(y);
      b.chs.push(ch);
    }

    function flushBuckets() {
      for (const b of colorBuckets.values()) {
        if (!b.xs.length) continue;
        ctx!.fillStyle = b.color;
        for (let k = 0; k < b.xs.length; k++) ctx!.fillText(b.chs[k], b.xs[k], b.ys[k]);
      }
    }

    function drawEarth(t: number, dt: number, rects: DOMRect[], live: boolean) {
      const grad = ctx!.createRadialGradient(width / 2, height / 2, 0, width / 2, height / 2, Math.max(width, height) * 0.75);
      grad.addColorStop(0, "#0b1230");
      grad.addColorStop(1, SPACE);
      ctx!.fillStyle = grad;
      ctx!.fillRect(0, 0, width, height);

      updateStars(rects, t, dt, live);
      clearBuckets();

      const cx = width / 2 + camera.x * cellW * 1.2;
      const cy = height / 2 + camera.y * LINE_HEIGHT * 1.2;
      const R = Math.min(width, height) * 0.36;
      const ma = t * 0.22;
      const mx = cx + Math.cos(ma) * R * 1.8;
      const my = cy + Math.sin(ma) * R * 0.42;
      const mR = R * 0.26;
      const moonFront = Math.sin(ma) > 0;

      const panY = camera.y * 0.4 + PAN_Y;
      const rowShift = Math.floor(panY);
      for (let r = 0; r < rows; r++) {
        const y = (r + 0.5) * LINE_HEIGHT;
        const spans: Span[] = [];
        for (const rect of rects) if (y > rect.top && y < rect.bottom) spans.push([rect.left, rect.right]);
        const colShift = Math.floor(camera.x * 0.4 + PAN_X);
        const fieldRow = (r + rowShift) * fieldCols + colShift;

        for (let c = 0; c < cols; c++) {
          const x = (c + 0.5) * cellW;
          if (spans.length && spans.some(([l, rt]) => x > l && x < rt)) continue;

          const moon = moonCell(x - mx, y - my, mR);
          const hit = moonFront && moon ? moon : (earthCell(x - cx, y - cy, R, t) ?? moon);
          if (hit) {
            put(hit.color, x, y, hit.ch);
            continue;
          }

          const ph = fieldStars[fieldRow + c];
          if (ph >= 0) {
            const tw = Math.sin(t * 1.7 + ph);
            if (tw > -0.3) put(BG_STARS[Math.floor(ph) % BG_STARS.length], x, y, tw > 0.85 ? "+" : tw > 0.3 ? "*" : ".");
          }
        }
      }

      flushBuckets();
      for (const s of stars) drawStarAt(ctx!, s, s.x + camera.x * cellW * 1.3, s.y + camera.y * LINE_HEIGHT * 1.3, t, rects);
    }

    // ---------- Sky ----------

    function updateBirds(t: number, dt: number, live: boolean) {
      for (const b of birds) {
        b.x += (b.vx ?? 0) * dt;
        b.y = b.baseY + Math.sin(t * 0.9 + b.phase) * 16 + (valueNoise(t * 0.25 + b.seed, b.seed) - 0.5) * 36;
        const flewOff = (b.facing ?? 1) > 0 ? b.x > width + 80 : b.x < -80;
        if (flewOff) Object.assign(b, spawnBird(width, height, false));
        b.flap += dt * 9;

        const bx = b.x + camera.x * cellW * 1.3;
        const by = b.y + camera.y * LINE_HEIGHT * 1.3;
        if (live && withinReach([], bx, by, b.size * 0.9)) {
          trail.push({ ...b, x: bx, y: by });
          Object.assign(b, spawnBird(width, height, false));
          caught();
        }
      }
    }

    function drawBird(context: CanvasRenderingContext2D, b: Catchable, x: number, y: number, gliding: boolean) {
      for (const cell of birdCells(birdFrame(b.flap, gliding), b.colors, b.facing ?? 1)) {
        context.fillStyle = cell.color;
        context.fillText(cell.ch, x + cell.i * cellW, y + cell.j * LINE_HEIGHT);
      }
    }

    function drawSky(t: number, dt: number, live: boolean) {
      ctx!.fillStyle = sunset ?? SKY_STOPS[0];
      ctx!.fillRect(0, 0, width, height);
      updateBirds(t, dt, live);
      clearBuckets();

      const sunX = width * 0.74 + camera.x * cellW * 0.3;
      const sunY = height * 0.84 + camera.y * LINE_HEIGHT * 0.3;
      const sunR = Math.min(width, height) * 0.1;
      // Clouds drift slowly to the right and shift a little with the mouse.
      const cloudShift = t * 1.5 - camera.x * 0.6;
      const rowShift = Math.floor(camera.y * 0.4 + PAN_Y);
      const colShift = Math.floor(camera.x * 0.4 + PAN_X);

      for (let r = 0; r < rows; r++) {
        const y = (r + 0.5) * LINE_HEIGHT;
        const depth = r / rows;
        const cloudShades = depth < 0.5 ? CLOUD_HIGH : CLOUD_LOW;
        // Clouds fill most of the sky, thinning out toward the very top and the treeline.
        const band = 1 - Math.min(1, Math.abs(depth - 0.42) * 1.6);

        for (let c = 0; c < cols; c++) {
          const x = (c + 0.5) * cellW;
          const rowsFromBottom = rows - r;
          if (rowsFromBottom <= pineHeight[c]) {
            const ch = rowsFromBottom === pineHeight[c] ? pineTop[c] : hash(c, r) > 0.5 ? "#" : "%";
            put(PINE_COLORS[(c + r) % 2], x, y, ch);
            continue;
          }

          const cc = c - cloudShift;
          const puff = valueNoise(cc * 0.035, r * 0.11) * 0.7 + valueNoise(cc * 0.1 + 30, r * 0.28) * 0.3;
          const cloud = puff * (0.6 + 0.6 * band);
          if (cloud > CLOUD_THRESHOLD) {
            // Soft characters only, so even the thickest part of a cloud stays fluffy.
            const l = Math.min(0.999, (cloud - CLOUD_THRESHOLD) / 0.22);
            put(cloudShades[Math.floor(l * cloudShades.length)], x, y, RAMP[1 + Math.floor(l * 6)]);
            continue;
          }

          const sun = Math.hypot(x - sunX, y - sunY) / sunR;
          if (sun < 1) {
            put(sun < 0.6 ? "#fff3cf" : "#ffd98a", x, y, sun < 0.6 ? "@" : "#");
            continue;
          }
          if (sun < 1.7 && hash(c, r + 7) > 0.55) {
            put("#ffc98a", x, y, ".");
            continue;
          }

          // The first stars come out up high.
          if (depth < 0.3) {
            const ph = fieldStars[(r + rowShift) * fieldCols + c + colShift];
            if (ph >= 0 && Math.sin(t * 1.7 + ph) > 0.2) put(BG_STARS[0], x, y, ".");
          }
        }
      }
      flushBuckets();

      for (const b of birds) {
        const gliding = Math.sin(t * 0.7 + b.seed) > 0.55;
        drawBird(ctx!, b, b.x + camera.x * cellW * 1.3, b.y + camera.y * LINE_HEIGHT * 1.3, gliding);
      }
    }

    function drawScene(kind: number, t: number, dt: number, rects: DOMRect[], live: boolean) {
      if (kind === 0) drawMeadow(t, dt, rects, live);
      else if (kind === 1) drawSky(t, dt, live);
      else drawEarth(t, dt, rects, live);
    }

    // Scale the canvas about the centre of the screen.
    function zoomAbout(scale: number) {
      ctx!.translate(width / 2, height / 2);
      ctx!.scale(scale, scale);
      ctx!.translate(-width / 2, -height / 2);
    }

    function drawBack(t: number, dt: number) {
      updateCamera(dt);
      if (!zoom) {
        // Up in the sky and out in space the portfolio is hidden, so nothing covers the scene.
        drawScene(level, t, dt, level === 0 ? readCovers() : [], true);
        if (finished && (homeIn -= dt) <= 0) resetRef.current();
        return;
      }

      zoom.t += dt;
      const p = Math.min(1, zoom.t / ZOOM_SECONDS);
      const e = p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2;
      ctx!.fillStyle = SPACE;
      ctx!.fillRect(0, 0, width, height);

      if (zoom.from + zoom.to === 1) {
        // The sky sits right above the meadow, so the camera tilts between them: looking up, the meadow drops away below.
        const down = zoom.to === 1 ? 1 : -1;
        ctx!.save();
        ctx!.translate(0, down * e * height);
        drawScene(zoom.from, t, dt, [], false);
        ctx!.restore();
        ctx!.save();
        ctx!.translate(0, -down * (1 - e) * height);
        drawScene(zoom.to, t, dt, [], false);
        ctx!.restore();
      } else {
        // Zooming out, the old world shrinks into the middle of the new one as it pulls into view.
        const k = zoom.to > zoom.from ? 7 : 1 / 7;
        ctx!.save();
        zoomAbout(1 + (1 / k - 1) * e);
        ctx!.globalAlpha = 1 - e;
        drawScene(zoom.from, t, dt, [], false);
        ctx!.restore();
        ctx!.save();
        zoomAbout(k + (1 - k) * e);
        ctx!.globalAlpha = e;
        drawScene(zoom.to, t, dt, [], false);
        ctx!.restore();
      }
      if (p >= 1) {
        zoom = null;
        report();
      }
    }

    function drawFront(t: number, dt: number) {
      fctx!.clearRect(0, 0, width, height);
      // Arriving somewhere new, a bird (or a star) lands on the cursor to start the next collection.
      if (!trail.length && level > 0 && !zoom && pointer.mouse && pointer.x > -9999) {
        const first = level === 1 ? { ...spawnBird(width, height, true), size: 46 } : { ...spawnStar(width, height), size: 24 };
        trail.push({ ...first, x: pointer.x, y: pointer.y });
        report();
      }
      if (!trail.length) return;

      // The first butterfly rides just off the cursor; each one after follows the one ahead.
      trail.forEach((b, k) => {
        const lead = k === 0 ? { x: pointer.x + 18, y: pointer.y - 16, size: 0 } : trail[k - 1];
        const gap = k === 0 ? 0 : (lead.size + b.size) * 0.85;
        const dx = lead.x - b.x;
        const dy = lead.y - b.y;
        const d = Math.hypot(dx, dy);
        if (d > gap && pointer.x > -9999) {
          const pull = ((d - gap) / (d || 1)) * (1 - Math.exp(-dt * (k === 0 ? 14 : 9)));
          b.x += dx * pull;
          b.y += dy * pull;
        }
        // Birds turn to face the way the trail is heading.
        if (b.kind === "bird" && Math.abs(dx) > 6) b.facing = Math.sign(dx);
        b.flap += dt * (13 + Math.sin(t + b.seed) * 3);
      });

      // Draw from the tail forward so the leader sits on top.
      fctx!.shadowColor = "rgba(20, 30, 15, 0.35)";
      fctx!.shadowBlur = 2;
      for (let k = trail.length - 1; k >= 0; k--) {
        const b = trail[k];
        const bob = Math.sin(t * 2 + b.seed) * 3;
        if (b.kind === "star") {
          drawStarAt(fctx!, b, b.x, b.y + bob, t, []);
          continue;
        }
        if (b.kind === "bird") {
          drawBird(fctx!, b, b.x, b.y + bob, false);
          continue;
        }
        for (const cell of butterflyCells(b.size, wingOpen(b.flap, false), b.colors, cellW)) {
          fctx!.fillStyle = cell.color;
          fctx!.fillText(cell.ch, b.x + cell.i * cellW, b.y + bob + cell.j * LINE_HEIGHT);
        }
      }
      fctx!.shadowBlur = 0;
    }

    resize();

    let raf = 0;
    let last = performance.now();
    let elapsed = 0;
    const frameMs = 1000 / FPS;

    function loop(now: number) {
      raf = requestAnimationFrame(loop);
      const delta = now - last;
      if (delta < frameMs) return;
      last = now;
      const dt = Math.min(delta / 1000, 0.1);
      elapsed += dt;
      drawBack(elapsed, dt);
      drawFront(elapsed, dt);
    }

    if (reducedMotion) drawBack(4, 0);
    else raf = requestAnimationFrame(loop);

    const resizeObserver = new ResizeObserver(() => {
      resize();
      if (reducedMotion) drawBack(4, 0);
    });
    resizeObserver.observe(back);

    function onMove(e: PointerEvent) {
      pointer.x = e.clientX;
      pointer.y = e.clientY;
      pointer.mouse = e.pointerType === "mouse";
      // A butterfly lands on the cursor the first time a mouse moves over the page.
      if (pointer.mouse && !trail.length && level === 0 && !zoom && !reducedMotion) {
        trail.push({ ...spawnButterfly(width, height, true), x: e.clientX, y: e.clientY, size: 24 });
        report();
      }
    }
    function onLeave() {
      pointer.x = -9999;
      pointer.y = -9999;
    }
    window.addEventListener("pointermove", onMove);
    document.documentElement.addEventListener("pointerleave", onLeave);

    return () => {
      delete document.documentElement.dataset.level;
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      window.removeEventListener("pointermove", onMove);
      document.documentElement.removeEventListener("pointerleave", onLeave);
    };
  }, []);

  return (
    <>
      <canvas
        ref={backRef}
        className="pointer-events-none fixed inset-x-0 top-0 -z-10 block h-lvh w-full"
        style={{ background: SOIL }}
        aria-hidden="true"
      />
      <canvas
        ref={frontRef}
        className="pointer-events-none fixed inset-x-0 top-0 z-[60] block h-lvh w-full"
        aria-hidden="true"
      />

      {progress && (
        <p className="pointer-events-none fixed bottom-4 right-4 z-[61] rounded-full bg-[#fdf8e4]/90 px-4 py-1.5 font-mono text-[11px] text-[#7a6a4f] shadow-[0_6px_20px_rgba(5,15,5,0.35)]">
          {progress.zooming ??
            `${LEVEL_NAMES[progress.level]} ${Math.min(progress.n, progress.goal)} / ${progress.goal}`}
        </p>
      )}

      {progress && progress.level > 0 && !progress.zooming && !finale && (
        <button
          type="button"
          onClick={() => resetRef.current()}
          className="fixed bottom-4 left-4 z-[61] rounded-full bg-[#fdf8e4]/90 px-4 py-1.5 font-mono text-[11px] text-[#7a6a4f] shadow-[0_6px_20px_rgba(5,15,5,0.35)] transition-colors hover:text-[#2fa8c9]"
        >
          &larr; back to the meadow
        </button>
      )}

      {finale && (
        <div className="fixed inset-0 z-[70] flex flex-col items-center justify-center bg-[#03040a]/45 px-4">
          <div className="dialogue fade-in w-full max-w-[560px] px-8 pb-12 pt-10 text-center sm:px-12">
            <p className="dialogue-name">the universe</p>
            <p className="font-display text-[26px] leading-snug text-[#7a6a4f] sm:text-[30px]">
              We are so small in this world, but we still{" "}
              <span className="text-[#2fa8c9]">make a difference</span>.
            </p>
            <span aria-hidden className="dialogue-caret" />
          </div>
          <div className="dialogue fade-in -mt-3 ml-auto mr-2 flex flex-col gap-0.5 px-7 py-4 [animation-delay:0.6s] sm:mr-[calc(50%-260px)]">
            <button
              type="button"
              onClick={() => resetRef.current()}
              className="group flex items-center gap-2 px-2 py-0.5 text-left text-[15px] font-semibold text-[#7a6a4f] hover:text-[#2fa8c9]"
            >
              <span aria-hidden className="text-[#f2c230] opacity-0 group-hover:opacity-100">&#9654;</span>
              Back to the meadow
            </button>
          </div>
        </div>
      )}
    </>
  );
}
