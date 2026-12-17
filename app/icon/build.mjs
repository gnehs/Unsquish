// Generates the layered SVGs and icon.json for Unsquish.icon (open the result in Icon Composer).
// Concept: a play triangle with four arrows pushing out from the corners: a video, scaled up.
// The arrows sit in a translucent group behind the play triangle, so the triangle reads first.
import { mkdirSync, rmSync, writeFileSync } from 'node:fs'

const OUT = new URL('./Unsquish.icon/', import.meta.url).pathname
const C = 512

const svg = (body) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">\n${body}\n</svg>\n`

// A convex polygon, its points in clockwise order on screen, with every corner rounded to radius r.
const roundedPolygon = (points, r) => {
  const n = points.length
  const unit = ([x, y]) => [x / Math.hypot(x, y), y / Math.hypot(x, y)]
  const corners = points.map((p, i) => {
    const toPrev = unit([points[(i + n - 1) % n][0] - p[0], points[(i + n - 1) % n][1] - p[1]])
    const toNext = unit([points[(i + 1) % n][0] - p[0], points[(i + 1) % n][1] - p[1]])
    const angle = Math.acos(toPrev[0] * toNext[0] + toPrev[1] * toNext[1])
    const d = r / Math.tan(angle / 2)
    return {
      from: [p[0] + toPrev[0] * d, p[1] + toPrev[1] * d],
      to: [p[0] + toNext[0] * d, p[1] + toNext[1] * d],
    }
  })
  return (
    corners
      .map(({ from, to }, i) => `${i ? 'L' : 'M'}${from[0]} ${from[1]}A${r} ${r} 0 0 1 ${to[0]} ${to[1]}`)
      .join('') + 'z'
  )
}

// Play triangle with all three corners rounded, nudged right of center so it reads centered.
const LEFT = 410
const RIGHT = 668
const HALF = 150
const play = roundedPolygon(
  [
    [LEFT, C - HALF],
    [RIGHT, C],
    [LEFT, C + HALF],
  ],
  34,
)

// Corner arrows: each an L-shaped head at (C ± R, C ± R) with arms ARM long, and a diagonal shaft SHAFT long.
const R = 316
const ARM = 128
const SHAFT = 122
const STROKE = 68
const arrow = (sx, sy) => {
  const x = C + sx * R
  const y = C + sy * R
  return `M${x} ${y - sy * ARM}V${y}H${x - sx * ARM}M${x} ${y}L${x - sx * SHAFT} ${y - sy * SHAFT}`
}
const arrows = [arrow(-1, -1), arrow(1, -1), arrow(-1, 1), arrow(1, 1)].join('')

const PURPLE = 'display-p3:0.55000,0.32000,1.00000,1.00000'
const LAVENDER = 'display-p3:0.90000,0.85000,1.00000,1.00000'
const LILAC = 'display-p3:0.75000,0.62000,1.00000,1.00000'
const WHITE = 'extended-gray:1.00000,1.00000'
const GRAPHITE = 'extended-gray:0.16000,1.00000'
// Light: white play and lavender arrows on purple. Dark: lilac play and white arrows on graphite.
const byAppearance = (light, dark, key = 'solid') => [
  { value: { [key]: light } },
  { appearance: 'dark', value: { [key]: dark } },
]
const layer = (name, light, dark) => ({
  'image-name': `${name}.svg`,
  name,
  glass: true,
  'fill-specializations': byAppearance(light, dark),
})
const group = (layers, translucency) => ({
  layers,
  shadow: { kind: 'neutral', opacity: 0.5 },
  translucency: { enabled: translucency > 0, value: translucency },
})

const doc = {
  'fill-specializations': byAppearance(PURPLE, GRAPHITE, 'automatic-gradient'),
  groups: [group([layer('play', WHITE, LILAC)], 0), group([layer('arrows', LAVENDER, WHITE)], 0.3)],
  'supported-platforms': { circles: ['watchOS'], squares: 'shared' },
}

rmSync(OUT, { recursive: true, force: true })
mkdirSync(OUT + 'Assets', { recursive: true })
writeFileSync(OUT + 'Assets/play.svg', svg(`<path fill="#fff" d="${play}"/>`))
writeFileSync(
  OUT + 'Assets/arrows.svg',
  svg(
    `<path fill="none" stroke="#fff" stroke-width="${STROKE}" stroke-linecap="round" stroke-linejoin="round" d="${arrows}"/>`,
  ),
)
writeFileSync(OUT + 'icon.json', JSON.stringify(doc, null, 2) + '\n')
