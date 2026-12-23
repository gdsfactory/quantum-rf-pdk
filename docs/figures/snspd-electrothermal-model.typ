#import "@preview/cetz:0.4.2"
#import "style.typ": (
  blue, body-font, dark-blue, heading-font, ink, light-blue, muted, paper,
)

#set page(width: 158mm, height: 64mm, margin: 3mm, fill: white)
#set text(font: body-font, fill: ink)
#show math.equation: set text(font: "Fira Math")

#cetz.canvas(length: 1cm, {
  import cetz.draw: *

  let hot = rgb("#d97757")

  content(
    (0.4, 5.80),
    text(
      size: 8pt,
      font: heading-font,
      weight: "bold",
      fill: blue,
      [A CURRENT-BIASED SNSPD WIRE WITH A NORMAL HOTSPOT],
    ),
    anchor: "west",
  )
  content(
    (0.4, 5.30),
    text(
      size: 8pt,
      fill: muted,
      [The normal core grows or heals depending on whether Joule heating balances substrate cooling.],
    ),
    anchor: "west",
  )

  // The one-dimensional wire: superconducting arms around a hot normal core.
  rect((0.9, 3.05), (3.85, 3.72), fill: blue, stroke: none)
  rect((3.85, 3.05), (8.45, 3.72), fill: hot, stroke: none)
  rect((8.45, 3.05), (11.60, 3.72), fill: blue, stroke: none)

  line((3.85, 2.95), (3.85, 3.82), stroke: (
    paint: ink,
    thickness: 0.8pt,
    dash: "dashed",
  ))
  line((8.45, 2.95), (8.45, 3.82), stroke: (
    paint: ink,
    thickness: 0.8pt,
    dash: "dashed",
  ))
  content(
    (3.85, 4.02),
    text(size: 7pt, fill: ink, [$T = T_c$]),
    anchor: "south",
  )
  content(
    (8.45, 4.02),
    text(size: 7pt, fill: ink, [$T = T_c$]),
    anchor: "south",
  )

  content(
    (2.375, 3.385),
    text(size: 7pt, fill: white, [superconducting]),
    anchor: "center",
  )
  content(
    (6.15, 3.385),
    text(size: 7pt, fill: white, [normal hotspot]),
    anchor: "center",
  )
  content(
    (10.025, 3.385),
    text(size: 7pt, fill: white, [superconducting]),
    anchor: "center",
  )

  // Bias current and the heat-exchange terms.
  line((0.9, 2.35), (3.85, 2.35), stroke: 1.1pt + ink, mark: (
    end: ">",
    size: 0.14,
    fill: ink,
  ))
  content(
    (2.375, 2.05),
    text(size: 7pt, fill: ink, [bias current $I_b$]),
    anchor: "center",
  )

  line((6.15, 4.45), (6.15, 3.85), stroke: 1.1pt + hot, mark: (
    end: ">",
    size: 0.14,
    fill: hot,
  ))
  content(
    (6.15, 4.68),
    text(size: 7pt, fill: hot, [Joule heating $sigma(T) |nabla V|^2$]),
    anchor: "center",
  )

  line((6.15, 2.95), (6.15, 2.15), stroke: 1.1pt + dark-blue, mark: (
    end: ">",
    size: 0.14,
    fill: dark-blue,
  ))
  content(
    (6.15, 1.82),
    text(size: 7pt, fill: dark-blue, [substrate cooling $h_v (T - T_b)$]),
    anchor: "center",
  )

  // Superconducting arms and the feedback loop.
  line((8.45, 2.35), (11.60, 2.35), stroke: 1.1pt + ink, mark: (
    end: ">",
    size: 0.14,
    fill: ink,
  ))
  content(
    (10.025, 2.05),
    text(size: 7pt, fill: ink, [bias current $I_b$]),
    anchor: "center",
  )

  rect(
    (11.90, 2.35),
    (15.00, 4.45),
    radius: 0.10,
    fill: light-blue.transparentize(80%),
    stroke: 0.7pt + blue,
  )
  content(
    (12.10, 3.95),
    text(
      size: 6.2pt,
      font: heading-font,
      weight: "bold",
      fill: dark-blue,
      [NORMAL FRACTION],
    ),
    anchor: "west",
  )
  content(
    (12.10, 3.45),
    text(size: 6.2pt, fill: ink, [$f_n(T)$ grows with $T$]),
    anchor: "west",
  )
  content(
    (12.10, 2.98),
    text(size: 6.2pt, fill: ink, [$sigma(T)$ sets Joule heating]),
    anchor: "west",
  )
})
