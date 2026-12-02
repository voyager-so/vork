# 2D export timings

The timings are warm wall-clock medians of three complete H.264 exports
per renderer and scene. Each pair used one Linux NVIDIA L4. The timer covers
process startup, scene loading, rendering, encoding and writing the finished
MP4. Dependencies, scene authoring and setup are outside the timer. The files
match in dimensions, frame count and frame rate within each pair. Picture
checks compare the content of sampled decoded frames. Glyph placement, shadow
softness, antialiasing and compression can differ.

| 1080p30 export | Frames | vork, s | Remotion 4.0.547, s | Wall-time comparison |
| --- | ---: | ---: | ---: | --- |
| Hello World | 150 | 0.987 (0.969–1.009) | 6.055 (6.050–6.069) | 6.14× faster in vork |
| Bar Chart | 120 | 0.901 (0.880–0.907) | 11.995 (11.808–12.013) | 13.32× faster in vork |
| 500 moving shadow cards | 150 | 24.988 (24.767–25.503) | 6.963 (6.95–6.99) | 3.59× slower in vork |

Times in parentheses are the observed minimum and maximum. The shadow-card
pair ran on a separate L4 from the first two pairs.

## Hello World and Bar Chart

Both comparisons use the published vork 0.6.2 Linux x64 package and Remotion
4.0.547 on one NVIDIA L4 with eight 2.20 GHz Intel Xeon vCPUs and NVIDIA driver
595.91.07. Remotion used Node 24.22.3 and Chrome 158.0.8127.2.

- **Hello World** draws the animated logo and title over 150 frames. The vork
  port uses explicit word positions and keyframes for the source springs.
  Remotion reused a bundle with Headless Shell, SwiftShader and eight render
  tabs. Delivered video rates were 5.46 Mb/s in Remotion and 5.22 Mb/s in vork.
- **Bar Chart** draws the same labels, values and bars over 120 frames. The
  vork port uses explicit bar and label positions. Remotion reused a bundle
  with Chrome for Testing, ANGLE EGL and two render tabs. Delivered video
  rates were 388 kb/s in Remotion and 436 kb/s in vork. Stock Remotion also
  exported this chart in 5.43 s at 65 kb/s. The benchmark chart is separate
  from the ferry ridership example.

The table uses the fastest completed Remotion settings observed at similar
delivered bitrates. The runs screened browser, GL, concurrency, encoding and
bundling options. The delivered video rates differ by up to 20% within the
selected pairs.

## Moving shadow cards

The synthetic clip animates 500 striped cards with offset shadows for 150
frames at 1920×1080 and 30 fps. It used vork build `b27346d15` and Remotion
4.0.547 on a different Linux NVIDIA L4 with eight Intel Xeon vCPUs and NVIDIA
driver 595.91.07. Remotion used Node 24.22.0 and Chrome Headless Shell with EGL,
eight render tabs and libx264 ultrafast. It generated cached Canvas2D cards from the source shapes
inside the browser. Vork used its native H.264 encoder. Delivered rates were
13.57 Mb/s in Remotion and 12.57 Mb/s in vork. The paired timings alternated
the engines on the same board.
