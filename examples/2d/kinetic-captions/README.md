# Kinetic captions

![The words The next train appear over an illustrated train entering a station at sunset](still.png)

A text node changes phrases on STEP keys and moves on separate translation
keys over a painted MP4. The image time track slows the footage in the final
second. Run `vork render scene.json --out captions.mp4` with FFmpeg and FFprobe
on PATH, or use `--at 1.75 --out caption.png` for the second cue. To regenerate
the bundled silent footage, run `vork render footage.json --out station.mp4`.
