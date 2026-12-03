# Kinetic captions

![The words The next train appear over an illustrated train entering a station at sunset](still.png)

A text node changes phrases on STEP keys and moves on separate translation
keys over a painted MP4. The image time track slows the footage in the final
second.

Run the commands from this directory with FFmpeg and FFprobe on your PATH.
In a fresh Git checkout, render the silent background clip first. The release
archives already include `station.mp4`.

```sh
vork render footage.json --out station.mp4
```

With `station.mp4` in place, check the scene and render the captioned movie.

```sh
vork check scene.json
vork render scene.json --out captions.mp4
```

For a still of the second cue, run `vork render scene.json --at 1.75 --out caption.png`.
