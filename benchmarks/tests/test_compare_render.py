"""Exercise the comparison with encoded video, including invalid comparison pairs."""
import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'compare_render.py'
spec = importlib.util.spec_from_file_location('compare_render', SOURCE)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class RenderComparison(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.reference = self.video('reference', 'testsrc2')

    def video(self, name, pattern, frames=8, size='96x64', fps=24):
        path = self.work / (name + '.mp4')
        src = f'{pattern}=size={size}:rate={fps}'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', src,
                        '-frames:v', str(frames), '-c:v', 'libx264', '-threads', '1',
                        '-pix_fmt', 'yuv420p', str(path)], check=True)
        return path

    def compare(self, candidate):
        return bench.compare_video(self.reference, candidate, self.work / 'ssim.log', 8)

    def test_identical_decoded_frames(self):
        result = self.compare(self.reference)
        self.assertEqual((result['frames'], result['minimum_ssim'], result['frozen_transitions']), (8, 1, 0))

    def test_wrong_content_and_freeze(self):
        result = self.compare(self.video('frozen', 'color'))
        self.assertLess(result['minimum_ssim'], .90)
        self.assertGreater(result['frozen_transitions'], 0)

    def test_wrong_duration_resolution_and_rate(self):
        for name, options in [('short', {'frames': 7}), ('small', {'size': '72x48'}), ('slow', {'fps': 12})]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.compare(self.video(name, 'testsrc2', **options))

    def test_corrupt_movie(self):
        bad = self.work/'broken.mp4'
        bad.write_bytes(self.reference.read_bytes()[:100])
        with self.assertRaises((ValueError, subprocess.CalledProcessError)):
            self.compare(bad)

    def test_decision_requires_every_window(self):
        common = dict(reduction=.3, minimum_ssim=.999, frozen_transitions=0)
        for change in (dict(reduction=-.1), dict(minimum_ssim=.97), dict(frozen_transitions=1)):
            with self.subTest(change=change):
                self.assertFalse(bench.accepts([common, {**common, **change}], .985, .10))
        self.assertTrue(bench.accepts([common, common], .985, .10))


if __name__ == '__main__':
    unittest.main()
