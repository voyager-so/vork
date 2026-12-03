import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from vork import render


class RenderExposure(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('VORK_BIN'), 'requires a real VORK_BIN')
    def test_wav_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory, 'scene.json')
            scene.write_text(json.dumps({'version': 2, 'render': {'fps': 4, 'duration': 1}, 'nodes': []}))
            for first, last, options in [(0, 3, {}), (1, 2, dict(frame_start=1, frame_end=2)),
                                         (2, 3, dict(frame_start=2))]:
                with self.subTest(options=options):
                    output = str(Path(directory, f'{first}.wav'))
                    result = render(str(scene), output, **options)
                    record = json.loads(Path(output + '.meta.json').read_text())
                    self.assertEqual((record['kind'], record['frame_start'], record['frame_end']),
                                     ('audio', first, last))
                    self.assertEqual(result, {'warnings': record['warnings'], 'exposure': []})

    @unittest.skipUnless(os.environ.get('VORK_BIN') and os.environ.get('VORK_GPU_TESTS'),
                         'requires a real renderer and GPU')
    def test_start_only_preserves_range_shaped_whole_exr(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory, 'scene.json')
            scene.write_text(json.dumps({'version': 2, 'render': {'resolution': [32, 32], 'fps': 4, 'duration': 1},
                                         'nodes': [{'type': 'camera'}]}))
            render(str(scene), str(Path(directory, 'shot_000000-000009_%06d.exr')))
            whole = Path(directory, 'shot_000000-000009.exr.meta.json')
            before = whole.read_bytes()
            result = render(str(scene), str(Path(directory, 'shot_%06d.exr')), frame_start=0)
            chunk = json.loads(Path(directory, 'shot_000000-000003.exr.meta.json').read_text())
            self.assertEqual(result['warnings'], chunk['warnings'])
            self.assertEqual(whole.read_bytes(), before)

    def test_render_time_and_camera_budget_reach_the_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = os.path.join(directory, 'frame.png')
            with open(output + '.meta.json', 'w') as stream:
                json.dump({'warnings': []}, stream)
            with patch('vork._engine.engine', return_value='vork'), patch('subprocess.run') as run:
                render('shot.json', output, at=0.5, camera_memory_mib=4096, set={'fps': '30000/1001'})
            self.assertEqual(run.call_args.args[0][1:],
                             ['render', 'shot.json', '--out', output, '--at', '0.5', '--camera-memory-mib', '4096', '--set', 'fps="30000/1001"'])

    def test_returns_full_precision_per_output_and_keeps_cli_stdout_visible(self):
        summary = {'frames': 2, 'coverage': 0.5, 'clipped': 0.123456789, 'near_black': 0.2, 'mean': 0.41,
                   'worst_clipped': {'share': 0.25, 'frame': 7},
                   'worst_near_black': {'share': 0.3, 'frame': 8}}
        empty = dict(frames=1, coverage=0, clipped=None, near_black=None, mean=None,
                     worst_clipped=None, worst_near_black=None)
        summaries = [summary, empty, summary]
        degradation = dict(code="nonfinite_path_samples", requested={"frame": 795, "dropped_path_samples": 4294967299}, dropped="zero samples remain in average; check inputs and rerender")
        warning = dict(code="additional_environment", requested={"node": {"name": "second", "energy": 2}}, dropped="second environment; retaining first")
        with tempfile.TemporaryDirectory() as directory:
            outputs = [os.path.join(directory, p) for p in ['still.png', 'clip.MOV', 'frames.png/', 'controls', 'exr/%06d.exr']]
            paths = ['still.png.meta.json', 'clip.MOV.meta.json', 'frames.png/meta.json', 'controls/meta.json', 'exr/meta.json']
            for i, path in enumerate(paths):
                path = os.path.join(directory, path)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w') as f:
                    json.dump({'exposure': summaries[i], 'warnings': [warning, degradation]} if i < 3 else {'warnings': [warning, degradation]}, f)
            with patch('vork._engine.engine', return_value='vork'), patch('subprocess.run') as run:
                result = render('shot.json', outputs)
                self.assertEqual(run.call_args.kwargs, {'check': True})
            self.assertEqual(result, {'exposure': [{'output': out, 'exposure': summaries[i]} for i, out in enumerate(outputs[:3])], 'warnings': [warning, degradation]})


    def test_frame_ranges_of_sequences_read_their_chunk_record(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = os.path.join(directory, 'frames')
            os.makedirs(frames)
            records = {os.path.join(frames, '000003-000005.meta.json'): 'three',
                       os.path.join(frames, '000006-000099.meta.json'): 'six',
                       os.path.join(directory, 'shot_000003-000005.exr.meta.json'): 'exr'}
            for path, code in records.items():
                with open(path, 'w') as stream:
                    json.dump({'warnings': [{'code': code}]}, stream)
            exr = os.path.join(directory, 'shot_%06d.exr')
            for out, options, code in [(frames, dict(frame_start=3, frame_end=5), 'three'),
                                       (exr, dict(frame_start=3, frame_end=5), 'exr'),
                                       (frames + '/', dict(frame_start=6), 'six')]:
                with patch('vork._engine.engine', return_value='vork'), patch('subprocess.run'):
                    self.assertEqual(render('shot.json', out, **options)['warnings'], [{'code': code}])


if __name__ == '__main__':
    unittest.main()
