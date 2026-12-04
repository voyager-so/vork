#!/usr/bin/env python3
"""Compare two sample counts on the same animated Vork scene and decoded video windows."""
import argparse
import json
import math
import re
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def video_info(path):
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                   '-show_entries', 'stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time',
                                   '-of', 'json', str(path)], text=True)
    data = json.loads(raw)
    return data['streams'][0], [f['best_effort_timestamp_time'] for f in data['frames']]


def decoded_hashes(path):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-threads', '2',
                                   '-i', str(path), '-map', '0:v:0', '-fps_mode', 'passthrough',
                                   '-f', 'framemd5', '-'], text=True)
    return [line.rsplit(',', 1)[-1].strip() for line in raw.splitlines() if not line.startswith('#')]


def compare_video(reference, candidate, stats, frames):
    baseline, pts = video_info(reference)
    other, other_pts = video_info(candidate)
    if baseline != other or pts != other_pts or len(pts) != frames:
        raise ValueError('Decoded timeline, dimensions or frame count differ')
    graph = ('[0:v]format=gbrp[a];[1:v]format=gbrp[b];'
             '[a][b]ssim=stats_file=-:shortest=1:repeatlast=0')
    with stats.open('w') as dest:
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-filter_complex_threads', '2',
                        '-threads', '2', '-i', str(reference), '-threads', '2', '-i', str(candidate),
                        '-filter_complex', graph, '-an', '-f', 'null', '-'], stdout=dest, check=True)
    scores = [float(x) for x in re.findall(r'\bAll:([^\s]+)', stats.read_text())]
    a, b = decoded_hashes(reference), decoded_hashes(candidate)
    if len(a) != len(b) or len(a) != frames or len(scores) != frames or not all(map(math.isfinite, scores)):
        raise ValueError('Incomplete decoded comparison')
    freezes = sum(a[i] != a[i-1] and b[i] == b[i-1] for i in range(1, frames))
    return dict(frames=frames, minimum_ssim=min(scores), mean_ssim=statistics.mean(scores),
                frozen_transitions=freezes, worst_frame_offset=scores.index(min(scores)))


def accepts(windows, minimum_ssim, minimum_gain):
    return bool(windows) and all(w['reduction'] >= minimum_gain and w['minimum_ssim'] >= minimum_ssim
                                 and w['frozen_transitions'] == 0 for w in windows)


def render(args, folder, label, samples, start, end):
    movie = folder/(label+'.mp4')
    command = [args.vork, 'render', str(args.scene), '--out', str(movie), '--profile', args.profile,
               '--frame-start', str(start), '--frame-end', str(end), '--no-audio', '--set', 'seed=32',
               '--set', 'resolution='+args.resolution, '--set', 'samples='+str(samples), '--set', 'denoise=true']
    with (folder/(label+'.log')).open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    timing = json.loads(Path(str(movie)+'.timings.json').read_text())
    if (timing['interrupted'] or timing['frame_start'] != start or timing['frames'] != end-start+1
            or timing['render_settings']['samples'] != samples or timing['invalid_pixel_count']
            or timing['loop_wall_ms'] <= 0 or not math.isfinite(timing['loop_wall_ms'])):
        raise ValueError('Invalid or incomplete render timing: '+str(movie))
    return dict(movie=movie.name, command=command, loop_ms=timing['loop_wall_ms'], wall_ms=timing['wall_ms'],
                gpu_ms=timing['stages']['gpu_ms'], device=timing['device'], backend=timing['backend'])


def compare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    version = subprocess.check_output([args.vork, '--version'], text=True).strip()
    result = dict(version=version, started=datetime.now(timezone.utc).isoformat(), windows=[], state='running',
                  reference_samples=args.reference, candidate_samples=args.candidate, resolution=args.resolution,
                  minimum_ssim=args.min_ssim, minimum_gain=args.min_gain, repetitions=args.repetitions)
    report = args.out/'comparison.json'
    write_json(report, result)
    try:
        for start, end in args.window:
            folder = args.out/f'{start}-{end}'
            folder.mkdir()
            runs = []
            window = dict(start=start, end=end, runs=runs)
            result['windows'].append(window)
            for rep in range(-1, args.repetitions):
                counts = [('reference', args.reference), ('candidate', args.candidate)]
                if rep % 2 == 1:
                    counts.reverse()
                pair = {}
                for label, samples in counts:
                    pair[label] = render(args, folder, f'{rep+1}-{label}', samples, start, end)
                if rep == -1:
                    window['warmup'] = pair
                else:
                    pair['quality'] = compare_video(folder/pair['reference']['movie'], folder/pair['candidate']['movie'],
                                                    folder/f'{rep+1}-ssim.log', end-start+1)
                    runs.append(pair)
                write_json(report, result)
            # Medians of paired ratios keep a simultaneously slow pair from dominating the estimate.
            window['reduction'] = statistics.median(1-p['candidate']['loop_ms']/p['reference']['loop_ms'] for p in runs)
            window['minimum_ssim'] = min(p['quality']['minimum_ssim'] for p in runs)
            window['frozen_transitions'] = sum(p['quality']['frozen_transitions'] for p in runs)
        result['accepted'] = accepts(result['windows'], args.min_ssim, args.min_gain)
        result['state'] = 'complete'
    except Exception as error:
        result.update(state='failed', error=str(error))
        raise
    finally:
        write_json(report, result)
    print(f"{report} — candidate {'accepted' if result['accepted'] else 'rejected'}")


def window_arg(text):
    a, b = map(int, text.split('-'))
    if a < 0 or a >= b:
        raise argparse.ArgumentTypeError('Use at least two consecutive frames, e.g. 120-127')
    return a, b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--vork', default='vork')
    parser.add_argument('--profile', default='std/final')
    parser.add_argument('--resolution', default='960x540')
    parser.add_argument('--reference', type=int, default=12)
    parser.add_argument('--candidate', type=int, default=8)
    parser.add_argument('--window', action='append', type=window_arg, required=True)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--min-ssim', type=float, default=.985)
    parser.add_argument('--min-gain', type=float, default=.10)
    args = parser.parse_args()
    if (args.repetitions < 2 or min(args.reference, args.candidate) < 1 or len(set(args.window)) != len(args.window)
            or not 0 < args.min_ssim <= 1 or not 0 <= args.min_gain < 1):
        parser.error('Check positive sample counts, distinct windows, at least two pairs and threshold bounds')
    args.scene = args.scene.resolve()
    args.out = args.out.resolve()
    compare(args)


if __name__ == '__main__':
    main()
