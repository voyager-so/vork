import unittest

from vork.timeline import Timeline


class TimelineContracts(unittest.TestCase):
    def test_exact_camera_cut_and_replacement(self):
        t = Timeline(fps='30000/1001')
        t.camera_cut('Wide', frame=0)
        t.camera_cut('Unused', frame=2)
        t.camera_cut('Hand', frame=2)
        track = t.layer()['tracks'][0]
        self.assertEqual(track, {'path':['render','camera'], 'interpolation':'STEP',
                                 'keys':[[0, 'Wide'], ['1001/15000', 'Hand']]})

    def test_pose_channels_and_sorted_independent_values(self):
        t = Timeline(24)
        q = [1, 0, 0, 0]
        t.pose_keyframe_insert('Athlete', 'Hand', 'rotation_quaternion', q, frame=11)
        q[0] = 0
        t.pose_keyframe_insert('Athlete', 'Hand', 'rotation_quaternion', [0,1,0,0], frame=1)
        r = t.layer()['tracks'][0]
        self.assertEqual(r['keys'], [['1/24',[1,0,0,0]], ['11/24',[0,0,0,1]]])
        self.assertEqual(r['path'], ['nodes','Athlete','nodes','Hand','rotation'])
        r['keys'].clear()
        self.assertEqual(len(t.layer()['tracks'][0]['keys']), 2)

    def test_invalid_keys_fail_at_authoring(self):
        t = Timeline(24)
        for bad in (0, -1, True, 'x', float('inf')):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                Timeline(bad)
        for bad in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                t.camera_cut('C', frame=bad)
        for bad in ([0,0,0,0], [1,2,3], [1,0,0,float('nan')]):
            with self.assertRaises(ValueError):
                t.pose_keyframe_insert('A','B','rotation_quaternion',bad,frame=0)
        with self.assertRaises(ValueError):
            t.pose_keyframe_insert('A','B','wrong',[1,2,3],frame=0)
        t.keyframe_insert(['nodes','A','translation'],[0,1,2],frame=0)
        with self.assertRaises(ValueError):
            t.keyframe_insert(['nodes','A','translation'],[1,2,3],frame=1,interpolation='STEP')
        self.assertEqual(len(t.layer()['tracks']),1)

    def test_indexed_scene_path_and_json_scalar_pose(self):
        import json
        t = Timeline(24)
        t.keyframe_insert(['nodes', 'title', 'glyphs', 0, 'opacity'], 0.5, frame=0)
        self.assertEqual(t.layer()['tracks'][0]['path'][3], 0)
        for index in (False, -1):
            with self.assertRaises(ValueError):
                t.keyframe_insert(['nodes', 'title', 'glyphs', index, 'opacity'], 0.5, frame=1)
        with self.assertRaises(ValueError):
            t.pose_keyframe_insert('A', 'Hip', 'scale', [True, 1, 1], frame=0)
        self.assertEqual(len(json.loads(json.dumps(t.layer()))['tracks']), 1)
