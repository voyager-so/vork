import math
import unittest

from vork.rig import solve_two_bone


class TwoBoneIK(unittest.TestCase):
    def test_bend_plane_and_contacts(self):
        for sign in [-1, 1]:
            s=solve_two_bone((2,1,0),(3,1,0),(2,sign+1,0),upper=1,lower=1)
            self.assertTrue(s.reachable)
            self.assertAlmostEqual(math.dist((2,1,0),s.elbow),1)
            self.assertAlmostEqual(math.dist(s.elbow,s.tip),1)
            self.assertEqual(s.tip,(3,1,0))
            self.assertGreater(sign*(s.elbow[1]-1),0)

    def test_unreachable_near_far_and_folded(self):
        for distance, expected in [(0,.5),(.1,.5),(4,2.5)]:
            s=solve_two_bone((0,0,0),(distance,0,0),(0,1,0),upper=1,lower=1.5)
            self.assertFalse(s.reachable)
            self.assertAlmostEqual(math.dist((0,0,0),s.tip),expected)
            self.assertAlmostEqual(math.dist(s.elbow,s.tip),1.5)
        s=solve_two_bone((0,0,0),(0,0,0),(0,1,0),upper=1,lower=1)
        self.assertTrue(s.reachable)
        self.assertEqual(s.tip,(0,0,0))
        self.assertAlmostEqual(math.dist(s.elbow,s.tip),1)

    def test_singular_pole_uses_prior_bend(self):
        s=solve_two_bone((0,0,0),(1,0,0),(2,0,0),upper=1,lower=1,previous_bend=(0,0,-1))
        self.assertLess(s.elbow[2],0)
        self.assertAlmostEqual(s.elbow[1],0)
        for bad in [0,-1,float('nan')]:
            with self.assertRaises(ValueError):
                solve_two_bone((0,0,0),(1,0,0),(0,1,0),upper=bad,lower=1)
