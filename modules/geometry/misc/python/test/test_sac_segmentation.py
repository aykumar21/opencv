#!/usr/bin/env python
import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests


class sac_segmentation_test(NewOpenCVTests):

    def setUp(self):
        super(sac_segmentation_test, self).setUp()
        self.rng = np.random.default_rng(0)

    def make_plane(self, n):
        # z = 1
        xy = self.rng.uniform(-5, 5, (n, 2))
        return np.column_stack([xy, np.ones(n)]).astype(np.float32)

    def make_sphere(self, n, center, radius):
        d = self.rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return (np.array(center) + radius * d).astype(np.float32)

    def test_plane(self):
        plane = self.make_plane(300)
        outliers = self.rng.uniform(3, 8, (50, 3)).astype(np.float32)
        points = np.vstack([plane, outliers])

        sac = cv.SACSegmentation.create(cv.SAC_MODEL_PLANE, cv.SAC_METHOD_RANSAC, 0.01, 1000)
        num, labels, models = sac.segment(points)

        self.assertEqual(num, 1)
        self.assertEqual(models.shape, (1, 4))
        coeffs = models[0] / models[0][2]
        np.testing.assert_allclose(coeffs, [0, 0, 1, -1], atol=1e-3)
        np.testing.assert_array_equal(labels.ravel(), [1] * 300 + [0] * 50)

    def test_sphere(self):
        points = self.make_sphere(300, (1, 2, 3), 2)

        sac = cv.SACSegmentation.create(cv.SAC_MODEL_SPHERE, threshold=0.01)
        sac.setRadiusLimits(1, 3)
        num, labels, models = sac.segment(points)

        self.assertEqual(num, 1)
        np.testing.assert_allclose(models, [[1, 2, 3, 2]], atol=1e-2)
        self.assertEqual(np.count_nonzero(labels), 300)

    def test_properties(self):
        sac = cv.SACSegmentation.create()
        self.assertEqual(sac.getSacModelType(), cv.SAC_MODEL_PLANE)
        self.assertEqual(sac.getSacMethodType(), cv.SAC_METHOD_RANSAC)

        sac.setSacModelType(cv.SAC_MODEL_SPHERE)
        self.assertEqual(sac.getSacModelType(), cv.SAC_MODEL_SPHERE)
        sac.setRadiusLimits(0.5, 2.5)
        self.assertEqual(sac.getRadiusLimits(), (0.5, 2.5))

        for name, value in [('DistanceThreshold', 0.25), ('MaxIterations', 77), ('Confidence', 0.9),
                            ('NumberOfModelsExpected', 2), ('RandomGeneratorState', 2**63 + 1)]:
            getattr(sac, 'set' + name)(value)
            self.assertEqual(getattr(sac, 'get' + name)(), value, name)

        sac.setParallel(True)
        self.assertTrue(sac.isParallel())


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
