'''Tests various SPy math functions.

To run the unit tests, type the following from the system command line:

    # pytest spectral/tests/test_spymath.py
'''

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

import spectral as spy
from spectral.algorithms.spymath import matrix_sqrt


class TestSpyMath:
    '''Tests various math functions.'''

    @pytest.fixture(autouse=True)
    def setup(self, av3c_image):
        self.data = av3c_image.open_memmap()
        self.C = spy.calc_stats(self.data).cov
        self.X = np.array([[2., 1.], [1., 2.]])

    def test_matrix_sqrt(self):
        S = matrix_sqrt(self.X)
        assert_allclose(S.dot(S), self.X)

    def test_matrix_sqrt_inv(self):
        S = matrix_sqrt(self.X, inverse=True)
        assert_allclose(S.dot(S), np.linalg.inv(self.X))

    def test_matrix_sqrt_sym(self):
        S = matrix_sqrt(self.C, symmetric=True)
        assert_allclose(S.dot(S), self.C, atol=1e-8)

    def test_matrix_sqrt_sym_inv(self):
        S = matrix_sqrt(self.C, symmetric=True, inverse=True)
        assert_allclose(S.dot(S), np.linalg.inv(self.C), atol=1e-8)

    def test_matrix_sqrt_sym_repeated_eigenvalues(self):
        '''Symmetric matrix_sqrt must handle repeated eigenvalues cleanly.'''
        Q, _ = np.linalg.qr(np.array([
            [1., 2., 3.],
            [0., 1., 4.],
            [5., 6., 0.],
        ]))
        A = Q.dot(np.diag([4., 4., 1.])).dot(Q.T)
        S = matrix_sqrt(A, symmetric=True)
        S_inv = matrix_sqrt(A, symmetric=True, inverse=True)
        assert not np.iscomplexobj(S)
        assert not np.iscomplexobj(S_inv)
        assert_allclose(S.dot(S), A, atol=1e-12)
        assert_allclose(S_inv.dot(S_inv), np.linalg.inv(A), atol=1e-12)

    def test_matrix_sqrt_eigs(self):
        stats = spy.calc_stats(self.data)
        (evals, evecs) = np.linalg.eig(stats.cov)
        S = matrix_sqrt(eigs=(evals, evecs))
        assert_allclose(S.dot(S), self.C, atol=1e-8)

    def test_stats_property_sqrt_cov(self):
        stats = spy.calc_stats(self.data)
        s = stats.sqrt_cov.dot(stats.sqrt_cov)
        assert_allclose(s, stats.cov, atol=1e-8)

    def test_stats_property_sqrt_inv_cov(self):
        stats = spy.calc_stats(self.data)
        s = stats.sqrt_inv_cov.dot(stats.sqrt_inv_cov)
        assert_allclose(s, stats.inv_cov, atol=1e-8)

    def test_whiten_data(self):
        '''Test that whitening transform produce unit diagonal covariance.'''
        stats = spy.calc_stats(self.data)
        wdata = stats.get_whitening_transform()(self.data)
        assert not np.iscomplexobj(wdata)
        wstats = spy.calc_stats(wdata)
        assert_allclose(wstats.cov, np.eye(wstats.cov.shape[0]), atol=1e-8)


class TestGaussianStatsSingularCovariance:
    '''Tests GaussianStats derived quantities on singular covariance matrices.'''

    def test_collinear_bands_singular_covariance(self):
        rng = np.random.default_rng(0)
        b0 = rng.normal(10.0, 2.0, (20, 20))
        b1 = rng.normal(-3.0, 0.5, (20, 20))
        img = np.stack([b0, b1, b0 + b1], axis=-1)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            stats = spy.calc_stats(img)
            sqrt_cov = stats.sqrt_cov
            sqrt_inv_cov = stats.sqrt_inv_cov
            log_det_cov = stats.log_det_cov
            wdata = stats.get_whitening_transform()(img)

        assert np.all(np.isfinite(sqrt_cov))
        assert np.all(np.isfinite(sqrt_inv_cov))
        assert not np.iscomplexobj(wdata)
        assert_allclose(sqrt_cov.dot(sqrt_cov), stats.cov, atol=1e-10)
        assert_allclose(sqrt_inv_cov.dot(sqrt_inv_cov), stats.inv_cov, atol=1e-10)
        expected_log_det = float(np.sum(np.log(stats.principal_components.eigenvalues[:2])))
        assert isinstance(log_det_cov, float)
        assert_allclose(log_det_cov, expected_log_det, rtol=1e-10)

        wstats = spy.calc_stats(wdata)
        assert_allclose(wstats.mean, np.zeros(3), atol=1e-10)
        assert_allclose(wstats.cov.dot(wstats.cov), wstats.cov, atol=1e-10)
        assert_allclose(np.linalg.eigvalsh(wstats.cov), [0.0, 1.0, 1.0], atol=1e-10)

    def test_rank_deficient_with_negative_roundoff_eigenvalue(self):
        rng = np.random.default_rng(42)
        B = rng.normal(size=(5, 3))
        C = B.dot(B.T)
        stats = spy.GaussianStats(mean=np.zeros(5), cov=C)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            sqrt_cov = stats.sqrt_cov
            sqrt_inv_cov = stats.sqrt_inv_cov
            log_det_cov = stats.log_det_cov

        assert np.all(np.isfinite(sqrt_cov))
        assert np.all(np.isfinite(sqrt_inv_cov))
        assert_allclose(sqrt_cov.dot(sqrt_cov), C, atol=1e-10)
        assert_allclose(sqrt_inv_cov.dot(sqrt_inv_cov), stats.inv_cov, atol=1e-10)
        proj = sqrt_inv_cov.dot(C).dot(sqrt_inv_cov)
        assert_allclose(sqrt_cov.dot(sqrt_inv_cov), proj, atol=1e-10)
        assert_allclose(proj.dot(proj), proj, atol=1e-10)
        assert_allclose(np.linalg.eigvalsh(proj), [0.0, 0.0, 1.0, 1.0, 1.0], atol=1e-10)
        expected_log_det = float(np.sum(np.log(stats.principal_components.eigenvalues[:3])))
        assert_allclose(log_det_cov, expected_log_det, rtol=1e-10)

    def test_constant_band_and_all_zero_covariance(self):
        rng = np.random.default_rng(7)
        img = np.stack([
            rng.normal(5.0, 1.5, (16, 16)),
            np.full((16, 16), 3.0),
            rng.normal(-2.0, 0.8, (16, 16)),
        ], axis=-1)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            stats = spy.calc_stats(img)
            assert_allclose(stats.sqrt_cov.dot(stats.sqrt_cov), stats.cov, atol=1e-10)
            assert_allclose(stats.sqrt_inv_cov.dot(stats.sqrt_inv_cov), stats.inv_cov, atol=1e-10)
            wdata = stats.get_whitening_transform()(img)

        assert_allclose(wdata[:, :, 1], 0.0, atol=1e-10)
        assert_allclose(spy.calc_stats(wdata).cov, np.diag([1.0, 0.0, 1.0]), atol=1e-10)

        zero_stats = spy.GaussianStats(mean=np.array([1.0, 2.0, 3.0]), cov=np.zeros((3, 3)))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert_allclose(zero_stats.sqrt_cov, np.zeros((3, 3)))
            assert_allclose(zero_stats.sqrt_inv_cov, np.zeros((3, 3)))
            assert zero_stats.log_det_cov == 0.0
            out = zero_stats.get_whitening_transform()(np.ones((4, 3)))
            assert_allclose(out, np.zeros((4, 3)))

    def test_whitening_transform_without_mean(self):
        C = np.array([[4.0, 0.0], [0.0, 0.0]])
        stats = spy.GaussianStats(cov=C)
        xform = stats.get_whitening_transform()
        out = xform(np.array([[2.0, 5.0], [-4.0, 1.0]]))
        assert_allclose(out, np.array([[1.0, 0.0], [-2.0, 0.0]]), atol=1e-10)
        tstats = stats.transform(xform)
        assert tstats.mean is None
        assert_allclose(tstats.cov, np.diag([1.0, 0.0]), atol=1e-10)

    def test_float32_singular_covariance_uses_dtype_cutoff(self):
        rng = np.random.default_rng(11)
        B = rng.normal(size=(8, 4)).astype(np.float32)
        C = (B.dot(B.T)).astype(np.float32)
        stats = spy.GaussianStats(mean=np.zeros(8, dtype=np.float32), cov=C)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            inv_cov = stats.inv_cov
            sqrt_inv_cov = stats.sqrt_inv_cov
            sqrt_cov = stats.sqrt_cov
            log_det_cov = stats.log_det_cov

        assert np.all(np.isfinite(inv_cov))
        assert np.all(np.isfinite(sqrt_inv_cov))
        assert np.all(np.isfinite(sqrt_cov))
        assert np.isfinite(log_det_cov)
        assert_allclose(sqrt_inv_cov.dot(sqrt_inv_cov), inv_cov, rtol=1e-4, atol=1e-5)
        proj = sqrt_inv_cov.dot(C).dot(sqrt_inv_cov)
        assert_allclose(np.linalg.eigvalsh(proj), [0., 0., 0., 0., 1., 1., 1., 1.], atol=1e-4)


class TestPCA:
    '''Tests Principal Components transformation.'''

    @pytest.fixture(autouse=True)
    def setup(self, av3c_image):
        self.data = av3c_image.open_memmap()
        self.pc = spy.principal_components(self.data)

    def test_evals_sorted(self):
        '''Eigenvalues should be sorted in descending order.'''
        assert (np.all(np.diff(self.pc.eigenvalues) <= 0))

    def test_evecs_orthonormal(self):
        '''Eigenvectors should be orthonormal.'''
        evecs = self.pc.eigenvectors
        assert (np.allclose(evecs.T.dot(evecs), np.eye(evecs.shape[0])))


class TestLDA:
    '''Tests various math functions.'''

    @pytest.fixture(autouse=True)
    def setup(self, av3c_image, gt):
        self.data = av3c_image.open_memmap()
        self.classes = gt

    def test_lda_covw_whitened(self):
        '''cov_w should be whitened in the transformed space.'''
        classes = spy.create_training_classes(self.data, self.classes)
        fld = spy.linear_discriminant(classes)
        classes.transform(fld.transform)
        fld2 = spy.linear_discriminant(classes)
        assert_allclose(np.eye(fld2.cov_w.shape[0]), fld2.cov_w, atol=1e-8)


class TestLinearDiscriminantSorting:
    '''Tests that `linear_discriminant` selects and sorts top eigenvalues.'''

    def test_retains_nonzero_discriminant_when_eig_unsorted(self):
        x = np.array([-1.0, 1.0, -1.0, 1.0])
        y = np.array([-1.0, -1.0, 1.0, 1.0])
        img = np.zeros((2, 4, 2), dtype=np.float64)
        img[0, :, 0] = x
        img[0, :, 1] = y - 5.0
        img[1, :, 0] = x
        img[1, :, 1] = y + 5.0
        mask = np.array([[1, 1, 1, 1], [2, 2, 2, 2]])

        classes = spy.create_training_classes(img, mask, calc_stats=True)
        fld = spy.linear_discriminant(classes)

        expected_vals = np.sort(
            np.linalg.eig(np.linalg.inv(fld.cov_w).dot(fld.cov_b))[0].real
        )[::-1][:1]
        assert_allclose(fld.eigenvalues, expected_vals)
        assert_allclose(fld.eigenvectors[0, 0], 0.0, atol=1e-12)
        assert_allclose(fld.eigenvectors.T.dot(fld.cov_w).dot(fld.eigenvectors),
                        np.eye(1), atol=1e-12)

    def test_multiclass_eigenvalues_descending_and_top_rank(self):
        rng = np.random.default_rng(1)
        img = rng.normal(0, 1, (12, 10, 6))
        mask = np.zeros((12, 10), dtype=int)
        mask[0:4, :] = 1
        mask[4:8, :] = 2
        mask[8:12, :] = 3
        img[0:4, :, 3] += 3.0
        img[4:8, :, 4] += 5.0
        img[8:12, :, 5] += 2.0

        classes = spy.create_training_classes(img, mask, calc_stats=True)
        fld = spy.linear_discriminant(classes)

        all_vals = np.linalg.eig(
            np.linalg.inv(fld.cov_w).dot(fld.cov_b)
        )[0].real
        expected_top = np.sort(all_vals)[::-1][:len(classes) - 1]
        assert np.all(np.diff(fld.eigenvalues) <= 0)
        assert_allclose(fld.eigenvalues, expected_top, atol=1e-12)
        assert_allclose(
            fld.cov_b.dot(fld.eigenvectors),
            fld.cov_w.dot(fld.eigenvectors).dot(np.diag(fld.eigenvalues)),
            atol=1e-10,
        )
        assert_allclose(
            fld.eigenvectors.T.dot(fld.cov_w).dot(fld.eigenvectors),
            np.eye(len(classes) - 1),
            atol=1e-10,
        )
