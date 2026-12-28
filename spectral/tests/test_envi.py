'''Tests of functions associated with the ENVI file format.

To run the unit tests, type the following from the system command line:

    # pytest spectral/tests/test_envi.py
'''

import os

import numpy as np
from numpy.testing import assert_almost_equal
import pytest

import spectral as spy
from spectral.io.spyfile import SubImage
from spectral.io.envi import SpectralLibrary

MIXED_CASE_HEADER = '''ENVI
samples = 145
lines = 145
bands = 220
header offset = 0
file type = ENVI Standard
data type = 4
interleave = bip
byte order = 0
some Param = 0
'''


class TestENVIWrite:
    '''Tests that SpyFile memmap interfaces read and write properly.'''

    def test_save_image_ndarray(self, testdir):
        '''Test saving an ENVI formatted image from a numpy.ndarray.'''
        (R, B, C) = (10, 20, 30)
        (r, b, c) = (3, 8, 23)
        datum = 33
        data = np.zeros((R, B, C), dtype=np.uint16)
        data[r, b, c] = datum
        fname = os.path.join(testdir, 'test_save_image_ndarray.hdr')
        spy.envi.save_image(fname, data, interleave='bil')
        img = spy.open_image(fname)
        assert_almost_equal(img[r, b, c], datum)

    def test_save_image_logs_file_name(self, tmp_path, caplog):
        '''The debug log names the image file.'''
        path = str(tmp_path / 'test_log.hdr')
        with caplog.at_level('DEBUG', logger='spectral'):
            spy.envi.save_image(path, np.zeros((2, 3, 4)))
        assert 'Saving %s' % path.replace('.hdr', '.img') in caplog.text

    def test_save_image_ndarray_no_ext(self, testdir):
        '''Test saving an ENVI formatted image with no image file extension.'''
        data = np.arange(1000, dtype=np.int16).reshape(10, 10, 10)
        base = os.path.join(testdir, 'test_save_image_ndarray_noext')
        hdr_file = base + '.hdr'
        spy.envi.save_image(hdr_file, data, ext='')
        rdata = spy.open_image(hdr_file).load()
        assert (np.all(data == rdata))

    def test_save_image_ndarray_alt_ext(self, testdir):
        '''Test saving an ENVI formatted image with alternate extension.'''
        data = np.arange(1000, dtype=np.int16).reshape(10, 10, 10)
        base = os.path.join(testdir, 'test_save_image_ndarray_alt_ext')
        hdr_file = base + '.hdr'
        ext = '.foo'
        img_file = base + ext
        spy.envi.save_image(hdr_file, data, ext=ext)
        rdata = spy.envi.open(hdr_file, img_file).load()
        assert (np.all(data == rdata))

    def test_save_image_spyfile(self, testdir, av3c_image):
        '''Test saving an ENVI formatted image from a SpyFile object.'''
        (r, b, c) = (3, 8, 23)
        fname = os.path.join(testdir, 'test_save_image_spyfile.hdr')
        spy.envi.save_image(fname, av3c_image)
        img = spy.open_image(fname)
        assert_almost_equal(av3c_image[r, b, c], img[r, b, c])

    def _open_scaled_image(self, testdir, name):
        '''Returns an int16 image with a reflectance scale factor of 10000.'''
        fname = os.path.join(testdir, name)
        data = np.arange(1000, 1060, dtype=np.int16).reshape(3, 4, 5)
        spy.envi.save_image(fname, data,
                            metadata={'reflectance scale factor': 10000})
        return spy.envi.open(fname)

    @pytest.mark.parametrize('interleave', ['bil', 'bip', 'bsq'])
    def test_save_transformed_image_with_scale_factor(self, testdir, interleave):
        '''A scale factor should not be applied again to transformed data.'''
        img = self._open_scaled_image(testdir, 'scaled_%s.hdr' % interleave)
        transformed = img.transform(spy.LinearTransform(np.eye(5)[:3], pre=1))
        fname = os.path.join(testdir, 'transformed_%s.hdr' % interleave)
        spy.envi.save_image(fname, transformed, interleave=interleave)
        saved = spy.envi.open(fname)
        assert np.allclose(saved.load(), img.load()[:, :, :3] + 1)
        assert np.allclose(saved[2, 3], transformed[2, 3])
        # The source image should keep its scale factor.
        assert img.metadata['reflectance scale factor'] == '10000'

    def test_save_transformed_image_with_given_scale_factor(self, testdir):
        '''A scale factor passed in `metadata` should still be written.'''
        img = self._open_scaled_image(testdir, 'scaled_given.hdr')
        transformed = img.transform(spy.LinearTransform(np.eye(5) * 100))
        fname = os.path.join(testdir, 'transformed_given.hdr')
        spy.envi.save_image(fname, transformed,
                            metadata={'reflectance scale factor': 100})
        assert np.allclose(spy.envi.open(fname).load(), img.load())

    def test_create_image_metadata(self, testdir):
        '''Test calling `envi.create_image` using a metadata dict.'''
        (R, B, C) = (10, 20, 30)
        (r, b, c) = (3, 8, 23)
        offset = 1024
        datum = 33
        md = {'lines': R,
              'samples': B,
              'bands': C,
              'interleave': 'bsq',
              'header offset': offset,
              'data type': 12,
              'USER DEFINED': 'test case insensitivity'}
        fname = os.path.join(testdir, 'test_create_image_metadata.hdr')
        img = spy.envi.create_image(fname, md)
        mm = img.open_memmap(writable=True)
        mm.fill(0)
        mm[r, b, c] = datum
        mm.flush()
        with pytest.warns(UserWarning, match='non-lowercase'):
            img = spy.open_image(fname)
        img._disable_memmap()
        assert_almost_equal(img[r, b, c], datum)
        assert (img.offset == offset)
        for key in md:
            assert key.lower() in img.metadata
            assert str(md[key]) == img.metadata[key.lower()]

    def test_create_image_keywords(self, testdir):
        '''Test calling `envi.create_image` using keyword args.'''
        (R, B, C) = (10, 20, 30)
        (r, b, c) = (3, 8, 23)
        offset = 1024
        datum = 33
        fname = os.path.join(testdir, 'test_create_image_keywords.hdr')
        img = spy.envi.create_image(fname, shape=(R, B, C),
                                    interleave='bsq',
                                    dtype=np.uint16,
                                    offset=offset)
        mm = img.open_memmap(writable=True)
        mm.fill(0)
        mm[r, b, c] = datum
        mm.flush()
        img = spy.open_image(fname)
        img._disable_memmap()
        assert_almost_equal(img[r, b, c], datum)
        assert (img.offset == offset)

    def test_save_invalid_dtype_fails(self, testdir):
        '''Should not be able to write unsupported data type to file.'''
        from spectral.io.envi import EnviDataTypeError
        a = np.random.randint(0, 200, 900).reshape((30, 30)).astype(np.int8)
        fname = os.path.join(testdir, 'invalid.hdr')
        with pytest.raises(EnviDataTypeError):
            spy.envi.save_image(fname, a)

    def test_save_load_classes(self, testdir, gt):
        '''Verify that `envi.save_classification` saves data correctly.'''
        fname = os.path.join(testdir, 'test_save_load_classes.hdr')
        spy.envi.save_classification(fname, gt, dtype=np.uint8)
        gt2 = spy.open_image(fname).read_band(0)
        assert (np.all(gt == gt2))

    @pytest.mark.parametrize('from_file', [True, False])
    def test_save_classification_keeps_names_and_colors(self, testdir, from_file):
        '''Class names and colors in the metadata should be written.'''
        fname = os.path.join(testdir, 'test_class_names_%s_1.hdr' % from_file)
        fname2 = os.path.join(testdir, 'test_class_names_%s_2.hdr' % from_file)
        classes = np.array([[0, 1], [2, 1]], dtype=np.uint8)
        names = ['Background', 'Corn', 'Soybeans', 'Not in image']
        colors = [(0, 0, 0), (255, 200, 10), (20, 120, 30), (1, 2, 3)]
        spy.envi.save_classification(fname, classes, class_names=names,
                                     class_colors=colors)
        img = spy.open_image(fname)
        if from_file:
            spy.envi.save_classification(fname2, img)
        else:
            spy.envi.save_classification(fname2, classes, metadata=img.metadata)
        metadata = spy.open_image(fname2).metadata
        assert metadata['classes'] == '4'
        assert metadata['class names'] == names
        assert metadata['class lookup'] == [str(x) for c in colors for x in c]

    def test_save_classification_metadata_with_too_few_classes(self, testdir):
        '''Defaults are used if the metadata do not cover all classes.'''
        fname = os.path.join(testdir, 'test_too_few_classes.hdr')
        classes = np.array([[0, 1, 2]], dtype=np.uint8)
        spy.envi.save_classification(
            fname, classes, metadata={'class names': ['Background', 'Corn'],
                                      'class lookup': [9, 9, 9, 8, 8, 8]})
        metadata = spy.open_image(fname).metadata
        assert metadata['classes'] == '3'
        assert metadata['class names'] == ['Unclassified', 'Class 1', 'Class 2']
        assert metadata['class lookup'][:3] == [str(x) for x in spy.spy_colors[0]]
        assert len(metadata['class lookup']) == 9

    @pytest.mark.parametrize('byteorder', ['little', 'big'])
    def test_save_classification_byteorder(self, testdir, byteorder):
        '''The number of classes should not depend on the byte order.'''
        fname = os.path.join(testdir, 'test_classes_%s.hdr' % byteorder)
        classes = np.array([[0, 1], [2, 1]], dtype=np.uint16)
        spy.envi.save_classification(fname, classes, byteorder=byteorder)
        img = spy.open_image(fname)
        assert img.metadata['classes'] == '3'
        assert len(img.metadata['class names']) == 3
        assert np.array_equal(img.read_band(0), classes)

    def test_save_classification_uint8_max(self, testdir):
        '''The number of classes should not wrap to zero.'''
        fname = os.path.join(testdir, 'test_classes_uint8_max.hdr')
        classes = np.array([[0, 255]], dtype=np.uint8)
        spy.envi.save_classification(fname, classes)
        assert spy.open_image(fname).metadata['classes'] == '256'

    def test_open_nonzero_frame_offset_fails(self, testdir, av3c_image):
        '''Opening files with nonzero frame offsets should fail.'''
        fname = os.path.join(testdir, 'test_open_nonzero_frame_offset_fails.hdr')
        spy.envi.save_image(fname, av3c_image)
        with open(fname, 'a') as fout:
            fout.write('major frame offsets = 128\n')
        with pytest.raises(spy.envi.EnviFeatureNotSupported):
            spy.envi.open(fname)

    def test_open_zero_frame_offset_passes(self, testdir, av3c_image):
        '''Files with frame offsets set to zero should open.'''
        fname = os.path.join(testdir, 'test_open_zero_frame_offset_passes.hdr')
        spy.envi.save_image(fname, av3c_image)
        with open(fname, 'a') as fout:
            fout.write('major frame offsets = 0\n')
            fout.write('minor frame offsets = {0, 0}\n')
        spy.envi.open(fname)

    def test_save_nonzero_frame_offset_fails(self, testdir, av3c_image):
        '''Opening files with nonzero frame offsets should fail.'''
        fname = os.path.join(testdir, 'test_save_nonzero_frame_offset_fails.hdr')
        meta = {'major frame offsets': [128, 0]}
        with pytest.raises(spy.envi.EnviFeatureNotSupported):
            spy.envi.save_image(fname, av3c_image, metadata=meta)

    def test_save_zero_frame_offset_passes(self, testdir, av3c_image):
        '''Opening files with nonzero frame offsets should fail.'''
        fname = os.path.join(testdir, 'test_save_zero_frame_offset_passes.hdr')
        meta = {'major frame offsets': 0}
        spy.envi.save_image(fname, av3c_image, metadata=meta)

    def test_catch_parse_error(self, testdir, av3c_image):
        '''Failure to parse parameters should raise EnviHeaderParsingError.'''
        fname = os.path.join(testdir, 'test_catch_parse_error.hdr')
        spy.envi.save_image(fname, av3c_image)
        with open(fname, 'a') as fout:
            fout.write('foo = {{\n')
        with pytest.raises(spy.envi.EnviHeaderParsingError):
            spy.envi.open(fname)

    def test_header_missing_mandatory_parameter_fails(self, testdir, av3c_image):
        '''Missing mandatory parameter should raise EnviMissingHeaderParameter.'''
        fname = os.path.join(testdir, 'test_missing_param_fails.hdr')
        spy.envi.save_image(fname, av3c_image)
        lines = [line for line in open(fname).readlines()
                 if 'bands' not in line]
        with open(fname, 'w') as fout:
            for line in lines:
                fout.write(line)
        with pytest.raises(spy.envi.MissingEnviHeaderParameter):
            spy.envi.open(fname)

    def test_param_name_converted_to_lower_case(self, testdir):
        '''By default, parameter names are converted to lower case.'''
        header = os.path.join(testdir, 'mixed_case_header1.hdr')
        open(header, 'w').write(MIXED_CASE_HEADER)
        with pytest.warns(UserWarning, match='non-lowercase'):
            h = spy.envi.read_envi_header(header)
        assert ('some param' in h)

    def test_support_nonlowercase_params(self, testdir):
        '''By default, parameter names are converted to lower case.'''
        header = os.path.join(testdir, 'mixed_case_header2.hdr')
        open(header, 'w').write(MIXED_CASE_HEADER)
        orig = spy.settings.envi_support_nonlowercase_params
        try:
            spy.settings.envi_support_nonlowercase_params = True
            h = spy.envi.read_envi_header(header)
        finally:
            spy.settings.envi_support_nonlowercase_params = orig
        assert ('some Param' in h)

    def test_missing_ENVI_in_header_fails(self, testdir, av3c_image):
        '''FileNotAnEnviHeader should be raised if "ENVI" not on first line.'''
        fname = os.path.join(testdir, 'test_header_missing_ENVI_fails.hdr')
        spy.envi.save_image(fname, av3c_image)
        lines = open(fname).readlines()
        with open(fname, 'w') as fout:
            for line in lines[1:]:
                fout.write(line)
        with pytest.raises(spy.envi.FileNotAnEnviHeader):
            spy.envi.open(fname)

    def test_open_missing_data_raises_envidatafilenotfounderror(self, testdir, av3c_image):
        '''EnviDataFileNotFound should be raise if data file is not found.'''
        fname = os.path.join(testdir, 'header_without_data.hdr')
        spy.envi.save_image(fname, av3c_image, ext='.img')
        os.unlink(os.path.splitext(fname)[0] + '.img')
        with pytest.raises(spy.envi.EnviDataFileNotFoundError):
            spy.envi.open(fname)

    def test_create_spectral_lib_with_header(self, testdir, av3c_image):
        '''Can create ENVI spectral library from numpy array with bands.'''
        (nrows, ncols, nbands) = av3c_image.shape
        header = {'wavelength': np.arange(nbands).astype(np.float32)}
        slib = SpectralLibrary(av3c_image[0, :20, :].squeeze(), header)
        basename = os.path.join(testdir, 'slib_with_header')
        slib.save(basename)
        slib = spy.envi.open(basename + '.hdr')
        assert (slib.spectra.shape == (20, nbands))

    @pytest.mark.parametrize('header, expected', [
        ({'data ignore value': '-1.23e+34'}, '-1.23e+34'),
        ({}, 'NaN'),
    ])
    def test_spectral_library_ignore_value(self, tmp_path, header, expected):
        spectra = np.array([[0.25, -1.23e34]], dtype=np.float32)
        library = SpectralLibrary(spectra, header)
        basename = str(tmp_path / 'library')
        library.save(basename)

        saved_header = spy.envi.read_envi_header(basename + '.hdr')
        assert saved_header['data ignore value'] == expected
        restored = spy.envi.open(basename + '.hdr')
        assert restored.metadata['data ignore value'] == expected
        np.testing.assert_array_equal(restored.spectra, spectra)

    def test_create_spectral_lib_without_header(self, testdir, av3c_image):
        '''Can create ENVI spectral library from numpy array without bands.'''
        (nrows, ncols, nbands) = av3c_image.shape
        slib = SpectralLibrary(av3c_image[0, :20, :].squeeze())
        basename = os.path.join(testdir, 'slib_without_header')
        slib.save(basename)
        slib = spy.envi.open(basename + '.hdr')
        assert (slib.spectra.shape == (20, nbands))


@pytest.mark.parametrize('use_memmap', [True, False])
def test_save_subimage(testdir, use_memmap):
    data = np.arange(4 * 5 * 3, dtype=np.int16).reshape((4, 5, 3))
    path = os.path.join(testdir, 'test_save_subimage_%d.hdr' % use_memmap)
    spy.envi.save_image(path, data, metadata={
        'reflectance scale factor': 10.0,
        'map info': ['UTM', 1, 1, 500.0, 900.0, 2, 2, 13, 'North']})
    img = spy.envi.open(path)
    if not use_memmap:
        img._disable_memmap()
    sub = SubImage(SubImage(img, (1, 4), (1, 5)), (1, 3), (2, 4))

    sub_path = os.path.join(testdir, 'test_save_subimage_%d_sub.hdr' % use_memmap)
    spy.envi.save_image(sub_path, sub)
    saved = spy.envi.open(sub_path)

    assert saved.dtype == img.dtype
    assert_almost_equal(np.asarray(saved.load()), np.asarray(sub.load()))
    assert [float(v) for v in saved.metadata['map info'][1:5]] == [-2, -1, 500, 900]
