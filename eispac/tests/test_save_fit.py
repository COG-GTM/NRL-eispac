"""
Tests for `eispac.save_fit()`

This module contains comprehensive tests for the save_fit function,
covering actual file saving operations, validation of output file format,
and tests with different fit results as inputs.
"""
import os
import pathlib
import tempfile

import h5py
import numpy as np
import pytest

import eispac
from eispac.core.save_fit import lineid_to_name


class TestInvalidInputs:
    """Tests for invalid input handling"""

    def test_invalid_fit_result_type(self):
        saved_files = eispac.save_fit('no result')
        assert saved_files is None

    def test_invalid_save_dir_type(self, test_head_filepath):
        empty_fit = eispac.EISFitResult(empty=True)
        empty_fit.meta['filename_head'] = test_head_filepath
        saved_files = eispac.save_fit(empty_fit, save_dir=42)
        assert saved_files is None

    def test_none_fit_result(self):
        saved_files = eispac.save_fit(None)
        assert saved_files is None

    def test_nonexistent_save_dir(self, test_head_filepath):
        empty_fit = eispac.EISFitResult(empty=True)
        empty_fit.meta['filename_head'] = test_head_filepath
        saved_files = eispac.save_fit(empty_fit, save_dir='/nonexistent/path/to/dir')
        assert saved_files is None


class TestLineidToName:
    """Tests for the lineid_to_name helper function"""

    def test_fe_xii_conversion(self):
        result = lineid_to_name('Fe XII 195.119')
        assert result == 'fe_12_195_119'

    def test_fe_xi_conversion(self):
        result = lineid_to_name('Fe XI 188.216')
        assert result == 'fe_11_188_216'

    def test_ca_xiv_conversion(self):
        result = lineid_to_name('Ca XIV 193.874')
        assert result == 'ca_14_193_874'

    def test_ar_xi_conversion(self):
        result = lineid_to_name('Ar XI 188.806')
        assert result == 'ar_11_188_806'

    def test_byte_string_input(self):
        result = lineid_to_name(b'Fe XII 195.119')
        assert result == 'fe_12_195_119'

    def test_single_char_element(self):
        result = lineid_to_name('S X 264.223')
        assert result == 's__10_264_223'


class TestActualFileSaving:
    """Tests for actual file saving operations"""

    def test_save_fit_to_temp_dir(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            assert saved_files is not None
            assert pathlib.Path(saved_files).exists()

    def test_save_fit_to_cwd(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                saved_files = eispac.save_fit(fit_res, save_dir='cwd')
                assert saved_files is not None
                assert pathlib.Path(saved_files).exists()
            finally:
                os.chdir(original_cwd)

    def test_save_fit_to_pathlib_dir(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = pathlib.Path(tmpdir)
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir_path)
            assert saved_files is not None
            assert pathlib.Path(saved_files).exists()

    def test_saved_file_is_hdf5(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            assert str(saved_files).endswith('.fit.h5')


class TestOutputFileFormat:
    """Tests for validation of the output file format"""

    def test_saved_file_contains_fit_group(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                assert 'fit' in f.keys()

    def test_saved_file_contains_meta_group(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                assert 'meta' in f.keys()

    def test_saved_file_contains_template_group(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                assert 'template' in f.keys()

    def test_saved_file_contains_parinfo_group(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                assert 'parinfo' in f.keys()

    def test_saved_file_fit_params_shape(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                params = np.array(f['fit/params'])
                assert params.shape == fit_res.fit['params'].shape

    def test_saved_file_contains_version_info(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                assert 'eispac_version' in f.keys()

    def test_saved_file_contains_date_fit(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            with h5py.File(saved_files, 'r') as f:
                assert 'date_fit' in f.keys()


class TestSaveAndLoad:
    """Tests for saving and loading fit results"""

    def test_save_and_load_roundtrip(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            loaded_fit = eispac.read_fit(saved_files)
            assert loaded_fit is not None
            assert isinstance(loaded_fit, eispac.EISFitResult)

    def test_loaded_fit_has_same_dimensions(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            loaded_fit = eispac.read_fit(saved_files)
            assert loaded_fit.n_pxls == fit_res.n_pxls
            assert loaded_fit.n_steps == fit_res.n_steps
            assert loaded_fit.n_wave == fit_res.n_wave

    def test_loaded_fit_has_same_params(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            loaded_fit = eispac.read_fit(saved_files)
            np.testing.assert_array_almost_equal(
                loaded_fit.fit['params'], fit_res.fit['params']
            )

    def test_loaded_fit_has_same_chi2(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            loaded_fit = eispac.read_fit(saved_files)
            np.testing.assert_array_almost_equal(
                loaded_fit.fit['chi2'], fit_res.fit['chi2']
            )

    def test_loaded_fit_has_same_status(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            loaded_fit = eispac.read_fit(saved_files)
            np.testing.assert_array_equal(
                loaded_fit.fit['status'], fit_res.fit['status']
            )


class TestVerboseMode:
    """Tests for verbose mode"""

    def test_save_fit_verbose_true(self, test_data_filepath, test_template_filepath, capsys):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir, verbose=True)
            captured = capsys.readouterr()
            assert 'Saving EIS fit results' in captured.out

    def test_save_fit_verbose_false(self, test_data_filepath, test_template_filepath, capsys):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir, verbose=False)
            assert saved_files is not None


class TestFilenameGeneration:
    """Tests for output filename generation"""

    def test_filename_contains_line_name(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            filename = pathlib.Path(saved_files).name
            assert 'fe_12' in filename.lower()

    def test_filename_ends_with_fit_h5(self, test_data_filepath, test_template_filepath):
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:2, 0:2, :]
        template = eispac.EISFitTemplate.read_template(test_template_filepath)
        fit_res = eispac.fit_spectra(sub_raster, template)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            assert str(saved_files).endswith('.fit.h5')


class TestExistingFitFile:
    """Tests using the existing fit file in test data"""

    def test_load_existing_fit_file(self, test_fit_filepath):
        fit_res = eispac.read_fit(test_fit_filepath)
        assert fit_res is not None
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_resave_existing_fit(self, test_fit_filepath):
        fit_res = eispac.read_fit(test_fit_filepath)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            assert saved_files is not None
            assert pathlib.Path(saved_files).exists()

    def test_resave_and_reload_existing_fit(self, test_fit_filepath):
        fit_res = eispac.read_fit(test_fit_filepath)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = eispac.save_fit(fit_res, save_dir=tmpdir)
            reloaded_fit = eispac.read_fit(saved_files)
            assert reloaded_fit is not None
            assert reloaded_fit.n_pxls == fit_res.n_pxls
            assert reloaded_fit.n_steps == fit_res.n_steps


def test_invalid_save_dir():
    saved_files = eispac.save_fit('no result')
    assert saved_files is None


def test_invalid_save_dir_type(test_head_filepath):
    empty_fit = eispac.EISFitResult(empty=True)
    empty_fit.meta['filename_head'] = test_head_filepath
    saved_files = eispac.save_fit(empty_fit, save_dir=42)
    assert saved_files is None
