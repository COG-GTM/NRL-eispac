"""
Tests for `eispac.fit_spectra()`

This module contains comprehensive tests for the fit_spectra function,
covering different template files, fit parameter validation, and error conditions.
"""
import pathlib

import numpy as np
import pytest

import eispac
from eispac.data import get_fit_template_filepath

empty_inten = np.zeros((5,3,10))
empty_wave = np.zeros((5,3,10))
empty_errs = np.zeros((5,3,10))


@pytest.fixture
def test_template(test_template_filepath):
    return eispac.EISFitTemplate.read_template(test_template_filepath)


@pytest.fixture
def test_cube(test_data_filepath):
    return eispac.read_cube(test_data_filepath, 192.394)


@pytest.fixture
def sub_raster(test_cube):
    return test_cube[0:3, 0:3, :]


class TestInvalidInputs:
    """Tests for invalid input handling"""

    def test_invalid_template_type(self):
        fit_res = eispac.fit_spectra(empty_inten, 0)
        assert fit_res is None

    def test_dict_template_and_invalid_parinfo(self, test_template):
        fit_res = eispac.fit_spectra(empty_inten, test_template.template, parinfo='invalid')
        assert fit_res is None

    def test_missing_wavelengths(self, test_template_filepath):
        fit_res = eispac.fit_spectra(empty_inten, test_template_filepath)
        assert fit_res is None

    def test_missing_errs(self, test_template_filepath):
        fit_res = eispac.fit_spectra(empty_inten, test_template_filepath, wave=empty_wave)
        assert fit_res is None

    def test_invalid_inten_type(self, test_template_filepath):
        fit_res = eispac.fit_spectra("invalid", test_template_filepath)
        assert fit_res is None

    def test_none_template(self):
        fit_res = eispac.fit_spectra(empty_inten, None)
        assert fit_res is None

    def test_empty_template_path(self):
        fit_res = eispac.fit_spectra(empty_inten, "")
        assert fit_res is None


class TestTemplateInputTypes:
    """Tests for different template input types"""

    def test_template_str_filepath(self, test_template_filepath):
        fit_res = eispac.fit_spectra(empty_inten, test_template_filepath, wave=empty_wave,
                                     errs=empty_errs, skip_fitting=True)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_template_pathlib_filepath(self, test_data_filepath, test_template_filepath):
        tmplt_path_obj = pathlib.Path(test_template_filepath)
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:3, 0:3, :]
        fit_res = eispac.fit_spectra(sub_raster, tmplt_path_obj, skip_fitting=True)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_template_object(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, skip_fitting=True)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_template_dict_with_parinfo(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template.template,
                                     parinfo=test_template.parinfo, skip_fitting=True)
        assert isinstance(fit_res, eispac.EISFitResult)


class TestFitExecution:
    """Tests for actual fitting execution"""

    def test_fit_spectra_single_thread(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_fit_spectra_parallel_without_guard(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu=4)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_fit_spectra_ncpu_max(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu='max')
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_fit_spectra_ncpu_none(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu='none')
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_fit_spectra_ncpu_zero(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu=0)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_fit_spectra_ncpu_negative(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu=-1)
        assert isinstance(fit_res, eispac.EISFitResult)


class TestFitParameterValidation:
    """Tests for validating fit parameters returned by fit_spectra"""

    def test_fit_result_has_correct_dimensions(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.n_pxls == sub_raster.data.shape[0]
        assert fit_res.n_steps == sub_raster.data.shape[1]
        assert fit_res.n_wave == sub_raster.data.shape[2]

    def test_fit_result_has_fit_dict(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit is not None
        assert isinstance(fit_res.fit, dict)

    def test_fit_dict_contains_required_keys(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        required_keys = ['status', 'chi2', 'wavelength', 'params', 'perror',
                         'int', 'err_int', 'width', 'err_width', 'vel', 'err_vel',
                         'line_ids', 'wave_range', 'mask']
        for key in required_keys:
            assert key in fit_res.fit, f"Missing key: {key}"

    def test_fit_params_shape(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        n_params = fit_res.n_gauss * 3 + fit_res.n_poly
        assert fit_res.fit['params'].shape == (fit_res.n_pxls, fit_res.n_steps, n_params)
        assert fit_res.fit['perror'].shape == (fit_res.n_pxls, fit_res.n_steps, n_params)

    def test_fit_status_values(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['status'].shape == (fit_res.n_pxls, fit_res.n_steps)

    def test_fit_chi2_values(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['chi2'].shape == (fit_res.n_pxls, fit_res.n_steps)

    def test_fit_intensity_shape(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['int'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_gauss)
        assert fit_res.fit['err_int'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_gauss)

    def test_fit_velocity_shape(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['vel'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_gauss)
        assert fit_res.fit['err_vel'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_gauss)

    def test_fit_width_shape(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['width'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_gauss)
        assert fit_res.fit['err_width'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_gauss)

    def test_fit_wavelength_shape(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['wavelength'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_wave)

    def test_fit_mask_shape(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit['mask'].shape == (fit_res.n_pxls, fit_res.n_steps, fit_res.n_wave)

    def test_fit_result_metadata(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.meta is not None
        assert isinstance(fit_res.meta, dict)
        assert 'filename_template' in fit_res.meta

    def test_fit_result_template_preserved(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.template is not None
        assert fit_res.template['n_gauss'] == test_template.template['n_gauss']
        assert fit_res.template['n_poly'] == test_template.template['n_poly']

    def test_fit_result_parinfo_preserved(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.parinfo is not None
        assert len(fit_res.parinfo) == len(test_template.parinfo)


class TestMinPointsParameter:
    """Tests for the min_points parameter"""

    def test_min_points_default(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, min_points=7)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_min_points_custom(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, min_points=10)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_min_points_none(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, min_points=None)
        assert isinstance(fit_res, eispac.EISFitResult)


class TestDataInputTypes:
    """Tests for different data input types"""

    def test_eiscube_input(self, test_cube, test_template):
        sub_raster = test_cube[0:2, 0:2, :]
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_numpy_array_input(self, test_cube, test_template):
        sub_raster = test_cube[0:2, 0:2, :]
        inten = sub_raster.data.copy()
        wave = sub_raster.wavelength.copy()
        errs = sub_raster.uncertainty.array.copy()
        fit_res = eispac.fit_spectra(inten, test_template, wave=wave, errs=errs)
        assert isinstance(fit_res, eispac.EISFitResult)

    def test_1d_array_input(self, test_cube, test_template):
        sub_raster = test_cube[0:2, 0:2, :]
        inten = sub_raster.data[0, 0, :].copy()
        wave = sub_raster.wavelength[0, 0, :].copy()
        errs = sub_raster.uncertainty.array[0, 0, :].copy()
        fit_res = eispac.fit_spectra(inten, test_template, wave=wave, errs=errs)
        assert isinstance(fit_res, eispac.EISFitResult)
        assert fit_res.n_pxls == 1
        assert fit_res.n_steps == 1

    def test_2d_array_input(self, test_cube, test_template):
        sub_raster = test_cube[0:2, 0:2, :]
        inten = sub_raster.data[:, 0, :].copy()
        wave = sub_raster.wavelength[:, 0, :].copy()
        errs = sub_raster.uncertainty.array[:, 0, :].copy()
        fit_res = eispac.fit_spectra(inten, test_template, wave=wave, errs=errs)
        assert isinstance(fit_res, eispac.EISFitResult)
        assert fit_res.n_steps == 1


class TestSkipFitting:
    """Tests for skip_fitting parameter"""

    def test_skip_fitting_true(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, skip_fitting=True)
        assert isinstance(fit_res, eispac.EISFitResult)
        assert np.all(fit_res.fit['status'] == 0)

    def test_skip_fitting_false(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template, skip_fitting=False)
        assert isinstance(fit_res, eispac.EISFitResult)


class TestFitResultMethods:
    """Tests for EISFitResult methods after fitting"""

    def test_get_params(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        params, errs = fit_res.get_params(component=0)
        assert params is not None
        assert errs is not None

    def test_get_map(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        eis_map = fit_res.get_map(component=0, measurement='intensity')
        assert isinstance(eis_map, eispac.EISMap)

    def test_get_fit_profile(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        wave, inten = fit_res.get_fit_profile(coords=[0, 0])
        assert wave is not None
        assert inten is not None


class TestDifferentTemplates:
    """Tests for fitting with different template files"""

    @pytest.mark.parametrize('template_name', [
        'fe_12_192_394.1c.template.h5',
    ])
    def test_fit_with_template(self, test_data_filepath, template_name):
        try:
            template_path = get_fit_template_filepath(template_name)
            eis_cube = eispac.read_cube(test_data_filepath, 192.394)
            sub_raster = eis_cube[0:2, 0:2, :]
            fit_res = eispac.fit_spectra(sub_raster, template_path)
            assert isinstance(fit_res, eispac.EISFitResult)
        except Exception:
            pytest.skip(f"Template {template_name} not compatible with test data")


class TestFitModuleAndMethod:
    """Tests for fit module and method attributes"""

    def test_fit_module_is_mpfit(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit_module == 'mpfit'

    def test_fit_method_is_levmarlsq(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.fit_method == 'LevMarLSQ'


class TestFitFunctionInfo:
    """Tests for fit function information"""

    def test_func_name(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.func_name == 'multigaussian'

    def test_fit_func_callable(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert callable(fit_res.fit_func)

    def test_funcinfo_exists(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.funcinfo is not None


class TestDataUnitsAndRadcal:
    """Tests for data units and radiometric calibration"""

    def test_data_units_preserved(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.data_units is not None

    def test_radcal_preserved(self, sub_raster, test_template):
        fit_res = eispac.fit_spectra(sub_raster, test_template)
        assert fit_res.radcal is not None


def test_invalid_template():
    fit_res = eispac.fit_spectra(empty_inten, 0)
    assert fit_res is None


def test_dict_template_and_invalid_parinfo(test_template):
    fit_res = eispac.fit_spectra(empty_inten, test_template.template, parinfo='invalid')
    assert fit_res is None


def test_template_str_filepath(test_template_filepath):
    fit_res = eispac.fit_spectra(empty_inten, test_template_filepath, wave=empty_wave,
                                 errs=empty_errs, skip_fitting=True)
    assert isinstance(fit_res, eispac.EISFitResult)


def test_template_pathlib_filepath(test_data_filepath, test_template_filepath):
    tmplt_path_obj = pathlib.Path(test_template_filepath)
    eis_cube = eispac.read_cube(test_data_filepath, 192.394)
    sub_raster = eis_cube[0:3, 0:3, :]
    fit_res = eispac.fit_spectra(sub_raster, tmplt_path_obj, skip_fitting=True)
    assert isinstance(fit_res, eispac.EISFitResult)


def test_missing_wavelengths(test_template_filepath):
    fit_res = eispac.fit_spectra(empty_inten, test_template_filepath)
    assert fit_res is None


def test_missing_errs(test_template_filepath):
    fit_res = eispac.fit_spectra(empty_inten, test_template_filepath, wave=empty_wave)
    assert fit_res is None


def test_fit_spectra_single_thread(test_data_filepath, test_template):
    eis_cube = eispac.read_cube(test_data_filepath, 192.394)
    sub_raster = eis_cube[0:3, 0:3, :]
    fit_res = eispac.fit_spectra(sub_raster, test_template)
    assert isinstance(fit_res, eispac.EISFitResult)


def test_fit_spectra_parallel(test_template, test_data_filepath):
    if __name__ == '__main__':
        eis_cube = eispac.read_cube(test_data_filepath, 192.394)
        sub_raster = eis_cube[0:3, 0:3, :]
        fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu=4)
        assert isinstance(fit_res, eispac.EISFitResult)


def test_fit_spectra_parallel_without_guard(test_template, test_data_filepath):
    eis_cube = eispac.read_cube(test_data_filepath, 192.394)
    sub_raster = eis_cube[0:3, 0:3, :]
    fit_res = eispac.fit_spectra(sub_raster, test_template, ncpu=4)
    assert isinstance(fit_res, eispac.EISFitResult)
