import os
import warnings

import numpy as np
import pytest

from matio import load_from_mat, save_to_mat
from matio.utils.matclass import MatlabOpaque
from matio.utils.matheaders import MCOS_MAGIC_NUMBER

files = [("test_nested_v1_v7.mat", "v7"), ("test_nested_v1_v73.mat", "v7.3")]


@pytest.mark.parametrize("filename, version", files)
class TestLoadNestedV1:

    def test_nested_v1(self, filename, version):
        """Test reading objects saved as nested FileWrapper__ v1 stream"""
        file_path = os.path.join(os.path.dirname(__file__), "data", filename)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mdict = load_from_mat(file_path, variable_names=["param"])

        assert isinstance(mdict["param"], MatlabOpaque)
        assert mdict["param"].classname == "Simulink.Parameter"

        coder_info = mdict["param"].properties["CoderInfo"]
        assert isinstance(coder_info, MatlabOpaque)
        assert coder_info.classname == "Simulink.CoderInfo"
        assert coder_info.properties["StorageClass"] == "ExportedGlobal"


@pytest.mark.parametrize("version", ["v7", "v7.3"])
def test_empty_ref_without_class_id(version, tmp_path):
    """Test that empty object references without class ID stay raw and can be saved"""
    ref = np.array([[MCOS_MAGIC_NUMBER], [2], [0], [1]], dtype=np.uint32)
    path = tmp_path / "empty_ref.mat"
    save_to_mat(path, {"obj": MatlabOpaque({"a": ref}, "EmptyRef")}, version=version)

    obj = load_from_mat(path)["obj"]
    np.testing.assert_array_equal(obj.properties["a"], ref, strict=True)
    save_to_mat(path, {"obj": obj}, version=version)
