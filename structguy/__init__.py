# Legacy branch compatibility: structman's msgpack encoder calls np.save(..., fix_imports=False),
# which numpy >= 2.4 rejects. That path is taken for object-dtype and non-contiguous arrays,
# which the legacy SampleSpace contains. Replace the function inside this package's process
# (and every Ray worker importing structguy) without touching the shared structman install.
try:
    from io import BytesIO as _BytesIO
    import numpy as _np
    from structman.base_utils import custom_encoder as _ce

    _orig_ndarray_to_npy_bytes = _ce.ndarray_to_npy_bytes

    def _ndarray_to_npy_bytes(array):
        if array.dtype.hasobject or not array.flags.c_contiguous:
            memfile = _BytesIO()
            _np.save(memfile, array, allow_pickle=True)
            return memfile.getvalue()
        return _orig_ndarray_to_npy_bytes(array)

    _ce.ndarray_to_npy_bytes = _ndarray_to_npy_bytes
except ImportError:
    pass
