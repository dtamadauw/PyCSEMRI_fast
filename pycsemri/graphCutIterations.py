import ctypes
import numpy as np
import sys
try:
    # Python 3.7+ standard library
    from importlib import resources
    # Check for the modern 'files' API introduced in 3.9
    has_modern_resources = hasattr(resources, 'files')
except ImportError:
    # Backport for Python 3.6
    import importlib_resources as resources
    has_modern_resources = hasattr(resources, 'files')


_lib = None

def _get_lib():
    global _lib
    if _lib is not None:
        return _lib

    lib_name = None
    if sys.platform.startswith('win'):
        lib_name = 'libgraphCutIterations.dll'
    elif sys.platform.startswith('linux'):
        lib_name = 'libgraphCutIterations.so'
    elif sys.platform.startswith('darwin'): # macOS
        lib_name = 'libgraphCutIterations.dylib'

    lib = None
    candidate_names = [lib_name, 'libgraphCutIterations_fast.so']
    for cand in candidate_names:
        try:
            if has_modern_resources:
                lib_path = resources.files('pycsemri').joinpath(cand)
                with resources.as_file(lib_path) as path:
                    lib = ctypes.CDLL(str(path))
            else:
                with resources.path('pycsemri', cand) as path:
                    lib = ctypes.CDLL(str(path))
            if lib is not None:
                break
        except Exception:
            continue

    lib.graphCutIterations_c_wrapper.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.complex128, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_int, ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_bool)),
        ctypes.c_char_p
    ]
    lib.graphCutIterations_c_wrapper.restype = None
    _lib = lib
    return _lib


def graphCutIterations(imDataParams, algoParams, residual, lmap, cur_ind):

    residual_p = np.ascontiguousarray(residual, dtype=np.float64)
    lmap_p = np.ascontiguousarray(lmap, dtype=np.float64)
    cur_ind_p = np.ascontiguousarray(cur_ind, dtype=np.float64)
    images = np.empty((0,), dtype=np.complex128)  # Unused by C++ wrapper; avoid copying full image buffer
    TE = np.ascontiguousarray(imDataParams['TE'], dtype=np.float64)
    fat_freq_list = algoParams['species'][1]['frequency']
    fat_freq = np.ascontiguousarray(fat_freq_list, dtype=np.float64)
    range_fm = np.ascontiguousarray(algoParams['range_fm'], dtype=np.float64)
    sx, sy, N, C, num_acqs, phase = imDataParams['images'].shape

    CPP_OUTPUT_DIR = './'
    lib = _get_lib()


    fm_out_ptr, mask_out_ptr = ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_bool)()

    lib.graphCutIterations_c_wrapper(sx, sy, num_acqs, len(TE), images, TE, imDataParams['FieldStrength'], 
                                     fat_freq, len(fat_freq_list), algoParams['lambda'], range_fm, algoParams['NUM_FMS'],
                                    algoParams['NUM_ITERS'], algoParams['size_clique'], residual_p, lmap_p, cur_ind_p, 
                                    ctypes.byref(fm_out_ptr), 
                                    ctypes.byref(mask_out_ptr), 
                                    CPP_OUTPUT_DIR.encode('utf-8'))

    array_size = sx * sy
    fm_array = np.ctypeslib.as_array(fm_out_ptr, shape=(array_size,))
    mask_array = np.ctypeslib.as_array(mask_out_ptr, shape=(array_size,))
    fm = np.copy(np.reshape(fm_array, (sx, sy)))
    masksignal = np.copy(np.reshape(mask_array, (sx, sy)))
    lib.free_memory_cpp(fm_out_ptr)
    lib.free_memory_cpp(mask_out_ptr)
    
    return fm, masksignal
        

