import sys
import ctypes
import numpy as np
from pycsemri.getPhiMatrixMultipeak import getPhiMatrixMultipeak

try:
    import importlib.resources as resources
    has_modern_resources = hasattr(resources, 'files')
except ImportError:
    import importlib_resources as resources
    has_modern_resources = hasattr(resources, 'files')

_cpp_lib = None


def _get_cpp_lib():
    global _cpp_lib
    if _cpp_lib is not None:
        return _cpp_lib

    lib_name = None
    if sys.platform.startswith('win'):
        lib_name = 'libestimateR2starGivenFieldmap.dll'
    elif sys.platform.startswith('linux'):
        lib_name = 'libestimateR2starGivenFieldmap.so'
    elif sys.platform.startswith('darwin'):
        lib_name = 'libestimateR2starGivenFieldmap.dylib'
    else:
        lib_name = 'libestimateR2starGivenFieldmap.so'

    lib = None
    try:
        if has_modern_resources:
            lib_path = resources.files('pycsemri').joinpath(lib_name)
            with resources.as_file(lib_path) as path:
                lib = ctypes.CDLL(str(path))
        else:
            with resources.path('pycsemri', lib_name) as path:
                lib = ctypes.CDLL(str(path))
    except Exception:
        lib = None

    if lib is not None:
        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_int32_p = ctypes.POINTER(ctypes.c_int32)
        lib.estimateR2star_cpp.argtypes = [
            c_double_p, c_double_p,  # images2_real, images2_imag
            c_double_p, c_double_p,  # Q_real, Q_imag
            ctypes.c_int,            # num_pixels
            ctypes.c_int,            # num_channels
            ctypes.c_int,            # NUM_R2STARS
            ctypes.c_int,            # N
            c_int32_p,               # best_indices
            c_double_p,              # min_residuals
            c_double_p               # residual_out
        ]
        lib.estimateR2star_cpp.restype = None
        _cpp_lib = lib

    return _cpp_lib


def estimateR2starGivenFieldmap(imDataParams, algoParams, fm):
    try:
        precessionIsClockwise = imDataParams['PrecessionIsClockwise']
    except KeyError:
        precessionIsClockwise = 1

    if precessionIsClockwise <= 0:
        imDataParams['images'] = np.conj(imDataParams['images'])
        imDataParams['PrecessionIsClockwise'] = 1

    range_r2star = algoParams['range_r2star']
    NUM_R2STARS = round(algoParams['range_r2star'][1]/2)+1
    gyro = 42.58
    deltaF = np.concatenate(([0], gyro * (np.array(algoParams['species'][1]['frequency']) - algoParams['species'][0]['frequency'][0]) * imDataParams['FieldStrength']))
    relAmps = algoParams['species'][1]['relAmps']
    images = imDataParams['images']
    t = imDataParams['TE']
    t = np.reshape(t, (-1, 1))

    sx, sy, _, C, N, _ = images.shape
    num_acqs = 1  # Assuming there's only one acquisition

    images = np.transpose(images, (0, 1, 4, 3, 5, 2))
    images = np.reshape(images, (sx, sy, N, C * num_acqs))

    t_flat = np.squeeze(t)
    images2 = images * np.exp(-1j * 2 * np.pi * fm[:, :, np.newaxis, np.newaxis] * t_flat[np.newaxis, np.newaxis, :, np.newaxis])

    r2s = np.linspace(range_r2star[0], range_r2star[1], NUM_R2STARS)
    Phi = getPhiMatrixMultipeak(deltaF, relAmps, t)
    eye_N = np.eye(N)
    P_list = []
    for k in range(NUM_R2STARS):
        Psi = np.diag(np.exp(-r2s[k] * t_flat))
        Psi_Phi = np.matmul(Psi, Phi)
        P_list.append(eye_N - np.matmul(Psi_Phi, np.linalg.pinv(Psi_Phi)))
    P = np.concatenate(P_list, axis=0)

    cpp_lib = _get_cpp_lib()
    if cpp_lib is not None:
        # Precompute M and Q:
        # M_k has row i equal to P[i * NUM_R2STARS + k, :]
        M = np.zeros((NUM_R2STARS, N, N), dtype=np.complex128)
        for k in range(NUM_R2STARS):
            for i in range(N):
                M[k, i, :] = P[i * NUM_R2STARS + k, :]

        # Q_k = M_k^H @ M_k (Hermitian matrix)
        Q = np.zeros((NUM_R2STARS, N, N), dtype=np.complex128)
        for k in range(NUM_R2STARS):
            Q[k] = M[k].conj().T @ M[k]

        num_channels = C * num_acqs
        # Transpose images2 from (sx, sy, N, num_channels) to (sx, sy, num_channels, N)
        images2_reordered = np.transpose(images2, (0, 1, 3, 2))
        img_real = np.ascontiguousarray(images2_reordered.real, dtype=np.float64)
        img_imag = np.ascontiguousarray(images2_reordered.imag, dtype=np.float64)

        Q_real = np.ascontiguousarray(Q.real, dtype=np.float64)
        Q_imag = np.ascontiguousarray(Q.imag, dtype=np.float64)

        num_pixels = sx * sy
        best_indices = np.zeros(num_pixels, dtype=np.int32)
        min_residuals = np.zeros(num_pixels, dtype=np.float64)
        residual = np.zeros((num_pixels, NUM_R2STARS), dtype=np.float64)

        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_int32_p = ctypes.POINTER(ctypes.c_int32)

        cpp_lib.estimateR2star_cpp(
            img_real.ctypes.data_as(c_double_p),
            img_imag.ctypes.data_as(c_double_p),
            Q_real.ctypes.data_as(c_double_p),
            Q_imag.ctypes.data_as(c_double_p),
            num_pixels,
            num_channels,
            NUM_R2STARS,
            N,
            best_indices.ctypes.data_as(c_int32_p),
            min_residuals.ctypes.data_as(c_double_p),
            residual.ctypes.data_as(c_double_p)
        )

        r2starmap = r2s[best_indices].reshape((sx, sy))
        residual = residual.reshape((sx, sy, NUM_R2STARS))
        return r2starmap, residual

    # Fallback to Python implementation
    residual = np.zeros((sx, sy, NUM_R2STARS))
    for kx in range(sx):
        temp = np.transpose(np.squeeze(images2[kx, :, :, :]), (1, 0))
        temp = np.reshape(temp, (N, sy * C * num_acqs))
        temp2 = np.reshape(np.sum(np.abs( np.reshape(np.matmul(P, temp), (N, C*num_acqs*NUM_R2STARS*sy)))** 2, axis=0), (NUM_R2STARS, C * num_acqs * sy))
        temp2 = np.transpose(temp2)
        temp2 = np.sum(np.reshape(temp2, (C * num_acqs, NUM_R2STARS * sy)), axis=0)
        residual[kx, :, :] = np.reshape(temp2, (sy, NUM_R2STARS))

    minres, iminres = np.min(residual, axis=2), np.argmin(residual, axis=2)
    r2starmap = r2s[iminres]

    return r2starmap, residual
