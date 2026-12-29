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

    if sys.platform.startswith('win'):
        lib_name = 'libestimateR2starGivenFieldmap.dll'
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
            ctypes.c_int,            # num_threads (<=0 means OpenMP default/OMP_NUM_THREADS)
            c_int32_p,               # best_indices
            c_double_p,              # min_residuals
            c_double_p               # residual_out (nullable)
        ]
        lib.estimateR2star_cpp.restype = None

        if hasattr(lib, 'computeResidual_cpp'):
            lib.computeResidual_cpp.argtypes = [
                c_double_p, c_double_p,  # y_real, y_imag
                c_double_p, c_double_p,  # Q_real, Q_imag
                ctypes.c_int,            # num_pixels
                ctypes.c_int,            # NUM_FMS
                ctypes.c_int,            # NUM_R2STARS
                ctypes.c_int,            # N
                ctypes.c_int,            # num_threads (<=0 means OpenMP default/OMP_NUM_THREADS)
                c_double_p               # residual_out
            ]
            lib.computeResidual_cpp.restype = None

        _cpp_lib = lib

    return _cpp_lib


def _compute_orthogonal_projectors_2col(psi_vecs, Phi):
    """Vectorized I - X (X^H X)^{-1} X^H for batch of X = diag(psi_vec) @ Phi, Phi shape (N, 2)."""
    # psi_vecs: (..., N), Phi: (N, 2)
    X = psi_vecs[..., :, np.newaxis] * Phi  # (..., N, 2)
    X0 = X[..., 0]
    X1 = X[..., 1]

    H00 = np.sum(X0.real * X0.real + X0.imag * X0.imag, axis=-1)
    H11 = np.sum(X1.real * X1.real + X1.imag * X1.imag, axis=-1)
    H01 = np.sum(np.conj(X0) * X1, axis=-1)
    det = H00 * H11 - (H01.real * H01.real + H01.imag * H01.imag)

    # Guard against near-singular matrices
    safe = np.abs(det) > 1e-30
    inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)

    inv_H00 = H11 * inv_det
    inv_H11 = H00 * inv_det
    inv_H01 = -H01 * inv_det
    inv_H10 = -np.conj(H01) * inv_det

    X_invH0 = X0 * inv_H00[..., np.newaxis] + X1 * inv_H10[..., np.newaxis]
    X_invH1 = X0 * inv_H01[..., np.newaxis] + X1 * inv_H11[..., np.newaxis]

    proj = (
        X_invH0[..., :, np.newaxis] * np.conj(X0)[..., np.newaxis, :]
        + X_invH1[..., :, np.newaxis] * np.conj(X1)[..., np.newaxis, :]
    )
    N = Phi.shape[0]
    return np.eye(N) - proj


def estimateR2starGivenFieldmap(imDataParams, algoParams, fm, return_residual=True, num_threads=None):
    try:
        precessionIsClockwise = imDataParams['PrecessionIsClockwise']
    except KeyError:
        precessionIsClockwise = 1

    if precessionIsClockwise <= 0:
        imDataParams['images'] = np.conj(imDataParams['images'])
        imDataParams['PrecessionIsClockwise'] = 1

    range_r2star = algoParams['range_r2star']
    NUM_R2STARS = round(algoParams['range_r2star'][1] / 2) + 1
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

    if Phi.shape[1] == 2:
        psi_vecs = np.exp(-r2s[:, np.newaxis] * t_flat[np.newaxis, :])  # (NUM_R2STARS, N)
        P_all = _compute_orthogonal_projectors_2col(psi_vecs, Phi)  # (NUM_R2STARS, N, N)
        P = P_all.reshape(NUM_R2STARS * N, N)
    else:
        eye_N = np.eye(N)
        P_list = []
        for k in range(NUM_R2STARS):
            Psi = np.diag(np.exp(-r2s[k] * t_flat))
            Psi_Phi = np.matmul(Psi, Phi)
            P_list.append(eye_N - np.matmul(Psi_Phi, np.linalg.pinv(Psi_Phi)))
        P = np.concatenate(P_list, axis=0)

    if num_threads is None:
        num_threads = algoParams.get('num_threads', 0) or 0
    num_threads = int(num_threads)

    cpp_lib = _get_cpp_lib()
    if cpp_lib is not None:
        # Vectorized M and Q construction matching legacy C-order row interleaving:
        # M[k, i, :] = P[i * NUM_R2STARS + k, :]
        M = P.reshape(N, NUM_R2STARS, N).transpose(1, 0, 2)  # (NUM_R2STARS, N, N)
        Q = np.matmul(M.conj().transpose(0, 2, 1), M)  # (NUM_R2STARS, N, N)

        num_channels = C * num_acqs
        images2_reordered = np.transpose(images2, (0, 1, 3, 2))
        img_real = np.ascontiguousarray(images2_reordered.real, dtype=np.float64)
        img_imag = np.ascontiguousarray(images2_reordered.imag, dtype=np.float64)

        Q_real = np.ascontiguousarray(Q.real, dtype=np.float64)
        Q_imag = np.ascontiguousarray(Q.imag, dtype=np.float64)

        num_pixels = sx * sy
        best_indices = np.zeros(num_pixels, dtype=np.int32)
        min_residuals = np.zeros(num_pixels, dtype=np.float64)

        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_int32_p = ctypes.POINTER(ctypes.c_int32)

        if return_residual:
            residual_buf = np.zeros((num_pixels, NUM_R2STARS), dtype=np.float64)
            residual_ptr = residual_buf.ctypes.data_as(c_double_p)
        else:
            residual_buf = None
            residual_ptr = ctypes.POINTER(ctypes.c_double)()

        cpp_lib.estimateR2star_cpp(
            img_real.ctypes.data_as(c_double_p),
            img_imag.ctypes.data_as(c_double_p),
            Q_real.ctypes.data_as(c_double_p),
            Q_imag.ctypes.data_as(c_double_p),
            num_pixels,
            num_channels,
            NUM_R2STARS,
            N,
            num_threads,
            best_indices.ctypes.data_as(c_int32_p),
            min_residuals.ctypes.data_as(c_double_p),
            residual_ptr
        )

        r2starmap = r2s[best_indices].reshape((sx, sy))
        residual = residual_buf.reshape((sx, sy, NUM_R2STARS)) if return_residual else None
        return r2starmap, residual

    # Fallback to Python implementation
    residual = np.zeros((sx, sy, NUM_R2STARS))
    for kx in range(sx):
        temp = np.transpose(np.squeeze(images2[kx, :, :, :]), (1, 0))
        temp = np.reshape(temp, (N, sy * C * num_acqs))
        temp2 = np.reshape(np.sum(np.abs(np.reshape(np.matmul(P, temp), (N, C * num_acqs * NUM_R2STARS * sy))) ** 2, axis=0), (NUM_R2STARS, C * num_acqs * sy))
        temp2 = np.transpose(temp2)
        temp2 = np.sum(np.reshape(temp2, (C * num_acqs, NUM_R2STARS * sy)), axis=0)
        residual[kx, :, :] = np.reshape(temp2, (sy, NUM_R2STARS))

    _, iminres = np.min(residual, axis=2), np.argmin(residual, axis=2)
    r2starmap = r2s[iminres]

    return r2starmap, residual
