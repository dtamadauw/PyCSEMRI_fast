import ctypes
import numpy as np
from pycsemri.estimateR2starGivenFieldmap import _get_cpp_lib, _compute_orthogonal_projectors_2col


def getPhiMatrixMultipeak(deltafs, relAmps, t):
    DF, T = np.meshgrid(deltafs, t)
    A, T2 = np.meshgrid(relAmps, t)
    Phi1 = np.exp(1j * 2 * np.pi * T * DF)
    Phi = np.column_stack((Phi1[:, 0], np.sum(Phi1[:, 1:] * A, axis=1)))
    return Phi


def computeResidual(imDataParams, algoParams, num_threads=None):
    images = imDataParams['images']
    precessionIsClockwise = imDataParams.get('PrecessionIsClockwise', 1)
    if precessionIsClockwise <= 0:
        imDataParams['images'] = np.conj(imDataParams['images'])
        imDataParams['PrecessionIsClockwise'] = 1
    gyro = 42.58
    deltaF = np.insert(gyro * (algoParams['species'][1]['frequency'] - algoParams['species'][0]['frequency']) * imDataParams['FieldStrength'], 0, 0.0)
    range_fm = algoParams['range_fm']
    t = imDataParams['TE']
    NUM_FMS = int(algoParams['NUM_FMS'])
    range_r2star = algoParams['range_r2star']
    NUM_R2STARS = int(algoParams['NUM_R2STARS'])
    sx = images.shape[0]
    sy = images.shape[1]
    N = images.shape[4]
    C = images.shape[3]
    num_acq = images.shape[5]

    if num_threads is None:
        num_threads = algoParams.get('num_threads', 0) or 0
    num_threads = int(num_threads)

    Phi = getPhiMatrixMultipeak(deltaF, algoParams['species'][1]['relAmps'], t)
    psis = np.linspace(range_fm[0], range_fm[1], NUM_FMS)
    r2s = np.linspace(range_r2star[0], range_r2star[1], NUM_R2STARS)

    if Phi.shape[1] == 2:
        # Vectorized closed-form projection tensor: shape (NUM_FMS, NUM_R2STARS, N, N)
        exponent = 1j * 2 * np.pi * psis[:, np.newaxis, np.newaxis] * t[np.newaxis, np.newaxis, :] - r2s[np.newaxis, :, np.newaxis] * np.abs(t)[np.newaxis, np.newaxis, :]
        psi_vecs = np.exp(exponent)  # (NUM_FMS, NUM_R2STARS, N)
        P_all = _compute_orthogonal_projectors_2col(psi_vecs, Phi)
    else:
        P_all = np.empty((NUM_FMS, NUM_R2STARS, N, N), dtype=complex)
        eye_N = np.eye(N)
        for kr in range(NUM_R2STARS):
            for k in range(NUM_FMS):
                Psi = np.diag(np.exp(1j * 2 * np.pi * psis[k] * t - np.abs(t) * r2s[kr]))
                Psi_Phi = Psi @ Phi
                P_all[k, kr] = eye_N - Psi_Phi @ np.linalg.pinv(Psi_Phi)

    residual = np.zeros((NUM_FMS, sx, sy))
    if C == 1:
        cpp_lib = _get_cpp_lib()
        if cpp_lib is not None and hasattr(cpp_lib, 'computeResidual_cpp'):
            Q = np.matmul(P_all.conj().transpose(0, 1, 3, 2), P_all)  # (NUM_FMS, NUM_R2STARS, N, N)
            Q_real = np.ascontiguousarray(Q.real, dtype=np.float64)
            Q_imag = np.ascontiguousarray(Q.imag, dtype=np.float64)
            num_pixels = sx * sy
            res_buf = np.empty((NUM_FMS, num_pixels), dtype=np.float64)
            c_double_p = ctypes.POINTER(ctypes.c_double)

            for ka in range(num_acq):
                y_conj = np.ascontiguousarray(images[:, :, 0, 0, :, ka].conj()).reshape(num_pixels, N)
                y_real = np.ascontiguousarray(y_conj.real, dtype=np.float64)
                y_imag = np.ascontiguousarray(y_conj.imag, dtype=np.float64)
                cpp_lib.computeResidual_cpp(
                    y_real.ctypes.data_as(c_double_p),
                    y_imag.ctypes.data_as(c_double_p),
                    Q_real.ctypes.data_as(c_double_p),
                    Q_imag.ctypes.data_as(c_double_p),
                    num_pixels,
                    NUM_FMS,
                    NUM_R2STARS,
                    N,
                    num_threads,
                    res_buf.ctypes.data_as(c_double_p)
                )
                residual += res_buf.reshape(NUM_FMS, sx, sy)
            return residual

        # Python fallback for single-coil
        for ka in range(num_acq):
            y_flat = np.ascontiguousarray(images[:, :, 0, 0, :, ka].conj()).reshape(-1, N)
            res_k_kr = np.zeros((NUM_FMS, NUM_R2STARS, sx * sy))
            for kr in range(NUM_R2STARS):
                P_kr = P_all[:, kr, :, :].reshape(NUM_FMS * N, N)
                Py = y_flat @ P_kr.T
                sq = np.sum(np.abs(Py.reshape(-1, NUM_FMS, N)) ** 2, axis=2)
                res_k_kr[:, kr, :] = sq.T
            residual += np.min(res_k_kr, axis=1).reshape(NUM_FMS, sx, sy)
    else:
        # Multi-coil fallback
        P = P_all.reshape(NUM_FMS * N, N, NUM_R2STARS)
        for ka in range(num_acq):
            for ky in range(sy):
                image_tr = np.transpose(images[:, :, :, :, :, ka], [0, 1, 2, 4, 3])
                temp = np.reshape(np.squeeze(image_tr[:, ky, :, :, :]), [sx, N * C]).conj().T
                temp = np.reshape(temp, [N, sx * C])
                temp3 = np.empty((0, NUM_FMS * sx))
                for kr in range(NUM_R2STARS):
                    bb = np.abs(np.reshape(P[:, :, kr] @ temp, [N, C * NUM_FMS * sx], order='F'))
                    temp2 = np.reshape(np.sum(bb ** 2, axis=0), [NUM_FMS, C * sx], order='F').conj().T
                    temp3 = np.append(temp3, np.reshape(np.sum(np.reshape(temp2, [C, NUM_FMS * sx], order='F'), axis=0), (1, NUM_FMS * sx)), axis=0)
                mint3 = np.min(temp3, axis=0)
                residual[:, :, ky] = np.squeeze(np.squeeze(residual[:, :, ky]).conj().T + np.reshape(mint3, [sx, NUM_FMS], order='F')).conj().T

    return residual
