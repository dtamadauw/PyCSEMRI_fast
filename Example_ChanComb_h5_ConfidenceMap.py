#%% Cell 1: Import libraries and create data
import h5py
import numpy as np
from scipy.io import loadmat
from pycsemri.fw_i2cm1i_graphcut import fw_i2cm1i_graphcut
from pycsemri.decomposeGivenFieldMapAndDampings import decomposeGivenFieldMapAndDampings
from pycsemri.computeFF import computeFF
from pycsemri.create_robust_mask import create_robust_mask
from pycsemri.fwFit_ComplexLS_1r2star import fwFit_ComplexLS_1r2star
from pycsemri.fwFit_VarproLS_1r2star import fwFit_VarproLS_1r2star
from pycsemri.calculate_snr_from_fit import calculate_snr_from_fit
from pycsemri.estimate_snr_threshold import estimate_snr_threshold
from pycsemri.confidenceMap import generate_confidence_map_dicoms
from pycsemri.VARPRO_LUT import VARPRO_LUT

#%% Cell 1: Import libraries and create data

# Open the HDF5 file
file = h5py.File('PATH TO CHANNELCOMB H5 FILE', 'r')

xres = file['Header']['ImageXRes'][0]
yres = file['Header']['ImageYRes'][0]
nslices = file['Header']['NumSlices'][0]
nTE = file['Header']['NumEchoes'][0]
TEs = file['Header']['EchoTimes'][0:nTE]
FieldStrength = file['Header']['FieldStrength'][0]

ims = np.zeros((xres, yres, nTE, nslices), dtype=np.cdouble)

# Iterate over each key
for sl in range(len(file['Data'].keys())):
    # Get the data
    key = 'Slice%d' % (sl)
    data = np.array(list(file['Data'][key]))
    data_c = data['real'] + 1j*data['imag']
    ims[:,:,:,sl] = data_c.transpose((2,1,0))


#Flip RO for DICOM output
ims = np.flip(ims, axis=1)

#%% Cell 2: Import libraries and create data

# Setup params
PROCESS_PHANTOM = 0


fatAmps = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048])
fatFreq = np.array([-3.80, -3.40, -2.60, -1.94, -0.39, 0.60])
if PROCESS_PHANTOM==1:
	fatFreq = fatFreq - 0.08

algoParams = {
    'species': [
        {
            'name': 'water',
            'frequency': np.array([0.0]),
            'relAmps': np.array([1.0])
        },
        {
            'name': 'fat',
            'frequency': fatFreq,
            'relAmps': fatAmps
        }
    ],
    'size_clique':1,
    'range_r2star':np.array([0, 1000]),
    'NUM_R2STARS':11,
    'range_fm':np.array([-250, 250]),
    'NUM_FMS':101,
    'NUM_ITERS':40,
    'SUBSAMPLE':4,#4
    'DO_OT':0,
    'LMAP_POWER':2,
    'lambda':0.02,
    'LMAP_EXTRA':0.02,
    'mu':0,
    'mask_threshold':0,
    'TRY_PERIODIC_RESIDUAL':0
}


imDataParams = {
    'TE': TEs,
    'FieldStrength':FieldStrength/10000.0,
    'PrecessionIsClockwise': -1,
    'images':np.array([0, 0])
}

water3D = np.zeros((xres, yres, nslices))
R2s3D = np.zeros((xres, yres, nslices))
PDFF3D = np.zeros((xres, yres, nslices))
snr_map = np.zeros((xres, yres, nslices))
required_snr_for_r2s = np.zeros((xres, yres, nslices))
required_snr_for_pdff = np.zeros((xres, yres, nslices))

#Determine threshold
criteria = [1.0, 5.0, 0.03]
snr_r2s, snr_pdff, r2s_axis, pdff_axis = estimate_snr_threshold(imDataParams, criteria)
#%% Cell 1: Import libraries and create data


for sl in range(1,ims.shape[3]):

    print('Slice %d'%(sl))
      
    imDataParams['images'] = ims[:,:,:,sl].reshape(xres, yres, 1, 1, nTE,1)
      
    #initParams = fw_i2cm1i_graphcut(imDataParams, algoParams)
    initParams = VARPRO_LUT(imDataParams, algoParams)

    mask = create_robust_mask(np.abs(ims[:,:,0,sl]), percentile_low=0, percentile_high=50)
    initParams['masksignal'] = mask

    #outParams = fwFit_ComplexLS_1r2star(imDataParams, algoParams, initParams)
    outParams = fwFit_VarproLS_1r2star(imDataParams, algoParams, initParams)

    R2s3D[:,:,sl] = outParams['r2starmap']
    PDFF3D[:,:,sl] = computeFF( outParams )
    water3D[:,:,sl] = outParams['water_amp']

    snr_map[:,:,sl] = calculate_snr_from_fit(imDataParams, outParams)
    required_snr_for_pdff[:,:,sl] = snr_pdff.ev(R2s3D[:,:,sl], PDFF3D[:,:,sl])
    required_snr_for_r2s[:,:,sl] = snr_r2s.ev(R2s3D[:,:,sl], PDFF3D[:,:,sl])



#%% Cell 1: Import libraries and create data


dcm_ref_dir = 'PATH TO REF DICOM'
dcm_out_dir = './'


generate_confidence_map_dicoms(
    ims, water3D, PDFF3D, R2s3D, snr_map, imDataParams,
    required_snr_for_pdff, required_snr_for_r2s,
    dcm_ref_dir,
    dcm_out_dir,
    smoothing_kernel_size=4
)


# %%
