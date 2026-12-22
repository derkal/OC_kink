import glob

import numpy as np
import astropy.io.fits as pyfits


def doit():
    fs = glob.glob('../ting_streams/datas/data_2312/*/*its')
    radecs = []
    objects = []
    epochs = []
    for f in fs:
        hdr = pyfits.getheader(f)
        epochs.append(hdr['EPOCH'])
        objects.append(hdr['OBJECT'])
        radecs.append((np.round(hdr['MEANRA'], 3), np.round(hdr['MEANDEC'],
                                                            3)))
    uradec, idx = np.unique(radecs, axis=0, return_index=True)
    return uradec, np.array(epochs)[idx], np.array(objects)[idx]


if __name__ == '__main__':
    doit()
