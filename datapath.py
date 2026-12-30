#!/usr/bin/env python

# Description : Data folder of hdf5 files, set by the environment variable FLUCTANA_DATA
#
# $FLUCTANA_DATA/
#   KSTAR/  ecei_data, bes_data, mir_data, EFIT01, ...
#   DIIID/  bes_data, ecei_data, keydiag_data, EFIT01, ...
#   HL-3/
#   WEST/

import os


def data_path(folder, default):
    # IN : folder in FLUCTANA_DATA (e.g. 'KSTAR/bes_data'), default path used if FLUCTANA_DATA is not set
    # OUT : path ending with '/'
    root = os.environ.get('FLUCTANA_DATA')
    if root:
        return os.path.join(os.path.abspath(os.path.expanduser(root)), folder, '')
    return default
