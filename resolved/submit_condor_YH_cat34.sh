#!/bin/bash
echo "Starting job on " `date`
echo "Running on: `uname -a`"
echo "System software: `cat /etc/redhat-release`"
source /cvmfs/cms.cern.ch/cmsset_default.sh
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc11-opt/setup.sh
cp ${3}create_YHcat34.py . 
echo "========================================="
echo "cat create_YHcat34.py"
echo "..."
cat create_YHcat34.py
echo "..."
echo "========================================="
python create_YHcat34.py --inputFHFiles ${1} --inputBKGFiles ${2} --year ${5} --data ${6} --output ${4}
cd ${_CONDOR_SCRATCH_DIR}
rm create_YHcat34.py