conda deactivate
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc11-opt/setup.sh
python -m ipykernel install --user --name lcg105 --display-name "LCG 105"
jupyter notebook
