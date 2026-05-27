### Preprocessing 
generate train & test samples
```
cd resolved/
. env.sh
run preprocessing_resolved.ipynb
```
### Training
Using GPU 
```
run YH_resolved_training.ipynb 
```

### Validation and generating input root files for flashggfinalfit ws
Run Locally for testing
--inputFHFiles : Your FH signal HiggsDNA output parquet path
--inputBKGFiles : Your diphoton+jets and datadriven backgrounds output parquet path
--data : Your Data HiggsDNA output parquet path
--output : Your PNN validation root files output path
```
. val_env.sh
python create_YHcat34.py --inputFHFiles "['/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/YHFH17_Xto1TeV/NMSSM_XToYHTo2G2WTo2G4Q_MX-1000_MY-250_TuneCP5_13TeV-madgraph-pythia8_2017/merged_nominal.parquet']"  --inputBKGFiles "['/eos/user/s/shsong/HiggsDNA/datadriven/DiPhotonJetsBox_2017_cat3_kinematic_reweighted.parquet','/eos/user/s/shsong/HiggsDNA/datadriven/DiPhotonJetsBox_2017_cat4_kinematic_reweighted.parquet','/eos/user/s/shsong/HiggsDNA/datadriven/DatadrivenQCD_2017_cat3_reweighted.parquet','/eos/user/s/shsong/HiggsDNA/datadriven/DatadrivenQCD_2017_cat4_reweighted.parquet']"  --year 2017 --data /eos/user/s/shsong/HiggsDNA/UL17data/merged_nominal.parquet --output /eos/user/s/shsong/YHPNNtest/
```

Submit condor jobs (Lxplus AFS)
```
. vs.sh
mkdir ./condor_logs/cat34/
condor_submit submit_2017_YHcat34.jdl
```

