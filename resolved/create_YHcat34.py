import matplotlib.pyplot as plt
import awkward as ak
import sys
debug=False
import numpy as np
import os
import vector
vector.register_awkward()
import mplhep as hep
hep.style.use(hep.style.CMS)
import re
import pandas as pd
import glob
from scipy.optimize import minimize
import argparse
import random
from tqdm import tqdm
import ast
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
def str_to_list(arg):
    return ast.literal_eval(arg)
parser = argparse.ArgumentParser(description='Process some integers.')
parser.add_argument('--inputFHFiles',type=str_to_list, help='inputFHFiles List')
parser.add_argument('--inputBKGFiles',type=str_to_list, help='input pp and dd Files List')
parser.add_argument('--data',type=str,default="/eos/user/s/shsong/HiggsDNA/UL18data/merged_nominal.parquet", help='data file')
parser.add_argument('--year',type=str,default="2017", help='year')
parser.add_argument('--output',type=str,default="/eos/cms/store/group/phys_b2g/shsong/YH_flashggws/cat34/", help='output')
parser.add_argument('--model',type=str,default="/eos/user/s/shsong/PNN_YHwwgg/resolved_FHSL/result/DNN_epoch20_corrgloParT/best_model.pth", help='model file') #SW preapproval
parser.add_argument('--scalar',type=str,default="/eos/user/s/shsong/PNN_YHwwgg/resolved_FHSL/result/DNN_epoch20_corrgloParT/scaler_params.json", help='scalar file') #SW preapproval


args = parser.parse_args()
outputpath= args.output
datapath = args.data
model_path = args.model
scalar_path = args.scalar
year = args.year
sys.path.append("/eos/user/s/shsong/pkgs_condor/parquet_to_root-0.3.0")
sys.path.append("/eos/user/s/shsong/pkgs_condor/bayesian-optimization-1.4.3")    
from parquet_to_root import parquet_to_root
from bayes_opt import BayesianOptimization
from bayes_opt.util import UtilityFunction

input_features = ['mx','my','Diphoton_ptom','Diphoton_eta', 'Diphoton_phi','Diphoton_minID_modified','Diphoton_maxID_modified', 'LeadPhoton_ptom','SubleadPhoton_ptom',"LeadPhoton_eta", "LeadPhoton_phi","SubleadPhoton_eta","SubleadPhoton_phi",'Diphoton_dR','Diphoton_dEta','jet_1_2_pt','jet_1_2_mass','jet_1_2_dR','jet_1_pt','jet_2_pt','jet_1_mass','jet_2_mass','photon1_jet1_dR','photon1_jet2_dR','photon1_jet1_2_dR','Diphoton_jet1_2_dR','Diphoton_jet1_dR','Diphoton_jet2_dR','photon2_jet1_dR','photon2_jet2_dR','photon2_jet1_2_dR','Diphoton_jet_1_2_dEta','Diphoton_jet_1_dEta','Diphoton_jet_2_dEta','Diphoton_jet_1_2_dPhi','Diphoton_jet_1_dPhi','Diphoton_jet_2_dPhi', 'PuppiMET_pt','PuppiMET_sumEt', 'nGoodAK4jets','nGoodisoleptons', 'nGoodAK8jets','muon_iso_pt','electron_iso_pt','muon_iso_mass','electron_iso_mass','jet_1_eta','jet_2_eta','leading_bscore','subleading_bscore','sum_two_max_bscores','electrons_all_2_pt','electrons_all_2_eta','electrons_all_2_phi','electrons_all_2_mass','muons_all_2_pt','muons_all_2_eta','muons_all_2_phi','muons_all_2_mass'] #SW preapproval
class MultiClassDNN_model(nn.Module): #SW preapproval
    def __init__(self, input_size, output_size):
        super(MultiClassDNN_model, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 128*8),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128*8, 128*4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128*4, 128*2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128*2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, output_size)
        )

    def forward(self, x):
        out = self.fc(x)
        return out
class Preprocessing:
    def __init__(self):
        pass
    def get_input_features(self):
        input_features = ['mx','my','Diphoton_ptom','Diphoton_eta', 'Diphoton_phi','Diphoton_minID_modified','Diphoton_maxID_modified', 'LeadPhoton_ptom','SubleadPhoton_ptom',"LeadPhoton_eta", "LeadPhoton_phi","SubleadPhoton_eta","SubleadPhoton_phi",'Diphoton_dR','Diphoton_dEta','jet_1_2_pt','jet_1_2_mass','jet_1_2_dR','jet_1_pt','jet_2_pt','jet_1_mass','jet_2_mass','photon1_jet1_dR','photon1_jet2_dR','photon1_jet1_2_dR','Diphoton_jet1_2_dR','Diphoton_jet1_dR','Diphoton_jet2_dR','photon2_jet1_dR','photon2_jet2_dR','photon2_jet1_2_dR','Diphoton_jet_1_2_dEta','Diphoton_jet_1_dEta','Diphoton_jet_2_dEta','Diphoton_jet_1_2_dPhi','Diphoton_jet_1_dPhi','Diphoton_jet_2_dPhi', 'PuppiMET_pt','PuppiMET_sumEt', 'nGoodAK4jets','nGoodisoleptons', 'nGoodAK8jets','muon_iso_pt','electron_iso_pt','muon_iso_mass','electron_iso_mass','jet_1_eta','jet_2_eta','leading_bscore','subleading_bscore','sum_two_max_bscores','electrons_all_2_pt','electrons_all_2_eta','electrons_all_2_phi','electrons_all_2_mass','muons_all_2_pt','muons_all_2_eta','muons_all_2_phi','muons_all_2_mass']#SW preapproval
        return input_features
    
    def add_input_features(self, events):
        # add the input features to the origin samples
        # all 4D objects
        jet_1_4D = vector.obj(pt=events.jet_1_pt, eta=events.jet_1_eta, phi=events.jet_1_phi, mass=events.jet_1_mass)
        jet_2_4D = vector.obj(pt=events.jet_2_pt, eta=events.jet_2_eta, phi=events.jet_2_phi, mass=events.jet_2_mass)
        
        photon_1_4D = vector.obj(pt=events.LeadPhoton_pt, eta=events.LeadPhoton_eta, phi=events.LeadPhoton_phi, mass=np.zeros_like(events.LeadPhoton_pt))
        photon_2_4D = vector.obj(pt=events.SubleadPhoton_pt, eta=events.SubleadPhoton_eta, phi=events.SubleadPhoton_phi, mass=np.zeros_like(events.SubleadPhoton_pt))
        # Photons
        events['Diphoton_ptom'] = events['Diphoton_pt']/events['Diphoton_mass']
        events['LeadPhoton_ptom'] = events['LeadPhoton_pt']/events['Diphoton_mass']
        events['SubleadPhoton_ptom'] = events['SubleadPhoton_pt']/events['Diphoton_mass']
        events['Diphoton_dR'] = events['Diphoton_dR']
        events['Diphoton_dEta'] = photon_1_4D.deltaeta(photon_2_4D)
        # HWW candidates
        events['jet_1_2_pt'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), (jet_1_4D + jet_2_4D).pt, -999)
        events['jet_1_2_mass'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), (jet_1_4D + jet_2_4D).mass, -999)
        events['jet_1_2_dR'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), jet_1_4D.deltaR(jet_2_4D), -999)
        events['jet_1_pt'] = jet_1_4D.pt
        events['jet_2_pt'] = np.where(jet_2_4D.pt>0, jet_2_4D.pt, -999)
        events['jet_1_mass'] = np.where(jet_1_4D.pt>0, jet_1_4D.mass, -999)
        events['jet_2_mass'] = np.where(jet_2_4D.pt>0, jet_2_4D.mass, -999)
        # angular separation
        events['photon1_jet1_dR'] = photon_1_4D.deltaR(jet_1_4D)
        events['photon1_jet2_dR'] = photon_1_4D.deltaR(jet_2_4D)
        events['photon1_jet1_2_dR'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), photon_1_4D.deltaR(jet_1_4D + jet_2_4D), -999)
        
        events['Diphoton_jet1_2_dR'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), (photon_1_4D + photon_2_4D).deltaR(jet_1_4D + jet_2_4D), -999)
        events['Diphoton_jet1_dR'] = (photon_1_4D + photon_2_4D).deltaR(jet_1_4D)
        events['Diphoton_jet2_dR'] = np.where(jet_2_4D.pt>0, (photon_1_4D + photon_2_4D).deltaR(jet_2_4D), -999)
        
        events['photon2_jet1_dR'] = photon_2_4D.deltaR(jet_1_4D)
        events['photon2_jet2_dR'] = np.where(jet_2_4D.pt>0, photon_2_4D.deltaR(jet_2_4D), -999)
        events['photon2_jet1_2_dR'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), photon_2_4D.deltaR(jet_1_4D + jet_2_4D), -999)
        
        events['Diphoton_jet_1_2_dEta'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), (photon_1_4D + photon_2_4D).deltaeta(jet_1_4D + jet_2_4D), -999)
        events['Diphoton_jet_1_dEta'] = (photon_1_4D + photon_2_4D).deltaeta(jet_1_4D)
        events['Diphoton_jet_2_dEta'] = np.where(jet_2_4D.pt>0, (photon_1_4D + photon_2_4D).deltaeta(jet_2_4D), -999)
        
        events['Diphoton_jet_1_2_dPhi'] = np.where((jet_1_4D.pt>0) & (jet_2_4D.pt>0), (photon_1_4D + photon_2_4D).deltaphi(jet_1_4D + jet_2_4D), -999)
        events['Diphoton_jet_1_dPhi'] = (photon_1_4D + photon_2_4D).deltaphi(jet_1_4D)
        events['Diphoton_jet_2_dPhi'] = np.where(jet_2_4D.pt>0, (photon_1_4D + photon_2_4D).deltaphi(jet_2_4D), -999)
        
        bscore_array = ak.Array(ak.to_pandas(events[['jet_1_btagDeepFlavB', 'jet_2_btagDeepFlavB', 'jet_3_btagDeepFlavB', 'jet_4_btagDeepFlavB', 'jet_5_btagDeepFlavB', 'jet_6_btagDeepFlavB']]).values)
        bscore_array = ak.sort(bscore_array, ascending=False)
        events['leading_bscore'] = bscore_array[:,0]
        events['subleading_bscore'] = bscore_array[:,1]
        events['thirdleading_bscore'] = bscore_array[:,2]
        events['fourthleading_bscore'] = bscore_array[:,3]
        events['sum_two_max_bscores'] = bscore_array[:,0] + bscore_array[:,1]
        
        return events

    def get_FHSL_samples(self, file):
        events = ak.from_parquet(file)
        mx = file.split('MX-')[1].split('_')[0]
        my = file.split('MY-')[1].split('_')[0]
        events['mx'] = int(mx)
        events['my'] = int(my)
        events_cat4 = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events_cat4['target']  = 2
        events_cat4 = self.add_input_features(events_cat4)
        events_cat4['type'] = 'FH_sig'
        events_cat3 = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events_cat3['target']  = 3
        events_cat3 = self.add_input_features(events_cat3)
        events_cat3['type'] = 'SL_sig'
        if (len(events_cat3) >10000) & (year == "2017"):
            events_cat3_rest = events_cat3[10000:]
            reweight_cat3 = ak.sum(events_cat3.weight_central)/ak.sum(events_cat3_rest.weight_central)
            events_cat3_rest['weight_central'] = events_cat3_rest['weight_central'] * reweight_cat3
        else:
            events_cat3_rest = events_cat3
        if (len(events_cat4) >10000) & (year == "2017"):
            events_cat4_rest = events_cat4[10000:]
            reweight_cat4 = ak.sum(events_cat4.weight_central)/ak.sum(events_cat4_rest.weight_central)
            events_cat4_rest['weight_central'] = events_cat4_rest['weight_central'] * reweight_cat4
        else:
            events_cat4_rest = events_cat4
        events = ak.concatenate([events_cat4_rest, events_cat3_rest])
        del events_cat3, events_cat4, events_cat3_rest, events_cat4_rest
        return events


    def get_FH_dd_bkg_samples(self, events, mx, my):
        events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 0
        events['type'] = 'FH_dd_bkg'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)        
        return events
    def get_FH_pp_bkg_samples(self, events, mx, my):
        events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 0
        events['type'] = 'FH_pp_bkg'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)   
        return events
    def get_SL_dd_bkg_samples(self, events, mx, my):
        events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 1
        events['type'] = 'SL_dd_bkg'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)        
        return events
    def get_SL_pp_bkg_samples(self, events, mx, my):
        events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 1
        events['type'] = 'SL_pp_bkg'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)   
        return events
   
    def get_data_samples(self, events, mx, my):
        events = events[((events['category'] == 3) | (events['category'] == 4)) & ((events['Diphoton_minID_modified'] >-0.7)) ]
        events['target']  = -999
        events['type'] = 'data'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)
        return events
    def get_FH_singleH_bkg_samples(self, events, mx, my):
        events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 2
        events['type'] = 'FH_singleH_bkg'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)   
        events_rest = events[10000:]
        reweight_sf = ak.sum(events.weight_central)/ak.sum(events_rest.weight_central)
        events_rest['weight_central'] = events_rest['weight_central'] * reweight_sf        
        return events_rest
    
    
    def get_SL_singleH_bkg_samples(self, events, mx, my):
        events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 1
        events['type'] = 'SL_singleH_bkg'
        events['mx'] = int(mx)
        events['my'] = int(my)
        events = self.add_input_features(events)   
        return events
        
    def reweight_nD(self, events_data, events_bkg_pp, events_bkg_dd, weight_data, weight_bkg_pp, weight_bkg_dd, var_name_list, bins_list):
        for i in range(len(var_name_list)):
            data_array = np.array(events_data[var_name_list[i]])
            bkg_array_pp = np.array(events_bkg_pp[var_name_list[i]])
            bkg_array_dd = np.array(events_bkg_dd[var_name_list[i]])
            weight_bkg_dd = np.array(weight_bkg_dd)
            weight_bkg_pp = np.array(weight_bkg_pp)
            data_array_sideband = np.array(events_data[(events_data.Diphoton_mass<115)|(events_data.Diphoton_mass>135)][var_name_list[i]])
            weight_data_sideband = np.array(weight_data[(events_data.Diphoton_mass<115)|(events_data.Diphoton_mass>135)])
            bkg_array_pp_sideband = np.array(events_bkg_pp[(events_bkg_pp.Diphoton_mass<115)|(events_bkg_pp.Diphoton_mass>135)][var_name_list[i]])
            bkg_array_dd_sideband = np.array(events_bkg_dd[(events_bkg_dd.Diphoton_mass<115)|(events_bkg_dd.Diphoton_mass>135)][var_name_list[i]])
            weight_bkg_dd_sideband = np.array(weight_bkg_dd[(events_bkg_dd.Diphoton_mass<115)|(events_bkg_dd.Diphoton_mass>135)])
            weight_bkg_pp_sideband = np.array(weight_bkg_pp[(events_bkg_pp.Diphoton_mass<115)|(events_bkg_pp.Diphoton_mass>135)])
            hist_data, bins = np.histogram(data_array_sideband, bins=50, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_data_sideband))
            hist_dd, bins = np.histogram(bkg_array_dd_sideband, bins=50, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_dd_sideband))
            hist_pp, bins = np.histogram(bkg_array_pp_sideband, bins=50, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_pp_sideband))
            for i in range(len(bins)-1):
                # 每一个sideband bin计算reweighting factor
                reweight_factor = (hist_data[i]-hist_dd[i])/hist_pp[i]
                # 对signal region和sidebandregion的同一个bin里面的pp的weight进行reweighting
                weight_bkg_pp[(bkg_array_pp>bins[i]) & (bkg_array_pp<bins[i+1])] *= reweight_factor
                
        return weight_bkg_pp
        

    def add_pnn_score(self, events,mx,my, model_path, scalar_path ):
        events = self.add_input_features(events)
        events['mx'] = int(mx)
        events['my'] = int(my)
        # add the PNN score to the origin samples
        input_features = self.get_input_features()
        df = ak.to_pandas(events[input_features + ['Diphoton_mass', 'weight_central']])
        df = df.replace(-999, 0)
        model = MultiClassDNN_model(len(input_features), 4)
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
        # new_state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
        model.load_state_dict(state_dict)
        model.eval()
        with open(scalar_path, 'r') as f:
            loaded_params = json.load(f)
            loaded_scaler = StandardScaler()
            loaded_scaler.mean_ = np.array(loaded_params['mean'])
            loaded_scaler.scale_ = np.array(loaded_params['scale'])
        with torch.no_grad():
            x = df[input_features].values
            x = loaded_scaler.transform(x)
            proba = F.softmax(model(torch.tensor(x, dtype=torch.float)), dim=1)
            df['FH_bkg_score'] = proba[:, 0].numpy()
            df['SL_bkg_score'] = proba[:, 1].numpy()
            df['FH_sig_score'] = proba[:, 2].numpy()
            df['SL_sig_score'] = proba[:, 3].numpy()
            df['score'] = (df['FH_sig_score'] + df['SL_sig_score']) / (df['FH_sig_score'] + df['SL_sig_score'] + df['FH_bkg_score'] + df['SL_bkg_score'])        
        return df

        
        

    def preprocess(self):
        # preprocess the origin samples
        self.add_input_features()
        self.reweight()
        self.add_pnn_score()

    def get_preprocessed_samples(self):
        # return the preprocessed samples
        return self.origin_samples
                
preprocessor = Preprocessing()
def get_fwhm(hist_sig, bin_sig):
    peak_index = np.argmax(hist_sig)
    peak_mass = 0.5 * (bin_sig[peak_index] + bin_sig[peak_index + 1])
    half_max_height = 0.5 * hist_sig[peak_index]
    left_index = np.where(hist_sig[:peak_index] <= half_max_height)[0][-1]
    right_index = np.where(hist_sig[peak_index:] <= half_max_height)[0][0] + peak_index
    fwhm = bin_sig[right_index] - bin_sig[left_index]
    return fwhm
def target_function_split_cat_YH_s_fwhm(bo1, bo2,boa,bob,s, b, bkg):
    events_FHsig1 = s[(s['category']==4)&(s['PNN_score'] > 1-bo1) & (s['PNN_score'] <=1)]
    events_FHdatasideband_1 = b[(b['category']==4)&(b['PNN_score'] > 1-bo1) & (b['PNN_score'] <=1)]
    events_FHbkg1 = bkg[(bkg['category']==4)&(bkg['PNN_score'] > 1-bo1) & (bkg['PNN_score'] <=1)]
    events_FHsig2 = s[(s['category']==4)&(s['PNN_score'] > 1-bo2-bo1) & (s['PNN_score'] <= 1-bo1)]
    events_FHdatasideband_2 = b[(b['category']==4)&(b['PNN_score'] > 1-bo2-bo1) & (b['PNN_score'] <= 1-bo1)]
    events_FHbkg2 = bkg[(bkg['category']==4)&(bkg['PNN_score'] > 1-bo2-bo1) & (bkg['PNN_score'] <= 1-bo1)]

    events_SLsig1 = s[(s['category']==3)&(s['PNN_score'] > 1-boa) & (s['PNN_score'] <=1)]
    events_SLdatasideband_1 = b[(b['category']==3)&(b['PNN_score'] > 1-boa) & (b['PNN_score'] <=1)]
    events_SLbkg1 = bkg[(bkg['category']==3)&(bkg['PNN_score'] > 1-boa) & (bkg['PNN_score'] <=1)]
    events_SLsig2 = s[(s['category']==3)&(s['PNN_score'] > 1-bob-boa) & (s['PNN_score'] <= 1-boa)]
    events_SLdatasideband_2 = b[(b['category']==3)&(b['PNN_score'] > 1-bob-boa) & (b['PNN_score'] <= 1-boa)]
    events_SLbkg2 = bkg[(bkg['category']==3)&(bkg['PNN_score'] > 1-bob-boa) & (bkg['PNN_score'] <= 1-boa)]

    # 1
    # check signal mass distribution
    # get signal mass FWHM
    hist_FHsig1, bin_FHsig1 = np.histogram(np.array(events_FHsig1['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_FHsig1['weight_central']))
    FH_fwhm1 = get_fwhm(hist_FHsig1, bin_FHsig1)
    hist_SLsig1, bin_SLsig1 = np.histogram(np.array(events_SLsig1['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_SLsig1['weight_central']))
    SL_fwhm1 = get_fwhm(hist_SLsig1, bin_SLsig1)
    FH_s1 = np.sum(events_FHsig1['weight_central'][(events_FHsig1['Diphoton_mass'] > 115) & (events_FHsig1['Diphoton_mass'] < 135)])
    FH_bkg1_weight = (events_FHbkg1['weight_central'])[(events_FHbkg1['Diphoton_mass'] > 115) & (events_FHbkg1['Diphoton_mass'] < 135)]
    FH_d1 = np.sum(events_FHdatasideband_1['weight_central'][(events_FHdatasideband_1['Diphoton_mass'] > 135) | (events_FHdatasideband_1['Diphoton_mass'] < 115)])
    SL_s1 = np.sum(events_SLsig1['weight_central'][(events_SLsig1['Diphoton_mass'] > 115) & (events_SLsig1['Diphoton_mass'] < 135)])
    SL_bkg1_weight = (events_SLbkg1['weight_central'])[(events_SLbkg1['Diphoton_mass'] > 115) & (events_SLbkg1['Diphoton_mass'] < 135)]
    SL_d1 = np.sum(events_SLdatasideband_1['weight_central'][(events_SLdatasideband_1['Diphoton_mass'] > 135) | (events_SLdatasideband_1['Diphoton_mass'] < 115)])
    FH_significance1 = FH_s1 / np.sqrt(FH_d1)
    SL_significance1 = SL_s1 / np.sqrt(SL_d1)
    # 2
    hist_FHsig2, bin_FHsig2 = np.histogram(np.array(events_FHsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_FHsig2['weight_central']))
    hist_SLsig2, bin_SLsig2 = np.histogram(np.array(events_SLsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_SLsig2['weight_central']))
    FH_s2 = np.sum(events_FHsig2['weight_central'][(events_FHsig2['Diphoton_mass'] > 115) & (events_FHsig2['Diphoton_mass'] < 135)])
    FH_bkg2_weight = (events_FHbkg2['weight_central'])[(events_FHbkg2['Diphoton_mass'] > 115) & (events_FHbkg2['Diphoton_mass'] < 135)]
    FH_d2 = np.sum(events_FHdatasideband_2['weight_central'][(events_FHdatasideband_2['Diphoton_mass'] > 135) | (events_FHdatasideband_2['Diphoton_mass'] < 115)])
    FH_significance2 = FH_s2 / np.sqrt(FH_d2)
    SL_s2 = np.sum(events_SLsig2['weight_central'][(events_SLsig2['Diphoton_mass'] > 115) & (events_SLsig2['Diphoton_mass'] < 135)])
    SL_bkg2_weight = (events_SLbkg2['weight_central'])[(events_SLbkg2['Diphoton_mass'] > 115) & (events_SLbkg2['Diphoton_mass'] < 135)]
    SL_d2 = np.sum(events_SLdatasideband_2['weight_central'][(events_SLdatasideband_2['Diphoton_mass'] > 135) | (events_SLdatasideband_2['Diphoton_mass'] < 115)])
    SL_significance2 = SL_s2 / np.sqrt(SL_d2)
    hist_FHsig2, bin_FHsig2 = np.histogram(np.array(events_FHsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_FHsig2['weight_central']))
    FH_fwhm2 = get_fwhm(hist_FHsig2, bin_FHsig2)
    hist_SLsig2, bin_SLsig2 = np.histogram(np.array(events_SLsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_SLsig2['weight_central']))
    SL_fwhm2 = get_fwhm(hist_SLsig2, bin_SLsig2)

    FH_significance = np.sqrt(FH_significance1**2 + FH_significance2**2 )
    SL_significance = np.sqrt(SL_significance1**2 + SL_significance2**2 )
    significance = np.sqrt(SL_significance1**2 + SL_significance2**2 + FH_significance1**2 + FH_significance2**2)
    FH_fwhm = np.sqrt(FH_fwhm1**2 + FH_fwhm2**2)
    SL_fwhm = np.sqrt(SL_fwhm1**2 + SL_fwhm2**2)
    fwhm = np.sqrt(FH_fwhm1**2 + FH_fwhm2**2 + SL_fwhm1**2 + SL_fwhm2**2)
    target= significance/fwhm
    return target, significance, fwhm, FH_significance, SL_significance
def target_function_split_cat_YH(bo1, bo2,boa,bob,s, b, bkg):
    events_FHsig1 = s[(s['category']==4)&(s['PNN_score'] > 1-bo1) & (s['PNN_score'] <=1)]
    events_FHdatasideband_1 = b[(b['category']==4)&(b['PNN_score'] > 1-bo1) & (b['PNN_score'] <=1)]
    events_FHbkg1 = bkg[(bkg['category']==4)&(bkg['PNN_score'] > 1-bo1) & (bkg['PNN_score'] <=1)]
    events_FHsig2 = s[(s['category']==4)&(s['PNN_score'] > 1-bo2-bo1) & (s['PNN_score'] <= 1-bo1)]
    events_FHdatasideband_2 = b[(b['category']==4)&(b['PNN_score'] > 1-bo2-bo1) & (b['PNN_score'] <= 1-bo1)]
    events_FHbkg2 = bkg[(bkg['category']==4)&(bkg['PNN_score'] > 1-bo2-bo1) & (bkg['PNN_score'] <= 1-bo1)]
    events_SLsig1 = s[(s['category']==3)&(s['PNN_score'] > 1-boa) & (s['PNN_score'] <=1)]
    events_SLdatasideband_1 = b[(b['category']==3)&(b['PNN_score'] > 1-boa) & (b['PNN_score'] <=1)]
    events_SLbkg1 = bkg[(bkg['category']==3)&(bkg['PNN_score'] > 1-boa) & (bkg['PNN_score'] <=1)]
    events_SLsig2 = s[(s['category']==3)&(s['PNN_score'] > 1-bob-boa) & (s['PNN_score'] <= 1-boa)]
    events_SLdatasideband_2 = b[(b['category']==3)&(b['PNN_score'] > 1-bob-boa) & (b['PNN_score'] <= 1-boa)]
    events_SLbkg2 = bkg[(bkg['category']==3)&(bkg['PNN_score'] > 1-bob-boa) & (bkg['PNN_score'] <= 1-boa)]
    if len(events_FHdatasideband_1[((events_FHdatasideband_1.Diphoton_mass>135)|(events_FHdatasideband_1.Diphoton_mass<115))]) < 5:
        significance=0
        return 0,0,0
    elif len(events_FHdatasideband_2[((events_FHdatasideband_2.Diphoton_mass>135)|(events_FHdatasideband_2.Diphoton_mass<115))]) < 5:
        significance=0
        return 0,0,0
    if len(events_SLdatasideband_1[((events_SLdatasideband_1.Diphoton_mass>135)|(events_SLdatasideband_1.Diphoton_mass<115))]) < 5:
        significance=0
        return 0,0,0
    elif len(events_SLdatasideband_2[((events_SLdatasideband_2.Diphoton_mass>135)|(events_SLdatasideband_2.Diphoton_mass<115))]) < 5:
        significance=0
        return 0,0,0
    # 1
    # check signal mass distribution
    # get signal mass FWHM
    hist_FHsig1, bin_FHsig1 = np.histogram(np.array(events_FHsig1['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_FHsig1['weight_central']))
    hist_SLsig1, bin_SLsig1 = np.histogram(np.array(events_SLsig1['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_SLsig1['weight_central']))
    FH_s1 = np.sum(events_FHsig1['weight_central'][(events_FHsig1['Diphoton_mass'] > 115) & (events_FHsig1['Diphoton_mass'] < 135)])
    FH_bkg1_weight = (events_FHbkg1['weight_central'])[(events_FHbkg1['Diphoton_mass'] > 115) & (events_FHbkg1['Diphoton_mass'] < 135)]
    FH_d1 = np.sum(events_FHdatasideband_1['weight_central'][(events_FHdatasideband_1['Diphoton_mass'] > 135) | (events_FHdatasideband_1['Diphoton_mass'] < 115)])
    SL_s1 = np.sum(events_SLsig1['weight_central'][(events_SLsig1['Diphoton_mass'] > 115) & (events_SLsig1['Diphoton_mass'] < 135)])
    SL_bkg1_weight = (events_SLbkg1['weight_central'])[(events_SLbkg1['Diphoton_mass'] > 115) & (events_SLbkg1['Diphoton_mass'] < 135)]
    SL_d1 = np.sum(events_SLdatasideband_1['weight_central'][(events_SLdatasideband_1['Diphoton_mass'] > 135) | (events_SLdatasideband_1['Diphoton_mass'] < 115)])
    FH_significance1 = FH_s1 / np.sqrt(FH_d1)
    FH_significance1_Z = np.sqrt(2 * ((FH_s1 + FH_d1) * np.log(1 + FH_s1/FH_d1) - FH_s1))
    SL_significance1 = SL_s1 / np.sqrt(SL_d1)
    SL_significance1_Z = np.sqrt(2 * ((SL_s1 + SL_d1) * np.log(1 + SL_s1/SL_d1) - SL_s1))
    # 2
    hist_FHsig2, bin_FHsig2 = np.histogram(np.array(events_FHsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_FHsig2['weight_central']))
    hist_SLsig2, bin_SLsig2 = np.histogram(np.array(events_SLsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_SLsig2['weight_central']))
    FH_s2 = np.sum(events_FHsig2['weight_central'][(events_FHsig2['Diphoton_mass'] > 115) & (events_FHsig2['Diphoton_mass'] < 135)])
    FH_bkg2_weight = (events_FHbkg2['weight_central'])[(events_FHbkg2['Diphoton_mass'] > 115) & (events_FHbkg2['Diphoton_mass'] < 135)]
    FH_d2 = np.sum(events_FHdatasideband_2['weight_central'][(events_FHdatasideband_2['Diphoton_mass'] > 135) | (events_FHdatasideband_2['Diphoton_mass'] < 115)])
    FH_significance2 = FH_s2 / np.sqrt(FH_d2)
    FH_significance2_Z = np.sqrt(2 * ((FH_s2 + FH_d2) * np.log(1 + FH_s2/FH_d2) - FH_s2))
    SL_s2 = np.sum(events_SLsig2['weight_central'][(events_SLsig2['Diphoton_mass'] > 115) & (events_SLsig2['Diphoton_mass'] < 135)])
    SL_bkg2_weight = (events_SLbkg2['weight_central'])[(events_SLbkg2['Diphoton_mass'] > 115) & (events_SLbkg2['Diphoton_mass'] < 135)]
    SL_d2 = np.sum(events_SLdatasideband_2['weight_central'][(events_SLdatasideband_2['Diphoton_mass'] > 135) | (events_SLdatasideband_2['Diphoton_mass'] < 115)])
    SL_significance2 = SL_s2 / np.sqrt(SL_d2)
    SL_significance2_Z = np.sqrt(2 * ((SL_s2 + SL_d2) * np.log(1 + SL_s2/SL_d2) - SL_s2))
    hist_FHsig2, bin_FHsig2 = np.histogram(np.array(events_FHsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_FHsig2['weight_central']))
    hist_SLsig2, bin_SLsig2 = np.histogram(np.array(events_SLsig2['Diphoton_mass']), bins=100, range=(110,150), weights=np.array(events_SLsig2['weight_central']))

    FH_significance = np.sqrt(FH_significance1**2 + FH_significance2**2 )
    FH_significance_Z = np.sqrt(FH_significance1_Z**2 + FH_significance2_Z**2 )
    SL_significance = np.sqrt(SL_significance1**2 + SL_significance2**2 )
    SL_significance_Z = np.sqrt(SL_significance1_Z**2 + SL_significance2_Z**2 )    
    significance = np.sqrt(SL_significance1**2 + SL_significance2**2 + FH_significance1**2 + FH_significance2**2)
    significance_Z = np.sqrt(SL_significance1_Z**2 + SL_significance2_Z**2 + FH_significance1_Z**2 + FH_significance2_Z**2)
    target= significance
    return target, FH_significance, SL_significance
def kinematic_reweight( events_data, events_bkg_pp, events_bkg_dd, weight_data, weight_bkg_pp, weight_bkg_dd, var_name_list, bins_list):
    for i in range(len(var_name_list)):
        data_array = np.array(events_data[var_name_list[i]])
        bkg_array_pp = np.array(events_bkg_pp[var_name_list[i]])
        bkg_array_dd = np.array(events_bkg_dd[var_name_list[i]])
        weight_bkg_dd = np.array(weight_bkg_dd)
        weight_bkg_pp = np.array(weight_bkg_pp)
        hist_data, bins = np.histogram(data_array, bins=100, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_data))
        hist_dd, bins = np.histogram(bkg_array_dd, bins=100, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_dd))
        hist_pp, bins = np.histogram(bkg_array_pp, bins=100, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_pp))
        for i in range(len(bins)-1):
            reweight_factor = (hist_data[i]-hist_dd[i])/hist_pp[i]
            weight_bkg_pp[(bkg_array_pp>bins[i]) & (bkg_array_pp<bins[i+1])] *= reweight_factor
    return weight_bkg_pp

print('start to get input features')

FHsignal_path_list = []
SLsignal_path_list = []
vbf_path_list = []
vh_path_list = []
tth_path_list = []
ggh_path_list = []
signal_output_name=[]
vbf_output_name=[]
vh_output_name=[]
tth_output_name=[]
ggh_output_name=[]
list_of_files = args.inputFHFiles #merged_nominal.parquet should be the first one
mx = list_of_files[0].split("MX-")[1].split("_")[0]
my = list_of_files[0].split("MY-")[1].split("_")[0]
for FHfile in list_of_files:
    FHsignal_path_list.append(FHfile)
    SLfile=(FHfile.replace("2G4Q","2G2Q1L1Nu")).replace("YHFH","YHSL")
    if "2018" in FHfile or "2017" in FHfile:
        path_year = year
    else:
        path_year = "2016UL_"+year.split("2016")[1]+"VFP"
    if my == "250":
        vbffile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"/VBFHToGG_M125_TuneCP5_13TeV-amcatnlo-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
        vhfile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"/VHToGG_M125_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
        tthfile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"/ttHJetToGG_M125_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
        gghfile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"/GluGluHToGG_M125_TuneCP5_13TeV-amcatnloFXFX-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
    else:
        vbffile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"_highmY/VBFHToGG_M125_TuneCP5_13TeV-amcatnlo-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
        vhfile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"_highmY/VHToGG_M125_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
        tthfile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"_highmY/ttHJetToGG_M125_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8_"+path_year+"/"+FHfile.split("/")[-1]
        gghfile="/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/SingleHiggs"+year.split("20")[1]+"_highmY/GluGluHToGG_M125_TuneCP5_13TeV-amcatnloFXFX-pythia8_"+path_year+"/"+FHfile.split("/")[-1]    
    print('vbf file:', vbffile)
    print('vh file:', vhfile)
    print('tth file:', tthfile)
    print('ggh file:', gghfile)
    SLsignal_path_list.append(SLfile)
    vbf_path_list.append(vbffile)
    vh_path_list.append(vhfile)
    tth_path_list.append(tthfile)
    ggh_path_list.append(gghfile)
    dir_name="CombineFHSL_MX" + FHfile.split("MX-")[1].split("_")[0] + "_MY"+ FHfile.split("MY-")[1].split("_")[0]+"_cat34_"+(FHfile.split("/")[-1]).split(".")[0]
    # dir_name = "CombineFHSL_MX1100_MY"+my+"_cat34_merged_FJER_down"
    signal_output_name.append(dir_name)
    vbf_output_name.append(dir_name.replace("CombineFHSL","VBF"))
    vh_output_name.append(dir_name.replace("CombineFHSL","VH"))
    tth_output_name.append(dir_name.replace("CombineFHSL","TTH"))
    ggh_output_name.append(dir_name.replace("CombineFHSL","GGH"))
signal_samples = {'FHpath':FHsignal_path_list, 'sig_output_name':signal_output_name, 'SLpath':SLsignal_path_list, 'VBFpath':vbf_path_list,'VHpath':vh_path_list,'ttHpath':tth_path_list,'ggHpath':ggh_path_list,'vbf_output_name':vbf_output_name, 'vh_output_name':vh_output_name, 'tth_output_name':tth_output_name, 'ggh_output_name':ggh_output_name}

bkgfiles = args.inputBKGFiles
#-------------------------------------Get the boundary-------------------------------------#
#firstly use the merged_nominal.parquet to get the boundary

events_sigFH = preprocessor.get_FHSL_samples(signal_samples['FHpath'][0])
events_sigSL = preprocessor.get_FHSL_samples(signal_samples['SLpath'][0])
events_sigFH['signal'] = 2*np.ones(len(events_sigFH))
events_sigSL['signal'] = np.ones(len(events_sigSL))
print('len(events_sigFH):',len(events_sigFH[events_sigFH.category==4]))
print('len(events_sigSL):',len(events_sigSL[events_sigSL.category==3]))
events_sig = ak.concatenate([events_sigFH,events_sigSL])
del events_sigFH
del events_sigSL
def remove_YHbrHgg(events):
    events['weight_central'] = events['weight_central'] * 1.0/0.00227
    events['weight_central_no_lumi'] = events['weight_central_no_lumi'] * 1.0/0.00227    
    return events
# if year == "2017":
#     if year == "2017":
#         events_sig = remove_YHbrHgg(events_sig)
if my == "250":
    events_dd_cat4=preprocessor.get_FH_dd_bkg_samples(ak.from_parquet(bkgfiles[3]), mx, my)
    events_pp_cat4=preprocessor.get_FH_pp_bkg_samples(ak.from_parquet(bkgfiles[1]), mx, my)
    events_dd_cat3=preprocessor.get_SL_dd_bkg_samples(ak.from_parquet(bkgfiles[2]), mx, my)
    events_pp_cat3=preprocessor.get_SL_pp_bkg_samples(ak.from_parquet(bkgfiles[0]), mx, my)
    events_data=preprocessor.get_data_samples(ak.from_parquet(datapath), mx, my)
else:
    events_dd_cat4=preprocessor.get_FH_dd_bkg_samples(ak.from_parquet(bkgfiles[3].replace("cat4","cat4_highmY")), mx, my)
    events_pp_cat4=preprocessor.get_FH_pp_bkg_samples(ak.from_parquet(bkgfiles[1].replace("cat4","cat4_highmY")), mx, my)
    events_dd_cat3=preprocessor.get_SL_dd_bkg_samples(ak.from_parquet(bkgfiles[2].replace("cat3","cat3_highmY")), mx, my)
    events_pp_cat3=preprocessor.get_SL_pp_bkg_samples(ak.from_parquet(bkgfiles[0].replace("cat3","cat3_highmY")), mx, my)
    events_data=preprocessor.get_data_samples(ak.from_parquet(datapath.replace("data/","data_highmY/")), mx, my)
def sH_filter(data_path):
    data = ak.from_parquet(data_path)
    data = data[(data['category'] == 3) | (data['category'] == 4) ]
    data = data[data['Diphoton_minID_modified'] > -0.7]
    return data

events_vbf= sH_filter(signal_samples['VBFpath'][0])
events_vh = sH_filter(signal_samples['VHpath'][0])
events_tth= sH_filter(signal_samples['ttHpath'][0])
events_ggh= sH_filter(signal_samples['ggHpath'][0])
events_vbf_cat4=preprocessor.get_FH_singleH_bkg_samples(events_vbf[events_vbf.category==4], mx, my)
events_vh_cat4=preprocessor.get_FH_singleH_bkg_samples(events_vh[events_vh.category==4], mx, my)   
events_tth_cat4=preprocessor.get_FH_singleH_bkg_samples(events_tth[events_tth.category==4], mx, my)
events_ggh_cat4=preprocessor.get_FH_singleH_bkg_samples(events_ggh[events_ggh.category==4], mx, my)
events_vbf_cat3=preprocessor.get_SL_singleH_bkg_samples(events_vbf[events_vbf.category==3], mx, my)
events_vh_cat3=preprocessor.get_SL_singleH_bkg_samples(events_vh[events_vh.category==3], mx, my)   
events_tth_cat3=preprocessor.get_SL_singleH_bkg_samples(events_tth[events_tth.category==3], mx, my)
events_ggh_cat3=preprocessor.get_SL_singleH_bkg_samples(events_ggh[events_ggh.category==3], mx, my)

import json
model = MultiClassDNN_model(len(input_features), 4)
state_dict = torch.load(model_path, map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()
with open(scalar_path, 'r') as f:
    loaded_params = json.load(f)
    loaded_scaler = StandardScaler()
    loaded_scaler.mean_ = np.array(loaded_params['mean'])
    loaded_scaler.scale_ = np.array(loaded_params['scale'])
def model_predict(event, model, loaded_scaler, input_features):
    df = ak.to_pandas(event[input_features + ['weight_central','Diphoton_mass']])
    df = df.replace(-999, 0)
    with torch.no_grad():
        x = df[input_features].values
        x = loaded_scaler.transform(x)
        proba = F.softmax(model(torch.tensor(x, dtype=torch.float)), dim=1)
        df['FH_bkg_score'] = proba[:, 0].numpy()
        df['SL_bkg_score'] = proba[:, 1].numpy()
        df['FH_sig_score'] = proba[:, 2].numpy()
        df['SL_sig_score'] = proba[:, 3].numpy()
        df['score'] = (df['FH_sig_score'] + df['SL_sig_score']) / (df['FH_sig_score'] + df['SL_sig_score'] + df['FH_bkg_score'] + df['SL_bkg_score'])
    return df['score']
# for sig, data, bkgmc
# evaluate the model
event_pp_cat4_1=events_pp_cat4[:int(len(events_pp_cat4)/4)]
event_pp_cat4_2=events_pp_cat4[int(len(events_pp_cat4)/4):int(len(events_pp_cat4)/2)]
event_pp_cat4_3=events_pp_cat4[int(len(events_pp_cat4)/2):int(len(events_pp_cat4)*3/4)]
event_pp_cat4_4=events_pp_cat4[int(len(events_pp_cat4)*3/4):]
PNN_score = model_predict(event_pp_cat4_1, model, loaded_scaler, input_features)
event_pp_cat4_1['PNN_score'] = PNN_score
PNN_score = model_predict(event_pp_cat4_2, model, loaded_scaler, input_features)
event_pp_cat4_2['PNN_score'] = PNN_score
PNN_score = model_predict(event_pp_cat4_3, model, loaded_scaler, input_features)
event_pp_cat4_3['PNN_score'] = PNN_score
PNN_score = model_predict(event_pp_cat4_4, model, loaded_scaler, input_features)
event_pp_cat4_4['PNN_score'] = PNN_score
PNN_score = model_predict(events_pp_cat3, model, loaded_scaler, input_features)
events_pp_cat3['PNN_score'] = PNN_score
events_pp_cat4 = ak.concatenate([event_pp_cat4_1,event_pp_cat4_2,event_pp_cat4_3,event_pp_cat4_4])
del event_pp_cat4_1
del event_pp_cat4_2
del event_pp_cat4_3
del event_pp_cat4_4
events_pp=ak.concatenate([events_pp_cat3,events_pp_cat4])
del events_pp_cat3
del events_pp_cat4
PNN_score = model_predict(events_dd_cat3, model, loaded_scaler, input_features)
events_dd_cat3['PNN_score'] = PNN_score
PNN_score = model_predict(events_dd_cat4, model, loaded_scaler, input_features)
events_dd_cat4['PNN_score'] = PNN_score
events_dd = ak.concatenate([events_dd_cat3,events_dd_cat4])
del events_dd_cat3
del events_dd_cat4
event_bkgmc = ak.concatenate([events_pp, events_dd], axis=0)

PNN_score = model_predict(events_vbf_cat4, model, loaded_scaler, input_features)
events_vbf_cat4['PNN_score'] = PNN_score
PNN_score = model_predict(events_vh_cat4, model, loaded_scaler, input_features)
events_vh_cat4['PNN_score'] = PNN_score
PNN_score = model_predict(events_tth_cat4, model, loaded_scaler, input_features)
events_tth_cat4['PNN_score'] = PNN_score
PNN_score = model_predict(events_ggh_cat4, model, loaded_scaler, input_features)
events_ggh_cat4['PNN_score'] = PNN_score
PNN_score = model_predict(events_vbf_cat3, model, loaded_scaler, input_features)
events_vbf_cat3['PNN_score'] = PNN_score
PNN_score = model_predict(events_vh_cat3, model, loaded_scaler, input_features)
events_vh_cat3['PNN_score'] = PNN_score
PNN_score = model_predict(events_tth_cat3, model, loaded_scaler, input_features)
events_tth_cat3['PNN_score'] = PNN_score
PNN_score = model_predict(events_ggh_cat3, model, loaded_scaler, input_features)
events_ggh_cat3['PNN_score'] = PNN_score
events_ggh=ak.concatenate([events_ggh_cat3,events_ggh_cat4])
events_tth=ak.concatenate([events_tth_cat3,events_tth_cat4])
events_vh=ak.concatenate([events_vh_cat3,events_vh_cat4])
events_vbf=ak.concatenate([events_vbf_cat3,events_vbf_cat4])
del events_ggh_cat3, events_ggh_cat4,events_tth_cat3, events_tth_cat4, events_vh_cat3, events_vh_cat4, events_vbf_cat3, events_vbf_cat4
event_bkgmc=ak.concatenate([events_pp,events_dd])
PNN_score = model_predict(events_sig, model, loaded_scaler, input_features)
events_sig['PNN_score'] = PNN_score
PNN_score = model_predict(events_data, model, loaded_scaler, input_features)
events_data['PNN_score'] = PNN_score


#plot PNN
directory_path =outputpath +"/MX"+mx+"_MY"+my+"/"
if os.path.exists(directory_path):
    rmcommand="rm -rf "+directory_path
    os.system(rmcommand)
    print(f"The directory {directory_path} exists.")
    os.mkdir(directory_path)
else:
    os.mkdir(directory_path)
plt.figure(figsize=(8,6))
plt.hist(events_sig['PNN_score'], bins=50, range=(0,1), histtype='step', label='signal',weights=events_sig['weight_central'])
plt.hist(event_bkgmc['PNN_score'], bins=50, range=(0,1), histtype='step', label='bkgmc',weights=event_bkgmc['weight_central'])
plt.hist(events_data['PNN_score'], bins=50, range=(0,1), histtype='step', label='data')
plt.hist(events_ggh['PNN_score'], bins=50, range=(0,1), histtype='step', label='ggh',weights=events_ggh['weight_central'])
plt.hist(events_vbf['PNN_score'], bins=50, range=(0,1), histtype='step', label='vbf',weights=events_vbf['weight_central'])
plt.hist(events_vh['PNN_score'], bins=50, range=(0,1), histtype='step', label='vh',weights=events_vh['weight_central'])
plt.hist(events_tth['PNN_score'], bins=50, range=(0,1), histtype='step', label='tth',weights=events_tth['weight_central'])
plt.xlabel('PNN score')
plt.ylabel('Events')
plt.yscale('log')
plt.legend()
plt.savefig(directory_path+"PNN_score.png")

plt.figure(figsize=(8,6))
plt.hist(events_sig[events_sig.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='signal',weights=events_sig[events_sig.category==3]['weight_central'])
plt.hist(event_bkgmc[event_bkgmc.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='bkgmc',weights=event_bkgmc[event_bkgmc.category==3]['weight_central'])
plt.hist(events_data[events_data.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='data')
plt.hist(events_ggh[events_ggh.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='ggh',weights=events_ggh[events_ggh.category==3]['weight_central'])
plt.hist(events_vbf[events_vbf.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='vbf',weights=events_vbf[events_vbf.category==3]['weight_central'])
plt.hist(events_vh[events_vh.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='vh',weights=events_vh[events_vh.category==3]['weight_central'])
plt.hist(events_tth[events_tth.category==3]['PNN_score'], bins=10, range=(0,1), histtype='step', label='tth',weights=events_tth[events_tth.category==3]['weight_central'])
plt.xlabel('PNN score')
plt.ylabel('Events')
plt.yscale('log')
plt.legend()
plt.savefig(directory_path+"PNN_score_cat3.png")

plt.figure(figsize=(8,6))
plt.hist(events_sig[events_sig.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='signal',weights=events_sig[events_sig.category==4]['weight_central'])
plt.hist(event_bkgmc[event_bkgmc.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='bkgmc',weights=event_bkgmc[event_bkgmc.category==4]['weight_central'])
plt.hist(events_data[events_data.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='data')
plt.hist(events_ggh[events_ggh.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='ggh',weights=events_ggh[events_ggh.category==4]['weight_central'])
plt.hist(events_vbf[events_vbf.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='vbf',weights=events_vbf[events_vbf.category==4]['weight_central'])
plt.hist(events_vh[events_vh.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='vh',weights=events_vh[events_vh.category==4]['weight_central'])
plt.hist(events_tth[events_tth.category==4]['PNN_score'], bins=50, range=(0,1), histtype='step', label='tth',weights=events_tth[events_tth.category==4]['weight_central'])
plt.xlabel('PNN score')
plt.ylabel('Events')
plt.yscale('log')
plt.legend()
plt.savefig(directory_path+"PNN_score_cat4.png")
dataPNN=events_data['PNN_score'][ak.argsort(events_data['PNN_score'],ascending=False)]
cat=events_data['category'][ak.argsort(events_data['PNN_score'],ascending=False)]
FHdataPNN_first5 = 1-(dataPNN[cat==4][5])
FHdataPNN_first100 = 1-(dataPNN[cat==4][100])
SLdataPNN_first5 = 1-(dataPNN[cat==3][5])
SLdataPNN_first100 = 1-(dataPNN[cat==3][100])

pbounds = {
        'bo1': (FHdataPNN_first5, FHdataPNN_first100), 
        'bo2': (0.002, 0.5), 
        'boa': (SLdataPNN_first5, SLdataPNN_first100),
        'bob': (0.002, 0.5)
        }#checkmodel2,

debug=False
optimizer = BayesianOptimization(
    f=target_function_split_cat_YH,
    pbounds=pbounds,
    random_state=1,
    verbose=4
)
utility = UtilityFunction(kind="ei", kappa=2.576, xi=0.0)
next_point=optimizer.suggest(utility)
target, FH_significance, SL_significance=target_function_split_cat_YH(next_point['bo1'],next_point['bo2'],next_point['boa'],next_point['bob'],events_sig,events_data,event_bkgmc)
print("looping BayesianOptimization")
# loop 500 
for _ in range(500):
    next_point = optimizer.suggest(utility)
    target, FH_significance, SL_significance= target_function_split_cat_YH(next_point['bo1'],next_point['bo2'],next_point['boa'],next_point['bob'],events_sig,events_data,event_bkgmc)
    optimizer.register(params=next_point, target=target)
boundaries=optimizer.max['params']
FHcut1=1-boundaries['bo1']
FHcut2=1-boundaries['bo1']-boundaries['bo2']
SLcut1=1-boundaries['boa']
SLcut2=1-boundaries['boa']-boundaries['bob']
FHboundary1=[]
FHboundary2=[]
SLboundary1=[]
SLboundary2=[]
FHboundary1.append(FHcut1)
FHboundary2.append(FHcut2)
SLboundary1.append(SLcut1)
SLboundary2.append(SLcut2)
best_target,best_FH_significance, best_SL_significance = target_function_split_cat_YH(boundaries['bo1'], boundaries['bo2'],boundaries['boa'], boundaries['bob'], events_sig, events_data, event_bkgmc)
print("best significance", optimizer.max['target'])
print("best FH significance", best_FH_significance)
print("best SL significance", best_SL_significance)

print('FH high purity cut:',FHcut1)
print('SL high purity cut:',SLcut1)
print('FH low purity cut:',FHcut2)
print('SL low purity cut:',SLcut2)

SLhighpurityevent = events_sig[((events_sig.category==4)&(events_sig.PNN_score>FHcut1)&(events_sig.signal==1))|(((events_sig.category==3)&(events_sig.PNN_score>SLcut1)&(events_sig.signal==1)))]
FHhighpurityevent = events_sig[((events_sig.category==4)&(events_sig.PNN_score>FHcut1)&(events_sig.signal==2))|(((events_sig.category==3)&(events_sig.PNN_score>SLcut1)&(events_sig.signal==2)))]
SLhighpurity_sigeff = ak.sum(SLhighpurityevent.weight_central)/ak.sum(events_sig[events_sig.signal==1].weight_central)
FHhighpurity_sigeff = ak.sum(FHhighpurityevent.weight_central)/ak.sum(events_sig[events_sig.signal==2].weight_central)

SLlowpurityevent = events_sig[((events_sig.category==4)&(events_sig.PNN_score>FHcut2)&(events_sig.PNN_score<=FHcut1)&(events_sig.signal==1))|(((events_sig.category==3)&(events_sig.PNN_score>SLcut2)&(events_sig.PNN_score<=SLcut1)&(events_sig.signal==1)))]
FHlowpurityevent = events_sig[((events_sig.category==4)&(events_sig.PNN_score>FHcut2)&(events_sig.PNN_score<=FHcut1)&(events_sig.signal==2))|(((events_sig.category==3)&(events_sig.PNN_score>SLcut2)&(events_sig.PNN_score<=SLcut1)&(events_sig.signal==2)))]
SLlowpurity_sigeff = ak.sum(SLlowpurityevent.weight_central)/ak.sum(events_sig[events_sig.signal==1].weight_central)
FHlowpurity_sigeff = ak.sum(FHlowpurityevent.weight_central)/ak.sum(events_sig[events_sig.signal==2].weight_central)
highpurity_sidebandnum=len(events_data[((events_data.Diphoton_mass>135)|(events_data.Diphoton_mass<115))&(((events_data.category==3)&(events_data.PNN_score > SLcut1) & (events_data.PNN_score <= 1))|((events_data.category==4)&(events_data.PNN_score > FHcut1) & (events_data.PNN_score <= 1)))])
lowpurity_sidebandnum=len(events_data[((events_data.Diphoton_mass>135)|(events_data.Diphoton_mass<115))&(((events_data.category==3)&(events_data.PNN_score > SLcut2) & (events_data.PNN_score <= SLcut1))|((events_data.category==4)&(events_data.PNN_score > FHcut2) & (events_data.PNN_score <= FHcut1)))])
FHhighpurity_sidebandnum=len(events_data[((events_data.Diphoton_mass>135)|(events_data.Diphoton_mass<115))&((events_data.category==4)&(events_data.PNN_score > FHcut1) & (events_data.PNN_score <= 1))])
FHlowpurity_sidebandnum=len(events_data[((events_data.Diphoton_mass>135)|(events_data.Diphoton_mass<115))&((events_data.category==4)&(events_data.PNN_score > FHcut2) & (events_data.PNN_score <= FHcut1))])
SLhighpurity_sidebandnum=len(events_data[((events_data.Diphoton_mass>135)|(events_data.Diphoton_mass<115))&((events_data.category==3)&(events_data.PNN_score > SLcut1) & (events_data.PNN_score <= 1))])
SLlowpurity_sidebandnum=len(events_data[((events_data.Diphoton_mass>135)|(events_data.Diphoton_mass<115))&((events_data.category==3)&(events_data.PNN_score > SLcut2) & (events_data.PNN_score <= SLcut1))])

gghFHhighpurity_sigeff = ak.sum(events_ggh[((events_ggh.PNN_score>FHcut1)&(events_ggh.category==4))].weight_central)/ak.sum(events_ggh.weight_central)
gghSLhighpurity_sigeff = ak.sum(events_ggh[((events_ggh.PNN_score>SLcut1)&(events_ggh.category==3))].weight_central)/ak.sum(events_ggh.weight_central)
gghFHlowpurity_sigeff = ak.sum(events_ggh[((events_ggh.PNN_score>FHcut2)&(events_ggh.PNN_score<=FHcut1)&(events_ggh.category==4))].weight_central)/ak.sum(events_ggh.weight_central)
gghSLlowpurity_sigeff = ak.sum(events_ggh[((events_ggh.PNN_score>SLcut2)&(events_ggh.PNN_score<=SLcut1)&(events_ggh.category==3))].weight_central)/ak.sum(events_ggh.weight_central)

vbfFHhighpurity_sigeff = ak.sum(events_vbf[((events_vbf.PNN_score>FHcut1)&(events_vbf.category==4))].weight_central)/ak.sum(events_vbf.weight_central)
vbfSLhighpurity_sigeff = ak.sum(events_vbf[((events_vbf.PNN_score>SLcut1)&(events_vbf.category==3))].weight_central)/ak.sum(events_vbf.weight_central)
vbfFHlowpurity_sigeff = ak.sum(events_vbf[((events_vbf.PNN_score>FHcut2)&(events_vbf.PNN_score<=FHcut1)&(events_vbf.category==4))].weight_central)/ak.sum(events_vbf.weight_central)
vbfSLlowpurity_sigeff = ak.sum(events_vbf[((events_vbf.PNN_score>SLcut2)&(events_vbf.PNN_score<=SLcut1)&(events_vbf.category==3))].weight_central)/ak.sum(events_vbf.weight_central)

vhFHhighpurity_sigeff = ak.sum(events_vh[((events_vh.PNN_score>FHcut1)&(events_vh.category==4))].weight_central)/ak.sum(events_vh.weight_central)
vhSLhighpurity_sigeff = ak.sum(events_vh[((events_vh.PNN_score>SLcut1)&(events_vh.category==3))].weight_central)/ak.sum(events_vh.weight_central)
vhFHlowpurity_sigeff = ak.sum(events_vh[((events_vh.PNN_score>FHcut2)&(events_vh.PNN_score<=FHcut1)&(events_vh.category==4))].weight_central)/ak.sum(events_vh.weight_central)
vhSLlowpurity_sigeff = ak.sum(events_vh[((events_vh.PNN_score>SLcut2)&(events_vh.PNN_score<=SLcut1)&(events_vh.category==3))].weight_central)/ak.sum(events_vh.weight_central)

tthFHhighpurity_sigeff = ak.sum(events_tth[((events_tth.PNN_score>FHcut1)&(events_tth.category==4))].weight_central)/ak.sum(events_tth.weight_central)
tthSLhighpurity_sigeff = ak.sum(events_tth[((events_tth.PNN_score>SLcut1)&(events_tth.category==3))].weight_central)/ak.sum(events_tth.weight_central)
tthFHlowpurity_sigeff = ak.sum(events_tth[((events_tth.PNN_score>FHcut2)&(events_tth.PNN_score<=FHcut1)&(events_tth.category==4))].weight_central)/ak.sum(events_tth.weight_central)
tthSLlowpurity_sigeff = ak.sum(events_tth[((events_tth.PNN_score>SLcut2)&(events_tth.PNN_score<=SLcut1)&(events_tth.category==3))].weight_central)/ak.sum(events_tth.weight_central)

#save systematics branches to root file
def add_sf_branches(events,type):
    events["CMS_hgg_mass"]=events["Diphoton_mass"]
    events["weight"]=events["weight_central"]
    events["dZ"]=np.ones(len(events['CMS_hgg_mass']))
    events["muon_highptreco_sf_Down01sigma"]=events["weight_nonisomuon_highptreco_sf_SelectedMuon_noiso_down"]/events["weight_nonisomuon_highptreco_sf_SelectedMuon_noiso_central"]
    events["muon_highptreco_sf_Up01sigma"]=events["weight_nonisomuon_highptreco_sf_SelectedMuon_noiso_up"]/events["weight_nonisomuon_highptreco_sf_SelectedMuon_noiso_central"]
    events["muon_highptid_sf_Down01sigma"]=events["weight_nonisomuon_highptid_sf_SelectedMuon_noiso_down"]/events["weight_nonisomuon_highptid_sf_SelectedMuon_noiso_central"]
    events["muon_highptid_sf_Up01sigma"]=events["weight_nonisomuon_highptid_sf_SelectedMuon_noiso_up"]/events["weight_nonisomuon_highptid_sf_SelectedMuon_noiso_central"]
    events["L1_prefiring_sf_Down01sigma"]=events["weight_L1_prefiring_sf_down"]/events["weight_L1_prefiring_sf_central"]
    events["L1_prefiring_sf_Up01sigma"]=events["weight_L1_prefiring_sf_up"]/events["weight_L1_prefiring_sf_central"]
    events["puWeight_Up01sigma"]=events["weight_pu_reweight_sf_up"]/events["weight_pu_reweight_sf_central"]
    events["puWeight_Down01sigma"]=events["weight_pu_reweight_sf_down"]/events["weight_pu_reweight_sf_central"]
    events["jet_pu_id_sf_Up01sigma"]=events["weight_jet_puid_sf_SelectedJet_up"]/events["weight_jet_puid_sf_SelectedJet_central"]
    events["jet_pu_id_sf_Down01sigma"]=events["weight_jet_puid_sf_SelectedJet_down"]/events["weight_jet_puid_sf_SelectedJet_central"]
    events["electron_veto_sf_Diphoton_Photon_Up01sigma"]=events["weight_electron_veto_sf_Diphoton_Photon_up"]/events["weight_electron_veto_sf_Diphoton_Photon_central"]
    events["electron_veto_sf_Diphoton_Photon_Down01sigma"]=events["weight_electron_veto_sf_Diphoton_Photon_down"]/events["weight_electron_veto_sf_Diphoton_Photon_central"]
    events["isoelectron_id_sf_SelectedElectron_iso_Up01sigma"]=events["weight_isoelectron_id_sf_SelectedElectron_iso_up"]/events["weight_isoelectron_id_sf_SelectedElectron_iso_central"]
    events["isoelectron_id_sf_SelectedElectron_iso_Down01sigma"]=events["weight_isoelectron_id_sf_SelectedElectron_iso_down"]/events["weight_isoelectron_id_sf_SelectedElectron_iso_central"]
    events["isoelectron_id_sf_SelectedElectron_noiso_Up01sigma"]= events["weight_isoelectron_id_sf_SelectedElectron_noiso_up"]/events["weight_isoelectron_id_sf_SelectedElectron_noiso_central"]
    events["isoelectron_id_sf_SelectedElectron_noiso_Down01sigma"]= events["weight_isoelectron_id_sf_SelectedElectron_noiso_down"]/events["weight_isoelectron_id_sf_SelectedElectron_noiso_central"] 
    events["isomuon_id_sf_SelectedMuon_iso_Up01sigma"]=events["weight_isomuon_id_sf_SelectedMuon_iso_up"]/events["weight_isomuon_id_sf_SelectedMuon_iso_central"]
    events["isomuon_id_sf_SelectedMuon_iso_Down01sigma"]=events["weight_isomuon_id_sf_SelectedMuon_iso_down"]/events["weight_isomuon_id_sf_SelectedMuon_iso_central"]        
    events["isomuon_iso_sf_SelectedMuon_iso_Up01sigma"]=events["weight_isomuon_iso_sf_SelectedMuon_iso_up"]/events["weight_isomuon_iso_sf_SelectedMuon_iso_central"]
    events["isomuon_iso_sf_SelectedMuon_iso_Down01sigma"]=events["weight_isomuon_iso_sf_SelectedMuon_iso_down"]/events["weight_isomuon_iso_sf_SelectedMuon_iso_central"]        
    events["nonisoelectron_id_sf_SelectedElectron_noiso_Up01sigma"]=events["weight_nonisoelectron_id_sf_SelectedElectron_noiso_up"]/events["weight_nonisoelectron_id_sf_SelectedElectron_noiso_central"]
    events["nonisoelectron_id_sf_SelectedElectron_noiso_Down01sigma"]=events["weight_nonisoelectron_id_sf_SelectedElectron_noiso_down"]/events["weight_nonisoelectron_id_sf_SelectedElectron_noiso_central"]
    events["photon_id_sf_Diphoton_Photon_Up01sigma"]=events["weight_photon_id_sf_Diphoton_Photon_up"]/events["weight_photon_id_sf_Diphoton_Photon_central"]
    events["photon_id_sf_Diphoton_Photon_Down01sigma"]=events["weight_photon_id_sf_Diphoton_Photon_down"]/events["weight_photon_id_sf_Diphoton_Photon_central"]
    events["photon_presel_sf_Diphoton_Photon_Up01sigma"]=events["weight_photon_presel_sf_Diphoton_Photon_up"]/events["weight_photon_presel_sf_Diphoton_Photon_central"]
    events["photon_presel_sf_Diphoton_Photon_Down01sigma"]=events["weight_photon_presel_sf_Diphoton_Photon_down"]/events["weight_photon_presel_sf_Diphoton_Photon_central"]        
    events["trigger_sf_Up01sigma"]=events["weight_trigger_sf_up"]/events["weight_trigger_sf_central"]
    events["trigger_sf_Down01sigma"]=events["weight_trigger_sf_down"]/events["weight_trigger_sf_central"]
    if "weight_PNet_WvsQCD_MD_sf_GenmatchendFatJet_1W_central" in events.fields:
        events["PNetWvsQCDW1_sf_Up01sigma"]=events["weight_PNet_WvsQCD_MD_sf_GenmatchendFatJet_1W_up"]/events["weight_PNet_WvsQCD_MD_sf_GenmatchendFatJet_1W_central"]
        events["PNetWvsQCDW1_sf_Down01sigma"]=events["weight_PNet_WvsQCD_MD_sf_GenmatchendFatJet_1W_down"]/events["weight_PNet_WvsQCD_MD_sf_GenmatchendFatJet_1W_central"]
        events["PNetWvsQCDW1_mistagging_sf_Up01sigma"]=events["weight_PNet_WvsQCD_mistagging_sf_UnmatchendFatJet_1W_up"]/events["weight_PNet_WvsQCD_mistagging_sf_UnmatchendFatJet_1W_central"]
        events["PNetWvsQCDW1_mistagging_sf_Down01sigma"]=events["weight_PNet_WvsQCD_mistagging_sf_UnmatchendFatJet_1W_down"]/events["weight_PNet_WvsQCD_mistagging_sf_UnmatchendFatJet_1W_central"]        
    else:
        events["PNetWvsQCDW1_sf_Up01sigma"]=ak.ones_like(events.weight_central)
        events["PNetWvsQCDW1_sf_Down01sigma"]=ak.ones_like(events.weight_central)
        events["PNetWvsQCDW1_mistagging_sf_Up01sigma"]=ak.ones_like(events.weight_central)
        events["PNetWvsQCDW1_mistagging_sf_Down01sigma"]=ak.ones_like(events.weight_central)
    events["isoelectron_reco_sf_Up01sigma"]=events["weight_electron_reco_sf_SelectedElectron_iso_up"]/events["weight_electron_reco_sf_SelectedElectron_iso_central"]
    events["isoelectron_reco_sf_Down01sigma"]=events["weight_electron_reco_sf_SelectedElectron_iso_down"]/events["weight_electron_reco_sf_SelectedElectron_iso_central"]
    events["nonisoelectron_reco_sf_Up01sigma"]=events["weight_electron_reco_sf_SelectedElectron_noiso_up"]/events["weight_electron_reco_sf_SelectedElectron_noiso_central"]
    events["nonisoelectron_reco_sf_Down01sigma"]=events["weight_electron_reco_sf_SelectedElectron_noiso_down"]/events["weight_electron_reco_sf_SelectedElectron_noiso_central"]
    events["btag_reshape_jes_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_jes"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_jes_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_jes"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_lf_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_lf"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_lf_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_lf"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_hfstats1_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_hfstats1"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_hfstats1_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_hfstats1"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_hfstats2_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_hfstats2"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_hfstats2_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_hfstats2"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_cferr1_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_cferr1"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_cferr1_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_cferr1"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_cferr2_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_cferr2"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_cferr2_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_cferr2"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_hf_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_hf"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_hf_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_hf"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_lfstats1_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_lfstats1"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_lfstats1_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_lfstats1"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_lfstats2_sf_Up01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_up_lfstats2"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    events["btag_reshape_lfstats2_sf_Down01sigma"]=events["weight_btag_reshape_sf_SelectedbJet_down_lfstats2"]/events["weight_btag_reshape_sf_SelectedbJet_central"]
    if type == "sig":
        events=events[['signal','dZ','PNN_score','category','CMS_hgg_mass','weight','muon_highptreco_sf_Down01sigma','muon_highptreco_sf_Up01sigma','muon_highptid_sf_Down01sigma','muon_highptid_sf_Up01sigma','L1_prefiring_sf_Down01sigma','L1_prefiring_sf_Up01sigma','puWeight_Up01sigma','puWeight_Down01sigma','jet_pu_id_sf_Up01sigma','jet_pu_id_sf_Down01sigma','electron_veto_sf_Diphoton_Photon_Up01sigma','electron_veto_sf_Diphoton_Photon_Down01sigma','isoelectron_id_sf_SelectedElectron_iso_Up01sigma','isoelectron_id_sf_SelectedElectron_iso_Down01sigma','isoelectron_id_sf_SelectedElectron_noiso_Up01sigma','isoelectron_id_sf_SelectedElectron_noiso_Down01sigma','isomuon_id_sf_SelectedMuon_iso_Up01sigma','isomuon_id_sf_SelectedMuon_iso_Down01sigma','isomuon_iso_sf_SelectedMuon_iso_Up01sigma','isomuon_iso_sf_SelectedMuon_iso_Down01sigma','nonisoelectron_id_sf_SelectedElectron_noiso_Up01sigma','nonisoelectron_id_sf_SelectedElectron_noiso_Down01sigma','photon_id_sf_Diphoton_Photon_Up01sigma','photon_id_sf_Diphoton_Photon_Down01sigma','photon_presel_sf_Diphoton_Photon_Up01sigma','photon_presel_sf_Diphoton_Photon_Down01sigma','trigger_sf_Up01sigma','trigger_sf_Down01sigma','PNetWvsQCDW1_sf_Up01sigma','PNetWvsQCDW1_sf_Down01sigma','PNetWvsQCDW1_mistagging_sf_Up01sigma','PNetWvsQCDW1_mistagging_sf_Down01sigma','isoelectron_reco_sf_Up01sigma','isoelectron_reco_sf_Down01sigma','nonisoelectron_reco_sf_Up01sigma','nonisoelectron_reco_sf_Down01sigma','btag_reshape_jes_sf_Up01sigma','btag_reshape_jes_sf_Down01sigma','btag_reshape_lf_sf_Up01sigma','btag_reshape_lf_sf_Down01sigma','btag_reshape_hfstats1_sf_Up01sigma','btag_reshape_hfstats1_sf_Down01sigma','btag_reshape_hfstats2_sf_Up01sigma','btag_reshape_hfstats2_sf_Down01sigma','btag_reshape_cferr1_sf_Up01sigma','btag_reshape_cferr1_sf_Down01sigma','btag_reshape_cferr2_sf_Up01sigma','btag_reshape_cferr2_sf_Down01sigma','btag_reshape_hf_sf_Up01sigma','btag_reshape_hf_sf_Down01sigma','btag_reshape_lfstats1_sf_Up01sigma','btag_reshape_lfstats1_sf_Down01sigma','btag_reshape_lfstats2_sf_Up01sigma','btag_reshape_lfstats2_sf_Down01sigma']]
    elif "weight_PNbb_veto_sf_SelectedFatJet_up" in events.fields:
        events["PNXbb_sf_Up01sigma"]=events["weight_PNbb_veto_sf_SelectedFatJet_up"]/events["weight_PNbb_veto_sf_SelectedFatJet_central"]
        events["PNXbb_sf_Down01sigma"]=events["weight_PNbb_veto_sf_SelectedFatJet_down"]/events["weight_PNbb_veto_sf_SelectedFatJet_central"]
        events=events[['dZ','PNN_score','category','CMS_hgg_mass','weight','muon_highptreco_sf_Down01sigma','muon_highptreco_sf_Up01sigma','muon_highptid_sf_Down01sigma','muon_highptid_sf_Up01sigma','L1_prefiring_sf_Down01sigma','L1_prefiring_sf_Up01sigma','puWeight_Up01sigma','puWeight_Down01sigma','jet_pu_id_sf_Up01sigma','jet_pu_id_sf_Down01sigma','electron_veto_sf_Diphoton_Photon_Up01sigma','electron_veto_sf_Diphoton_Photon_Down01sigma','isoelectron_id_sf_SelectedElectron_iso_Up01sigma','isoelectron_id_sf_SelectedElectron_iso_Down01sigma','isoelectron_id_sf_SelectedElectron_noiso_Up01sigma','isoelectron_id_sf_SelectedElectron_noiso_Down01sigma','isomuon_id_sf_SelectedMuon_iso_Up01sigma','isomuon_id_sf_SelectedMuon_iso_Down01sigma','isomuon_iso_sf_SelectedMuon_iso_Up01sigma','isomuon_iso_sf_SelectedMuon_iso_Down01sigma','nonisoelectron_id_sf_SelectedElectron_noiso_Up01sigma','nonisoelectron_id_sf_SelectedElectron_noiso_Down01sigma','photon_id_sf_Diphoton_Photon_Up01sigma','photon_id_sf_Diphoton_Photon_Down01sigma','photon_presel_sf_Diphoton_Photon_Up01sigma','photon_presel_sf_Diphoton_Photon_Down01sigma','trigger_sf_Up01sigma','trigger_sf_Down01sigma','PNetWvsQCDW1_sf_Up01sigma','PNetWvsQCDW1_sf_Down01sigma','PNetWvsQCDW1_mistagging_sf_Up01sigma','PNetWvsQCDW1_mistagging_sf_Down01sigma','isoelectron_reco_sf_Up01sigma','isoelectron_reco_sf_Down01sigma','nonisoelectron_reco_sf_Up01sigma','nonisoelectron_reco_sf_Down01sigma','btag_reshape_jes_sf_Up01sigma','btag_reshape_jes_sf_Down01sigma','btag_reshape_lf_sf_Up01sigma','btag_reshape_lf_sf_Down01sigma','btag_reshape_hfstats1_sf_Up01sigma','btag_reshape_hfstats1_sf_Down01sigma','btag_reshape_hfstats2_sf_Up01sigma','btag_reshape_hfstats2_sf_Down01sigma','btag_reshape_cferr1_sf_Up01sigma','btag_reshape_cferr1_sf_Down01sigma','btag_reshape_cferr2_sf_Up01sigma','btag_reshape_cferr2_sf_Down01sigma','btag_reshape_hf_sf_Up01sigma','btag_reshape_hf_sf_Down01sigma','btag_reshape_lfstats1_sf_Up01sigma','btag_reshape_lfstats1_sf_Down01sigma','btag_reshape_lfstats2_sf_Up01sigma','btag_reshape_lfstats2_sf_Down01sigma','PNXbb_sf_Up01sigma','PNXbb_sf_Down01sigma']]
   
    else:
        events=events[['dZ','PNN_score','category','CMS_hgg_mass','weight','muon_highptreco_sf_Down01sigma','muon_highptreco_sf_Up01sigma','muon_highptid_sf_Down01sigma','muon_highptid_sf_Up01sigma','L1_prefiring_sf_Down01sigma','L1_prefiring_sf_Up01sigma','puWeight_Up01sigma','puWeight_Down01sigma','jet_pu_id_sf_Up01sigma','jet_pu_id_sf_Down01sigma','electron_veto_sf_Diphoton_Photon_Up01sigma','electron_veto_sf_Diphoton_Photon_Down01sigma','isoelectron_id_sf_SelectedElectron_iso_Up01sigma','isoelectron_id_sf_SelectedElectron_iso_Down01sigma','isoelectron_id_sf_SelectedElectron_noiso_Up01sigma','isoelectron_id_sf_SelectedElectron_noiso_Down01sigma','isomuon_id_sf_SelectedMuon_iso_Up01sigma','isomuon_id_sf_SelectedMuon_iso_Down01sigma','isomuon_iso_sf_SelectedMuon_iso_Up01sigma','isomuon_iso_sf_SelectedMuon_iso_Down01sigma','nonisoelectron_id_sf_SelectedElectron_noiso_Up01sigma','nonisoelectron_id_sf_SelectedElectron_noiso_Down01sigma','photon_id_sf_Diphoton_Photon_Up01sigma','photon_id_sf_Diphoton_Photon_Down01sigma','photon_presel_sf_Diphoton_Photon_Up01sigma','photon_presel_sf_Diphoton_Photon_Down01sigma','trigger_sf_Up01sigma','trigger_sf_Down01sigma','PNetWvsQCDW1_sf_Up01sigma','PNetWvsQCDW1_sf_Down01sigma','PNetWvsQCDW1_mistagging_sf_Up01sigma','PNetWvsQCDW1_mistagging_sf_Down01sigma','isoelectron_reco_sf_Up01sigma','isoelectron_reco_sf_Down01sigma','nonisoelectron_reco_sf_Up01sigma','nonisoelectron_reco_sf_Down01sigma','btag_reshape_jes_sf_Up01sigma','btag_reshape_jes_sf_Down01sigma','btag_reshape_lf_sf_Up01sigma','btag_reshape_lf_sf_Down01sigma','btag_reshape_hfstats1_sf_Up01sigma','btag_reshape_hfstats1_sf_Down01sigma','btag_reshape_hfstats2_sf_Up01sigma','btag_reshape_hfstats2_sf_Down01sigma','btag_reshape_cferr1_sf_Up01sigma','btag_reshape_cferr1_sf_Down01sigma','btag_reshape_cferr2_sf_Up01sigma','btag_reshape_cferr2_sf_Down01sigma','btag_reshape_hf_sf_Up01sigma','btag_reshape_hf_sf_Down01sigma','btag_reshape_lfstats1_sf_Up01sigma','btag_reshape_lfstats1_sf_Down01sigma','btag_reshape_lfstats2_sf_Up01sigma','btag_reshape_lfstats2_sf_Down01sigma']]
    return events
print(events_vbf.fields)
events_sig = add_sf_branches(events_sig,type="sig")
events_vbf = add_sf_branches(events_vbf,type="bkg")
events_ggh = add_sf_branches(events_ggh,type="bkg")
events_vh = add_sf_branches(events_vh,type="bkg")
events_tth = add_sf_branches(events_tth,type="bkg")

events_sig_FHhighpurity = events_sig[(events_sig['category']==4)&(events_sig['PNN_score'] > FHcut1) & (events_sig['PNN_score'] <= 1)]
events_sig_FHlowpurity = events_sig[(events_sig['category']==4)&(events_sig['PNN_score'] > FHcut2) & (events_sig['PNN_score'] <= FHcut1)]
ak.to_parquet(events_sig_FHhighpurity,directory_path+signal_samples['sig_output_name'][0]+"_FHhighpurity.parquet")
ak.to_parquet(events_sig_FHlowpurity,directory_path+signal_samples['sig_output_name'][0]+"_FHlowpurity.parquet")
events_sig_SLhighpurity = events_sig[(events_sig['category']==3)&(events_sig['PNN_score'] > SLcut1) & (events_sig['PNN_score'] <= 1)]
events_sig_SLlowpurity = events_sig[(events_sig['category']==3)&(events_sig['PNN_score'] > SLcut2) & (events_sig['PNN_score'] <= SLcut1)]
ak.to_parquet(events_sig_SLhighpurity,directory_path+signal_samples['sig_output_name'][0]+"_SLhighpurity.parquet")
ak.to_parquet(events_sig_SLlowpurity,directory_path+signal_samples['sig_output_name'][0]+"_SLlowpurity.parquet")
cat3_tagging_eff_SLhighpurity = ak.sum(events_sig_SLhighpurity.weight)/ak.sum(events_sig[events_sig.category==3].weight)
cat3_tagging_eff_SLlowpurity = ak.sum(events_sig_SLlowpurity.weight)/ak.sum(events_sig[events_sig.category==3].weight)
cat4_tagging_eff_FHhighpurity = ak.sum(events_sig_FHhighpurity.weight)/ak.sum(events_sig[events_sig.category==4].weight)
cat4_tagging_eff_FHlowpurity = ak.sum(events_sig_FHlowpurity.weight)/ak.sum(events_sig[events_sig.category==4].weight)
events_vbf_FHhighpurity = events_vbf[(events_vbf.category==4)&(events_vbf['PNN_score'] > FHcut1) & (events_vbf['PNN_score'] <= 1)]
events_vbf_FHlowpurity = events_vbf[(events_vbf.category==4)&(events_vbf['PNN_score'] > FHcut2) & (events_vbf['PNN_score'] <= FHcut1)]
ak.to_parquet(events_vbf_FHhighpurity,directory_path+signal_samples['vbf_output_name'][0]+"_FHhighpurity.parquet")
ak.to_parquet(events_vbf_FHlowpurity,directory_path+signal_samples['vbf_output_name'][0]+"_FHlowpurity.parquet")
events_vbf_SLhighpurity = events_vbf[(events_vbf.category==3)&(events_vbf['PNN_score'] > SLcut1) & (events_vbf['PNN_score'] <= 1)]
events_vbf_SLlowpurity = events_vbf[(events_vbf.category==3)&(events_vbf['PNN_score'] > SLcut2) & (events_vbf['PNN_score'] <= SLcut1)]
ak.to_parquet(events_vbf_SLhighpurity,directory_path+signal_samples['vbf_output_name'][0]+"_SLhighpurity.parquet")
ak.to_parquet(events_vbf_SLlowpurity,directory_path+signal_samples['vbf_output_name'][0]+"_SLlowpurity.parquet")

events_vh_FHhighpurity = events_vh[(events_vh.category==4)&(events_vh['PNN_score'] > FHcut1) & (events_vh['PNN_score'] <= 1)]
events_vh_FHlowpurity = events_vh[(events_vh.category==4)&(events_vh['PNN_score'] > FHcut2) & (events_vh['PNN_score'] <= FHcut1)]
ak.to_parquet(events_vh_FHhighpurity,directory_path+signal_samples['vh_output_name'][0]+"_FHhighpurity.parquet")
ak.to_parquet(events_vh_FHlowpurity,directory_path+signal_samples['vh_output_name'][0]+"_FHlowpurity.parquet")
events_vh_SLhighpurity = events_vh[(events_vh.category==3)&(events_vh['PNN_score'] > SLcut1) & (events_vh['PNN_score'] <= 1)]
events_vh_SLlowpurity = events_vh[(events_vh.category==3)&(events_vh['PNN_score'] > SLcut2) & (events_vh['PNN_score'] <= SLcut1)]
ak.to_parquet(events_vh_SLhighpurity,directory_path+signal_samples['vh_output_name'][0]+"_SLhighpurity.parquet")
ak.to_parquet(events_vh_SLlowpurity,directory_path+signal_samples['vh_output_name'][0]+"_SLlowpurity.parquet")

events_ggh_FHhighpurity = events_ggh[(events_ggh.category==4)&(events_ggh['PNN_score'] > FHcut1) & (events_ggh['PNN_score'] <= 1)]
events_ggh_FHlowpurity = events_ggh[(events_ggh.category==4)&(events_ggh['PNN_score'] > FHcut2) & (events_ggh['PNN_score'] <= FHcut1)]
ak.to_parquet(events_ggh_FHhighpurity,directory_path+signal_samples['ggh_output_name'][0]+"_FHhighpurity.parquet")
ak.to_parquet(events_ggh_FHlowpurity,directory_path+signal_samples['ggh_output_name'][0]+"_FHlowpurity.parquet")
events_ggh_SLhighpurity = events_ggh[(events_ggh.category==3)&(events_ggh['PNN_score'] > SLcut1) & (events_ggh['PNN_score'] <= 1)]
events_ggh_SLlowpurity = events_ggh[(events_ggh.category==3)&(events_ggh['PNN_score'] > SLcut2) & (events_ggh['PNN_score'] <= SLcut1)]
ak.to_parquet(events_ggh_SLhighpurity,directory_path+signal_samples['ggh_output_name'][0]+"_SLhighpurity.parquet")
ak.to_parquet(events_ggh_SLlowpurity,directory_path+signal_samples['ggh_output_name'][0]+"_SLlowpurity.parquet")

events_tth_FHhighpurity = events_tth[(events_tth.category==4)&(events_tth['PNN_score'] > FHcut1) & (events_tth['PNN_score'] <= 1)]
events_tth_FHlowpurity = events_tth[(events_tth.category==4)&(events_tth['PNN_score'] > FHcut2) & (events_tth['PNN_score'] <= FHcut1)]
ak.to_parquet(events_tth_FHhighpurity,directory_path+signal_samples['tth_output_name'][0]+"_FHhighpurity.parquet")
ak.to_parquet(events_tth_FHlowpurity,directory_path+signal_samples['tth_output_name'][0]+"_FHlowpurity.parquet")
events_tth_SLhighpurity = events_tth[(events_tth.category==3)&(events_tth['PNN_score'] > SLcut1) & (events_tth['PNN_score'] <= 1)]
events_tth_SLlowpurity = events_tth[(events_tth.category==3)&(events_tth['PNN_score'] > SLcut2) & (events_tth['PNN_score'] <= SLcut1)]
ak.to_parquet(events_tth_SLhighpurity,directory_path+signal_samples['tth_output_name'][0]+"_SLhighpurity.parquet")
ak.to_parquet(events_tth_SLlowpurity,directory_path+signal_samples['tth_output_name'][0]+"_SLlowpurity.parquet")


#get data once only for the nominal parquet
events_data["CMS_hgg_mass"]=events_data["Diphoton_mass"]
events_data['weight']=events_data.weight_central
events_data=events_data[['CMS_hgg_mass','weight','PNN_score','category']]
events_data_FHhighpurity = events_data[(events_data.category==4)&(events_data['PNN_score'] > FHcut1) & (events_data['PNN_score'] <= 1)]
events_data_FHlowpurity = events_data[(events_data.category==4)&(events_data['PNN_score'] > FHcut2) & (events_data['PNN_score'] <= FHcut1)]
events_data_SLhighpurity = events_data[(events_data.category==3)&(events_data['PNN_score'] > SLcut1) & (events_data['PNN_score'] <= 1)]
events_data_SLlowpurity = events_data[(events_data.category==3)&(events_data['PNN_score'] > SLcut2) & (events_data['PNN_score'] <= SLcut1)]
massname="MX"+(signal_samples['sig_output_name'][0].split("MX"))[1].split("_cat34")[0]
FHsigcatAname="wwgg_cat34FHhighpurity"

FHdataA_rootname="Data_"+year+"_cat34FHhighpurity_"+massname+".root"
FHdataA_treename="Data_13TeV_cat34FHhighpurity"
FHsigcatBname="wwgg_cat34FHlowpurity"
FHdataB_rootname="Data_"+year+"_cat34FHlowpurity_"+massname+".root"
FHdataB_treename="Data_13TeV_cat34FHlowpurity"
FHdata_Acat_output_path=directory_path+FHdataA_rootname.replace(".root",".parquet")
FHdata_Bcat_output_path=directory_path+FHdataB_rootname.replace(".root",".parquet")
ak.to_parquet(events_data_FHhighpurity, FHdata_Acat_output_path)
ak.to_parquet(events_data_FHlowpurity, FHdata_Bcat_output_path)

FH_FHhighpurity=ak.sum(events_sig_FHhighpurity['weight'])
FH_FHlowpurity=ak.sum(events_sig_FHlowpurity['weight'])

SL_SLhighpurity=ak.sum(events_sig_SLhighpurity['weight'])
SL_SLlowpurity=ak.sum(events_sig_SLlowpurity['weight'])
vbf_FHhighpurity=ak.sum(events_vbf_FHhighpurity['weight'])
vbf_FHlowpurity=ak.sum(events_vbf_FHlowpurity['weight'])
vbf_SLhighpurity=ak.sum(events_vbf_SLhighpurity['weight'])
vbf_SLlowpurity=ak.sum(events_vbf_SLlowpurity['weight'])
vh_FHhighpurity=ak.sum(events_vh_FHhighpurity['weight'])
vh_FHlowpurity=ak.sum(events_vh_FHlowpurity['weight'])
vh_SLhighpurity=ak.sum(events_vh_SLhighpurity['weight'])
vh_SLlowpurity=ak.sum(events_vh_SLlowpurity['weight'])
ggh_FHhighpurity=ak.sum(events_ggh_FHhighpurity['weight'])
ggh_FHlowpurity=ak.sum(events_ggh_FHlowpurity['weight'])
ggh_SLhighpurity=ak.sum(events_ggh_SLhighpurity['weight'])
ggh_SLlowpurity=ak.sum(events_ggh_SLlowpurity['weight'])
tth_FHhighpurity=ak.sum(events_tth_FHhighpurity['weight'])
tth_FHlowpurity=ak.sum(events_tth_FHlowpurity['weight'])
tth_SLhighpurity=ak.sum(events_tth_SLhighpurity['weight'])
tth_SLlowpurity=ak.sum(events_tth_SLlowpurity['weight'])

SLsigcatAname="cat34SLhighpurity"

SLdataA_rootname="Data_"+year+"_"+SLsigcatAname+"_"+massname+".root"
SLdataA_treename="Data_13TeV_"+SLsigcatAname
SLsigcatBname="cat34SLlowpurity"
SLdataB_rootname="Data_"+year+"_"+SLsigcatBname+"_"+massname+".root"
SLdataB_treename="Data_13TeV_"+SLsigcatBname
SLdata_Acat_output_path=directory_path+SLdataA_rootname.replace(".root",".parquet")
SLdata_Bcat_output_path=directory_path+SLdataB_rootname.replace(".root",".parquet")
ak.to_parquet(events_data_SLhighpurity, SLdata_Acat_output_path)
ak.to_parquet(events_data_SLlowpurity, SLdata_Bcat_output_path)
parquet_to_root(SLdata_Acat_output_path,directory_path+SLdataA_rootname,treename=SLdataA_treename,verbose=False)
parquet_to_root(SLdata_Bcat_output_path,directory_path+SLdataB_rootname,treename=SLdataB_treename,verbose=False)
parquet_to_root(FHdata_Acat_output_path,directory_path+FHdataA_rootname,treename=FHdataA_treename,verbose=False)
parquet_to_root(FHdata_Bcat_output_path,directory_path+FHdataB_rootname,treename=FHdataB_treename,verbose=False)
print('start to process all the samples')
def process_sig_samples(preprocessor,FHfile,SLfile,vbffile,vhfile,tthfile,gghfile,sigoutput,vbfoutput,vhoutput,tthoutput,gghoutput,input_features,FHcut1,FHcut2):   
    def add_shape_uncertainty_br(events):
        events["CMS_hgg_mass"] = events["Diphoton_mass"]
        events["weight"] = events["weight_central"]
        events["dZ"] = np.ones(len(events['CMS_hgg_mass']))
        events = events[['CMS_hgg_mass', 'weight', 'dZ', 'PNN_score','category']]
        return events    
    def sH_filter(data_path):
        data = ak.from_parquet(data_path)
        data = data[(data['category'] == 3) | (data['category'] == 4) ]
        data = data[data['Diphoton_minID_modified'] > -0.7]
        return data
    mx = sigoutput.split('_')[1].split('X')[1]
    my = sigoutput.split('_')[2].split('Y')[1]
    events_sigFH = preprocessor.get_FHSL_samples(FHfile)
    events_sigSL = preprocessor.get_FHSL_samples(SLfile)
    events_sig = ak.concatenate([events_sigFH, events_sigSL])
    del events_sigFH
    del events_sigSL    
    if year == "2017":
        events_sig = remove_YHbrHgg(events_sig)
    events_vbf= sH_filter(signal_samples['VBFpath'][0])
    events_vh = sH_filter(signal_samples['VHpath'][0])
    events_tth= sH_filter(signal_samples['ttHpath'][0])
    events_ggh= sH_filter(signal_samples['ggHpath'][0])
    events_vbf_cat4=preprocessor.get_FH_singleH_bkg_samples(events_vbf[events_vbf.category==4], mx, my)
    events_vh_cat4=preprocessor.get_FH_singleH_bkg_samples(events_vh[events_vh.category==4], mx, my)   
    events_tth_cat4=preprocessor.get_FH_singleH_bkg_samples(events_tth[events_tth.category==4], mx, my)
    events_ggh_cat4=preprocessor.get_FH_singleH_bkg_samples(events_ggh[events_ggh.category==4], mx, my)
    events_vbf_cat3=preprocessor.get_SL_singleH_bkg_samples(events_vbf[events_vbf.category==3], mx, my)
    events_vh_cat3=preprocessor.get_SL_singleH_bkg_samples(events_vh[events_vh.category==3], mx, my)   
    events_tth_cat3=preprocessor.get_SL_singleH_bkg_samples(events_tth[events_tth.category==3], mx, my)
    events_ggh_cat3=preprocessor.get_SL_singleH_bkg_samples(events_ggh[events_ggh.category==3], mx, my)

    events_vbf = ak.concatenate([events_vbf_cat4, events_vbf_cat3])
    events_vh = ak.concatenate([events_vh_cat4, events_vh_cat3])
    events_tth = ak.concatenate([events_tth_cat4, events_tth_cat3])
    events_ggh = ak.concatenate([events_ggh_cat4, events_ggh_cat3])
    del events_vbf_cat4, events_vbf_cat3, events_vh_cat4, events_vh_cat3, events_tth_cat4, events_tth_cat3, events_ggh_cat4, events_ggh_cat3
    
    PNN_score = model_predict(events_vbf, model, loaded_scaler, input_features)
    events_vbf['PNN_score'] = PNN_score
    PNN_score = model_predict(events_vh, model, loaded_scaler, input_features)
    events_vh['PNN_score'] = PNN_score
    PNN_score = model_predict(events_tth, model, loaded_scaler, input_features)
    events_tth['PNN_score'] = PNN_score
    PNN_score = model_predict(events_ggh, model, loaded_scaler, input_features)
    events_ggh['PNN_score'] = PNN_score
    PNN_score = model_predict(events_sig, model, loaded_scaler, input_features)
    events_sig['PNN_score'] = PNN_score

    events_sig=add_shape_uncertainty_br(events_sig)
    events_vbf=add_shape_uncertainty_br(events_vbf)
    events_vh=add_shape_uncertainty_br(events_vh)
    events_tth=add_shape_uncertainty_br(events_tth)
    events_ggh=add_shape_uncertainty_br(events_ggh)
    
    events_sig_FHhighpurity = events_sig[(events_sig.category==4)&(events_sig['PNN_score'] > FHcut1) & (events_sig['PNN_score'] <= 1)]
    events_sig_FHlowpurity = events_sig[(events_sig.category==4)&(events_sig['PNN_score'] > FHcut2) & (events_sig['PNN_score'] <= FHcut1)]
    ak.to_parquet(events_sig_FHhighpurity, directory_path + sigoutput + "_FHhighpurity.parquet")
    ak.to_parquet(events_sig_FHlowpurity, directory_path + sigoutput + "_FHlowpurity.parquet")

    events_vbf_FHhighpurity = events_vbf[(events_vbf.category==4)&(events_vbf['PNN_score'] > FHcut1) & (events_vbf['PNN_score'] <= 1)]
    events_vbf_FHlowpurity = events_vbf[(events_vbf.category==4)&(events_vbf['PNN_score'] > FHcut2) & (events_vbf['PNN_score'] <= FHcut1)]
    ak.to_parquet(events_vbf_FHhighpurity, directory_path + vbfoutput + "_FHhighpurity.parquet")
    ak.to_parquet(events_vbf_FHlowpurity, directory_path + vbfoutput + "_FHlowpurity.parquet")
    events_vh_FHhighpurity = events_vh[(events_vh.category==4)&(events_vh['PNN_score'] > FHcut1) & (events_vh['PNN_score'] <= 1)]
    events_vh_FHlowpurity = events_vh[(events_vh.category==4)&(events_vh['PNN_score'] > FHcut2) & (events_vh['PNN_score'] <= FHcut1)]
    ak.to_parquet(events_vh_FHhighpurity, directory_path + vhoutput + "_FHhighpurity.parquet")
    ak.to_parquet(events_vh_FHlowpurity, directory_path + vhoutput + "_FHlowpurity.parquet")
    events_tth_FHhighpurity = events_tth[(events_tth.category==4)&(events_tth['PNN_score'] > FHcut1) & (events_tth['PNN_score'] <= 1)]
    events_tth_FHlowpurity = events_tth[(events_tth.category==4)&(events_tth['PNN_score'] > FHcut2) & (events_tth['PNN_score'] <= FHcut1)]
    ak.to_parquet(events_tth_FHhighpurity, directory_path + tthoutput + "_FHhighpurity.parquet")
    ak.to_parquet(events_tth_FHlowpurity, directory_path + tthoutput + "_FHlowpurity.parquet")
    events_ggh_FHhighpurity = events_ggh[(events_ggh.category==4)&(events_ggh['PNN_score'] > FHcut1) & (events_ggh['PNN_score'] <= 1)]
    events_ggh_FHlowpurity = events_ggh[(events_ggh.category==4)&(events_ggh['PNN_score'] > FHcut2) & (events_ggh['PNN_score'] <= FHcut1)]
    ak.to_parquet(events_ggh_FHhighpurity, directory_path + gghoutput + "_FHhighpurity.parquet")
    ak.to_parquet(events_ggh_FHlowpurity, directory_path + gghoutput + "_FHlowpurity.parquet")
    
    
    
    events_sig_SLhighpurity = events_sig[(events_sig.category==3)&(events_sig['PNN_score'] > SLcut1) & (events_sig['PNN_score'] <= 1)]
    events_sig_SLlowpurity = events_sig[(events_sig.category==3)&(events_sig['PNN_score'] > SLcut2) & (events_sig['PNN_score'] <= SLcut1)]
    ak.to_parquet(events_sig_SLhighpurity, directory_path + sigoutput + "_SLhighpurity.parquet")
    ak.to_parquet(events_sig_SLlowpurity, directory_path + sigoutput + "_SLlowpurity.parquet")
    
    events_vbf_SLhighpurity = events_vbf[(events_vbf.category==3)&(events_vbf['PNN_score'] > SLcut1) & (events_vbf['PNN_score'] <= 1)]
    events_vbf_SLlowpurity = events_vbf[(events_vbf.category==3)&(events_vbf['PNN_score'] > SLcut2) & (events_vbf['PNN_score'] <= SLcut1)]
    ak.to_parquet(events_vbf_SLhighpurity, directory_path + vbfoutput + "_SLhighpurity.parquet")
    ak.to_parquet(events_vbf_SLlowpurity, directory_path + vbfoutput + "_SLlowpurity.parquet")
    events_vh_SLhighpurity = events_vh[(events_vh.category==3)&(events_vh['PNN_score'] > SLcut1) & (events_vh['PNN_score'] <= 1)]
    events_vh_SLlowpurity = events_vh[(events_vh.category==3)&(events_vh['PNN_score'] > SLcut2) & (events_vh['PNN_score'] <= SLcut1)]
    ak.to_parquet(events_vh_SLhighpurity, directory_path + vhoutput + "_SLhighpurity.parquet")
    ak.to_parquet(events_vh_SLlowpurity, directory_path + vhoutput + "_SLlowpurity.parquet")
    events_tth_SLhighpurity = events_tth[(events_tth.category==3)&(events_tth['PNN_score'] > SLcut1) & (events_tth['PNN_score'] <= 1)]
    events_tth_SLlowpurity = events_tth[(events_tth.category==3)&(events_tth['PNN_score'] > SLcut2) & (events_tth['PNN_score'] <= SLcut1)]
    ak.to_parquet(events_tth_SLhighpurity, directory_path + tthoutput + "_SLhighpurity.parquet")
    ak.to_parquet(events_tth_SLlowpurity, directory_path + tthoutput + "_SLlowpurity.parquet")
    events_ggh_SLhighpurity = events_ggh[(events_ggh.category==3)&(events_ggh['PNN_score'] > SLcut1) & (events_ggh['PNN_score'] <= 1)]
    events_ggh_SLlowpurity = events_ggh[(events_ggh.category==3)&(events_ggh['PNN_score'] > SLcut2) & (events_ggh['PNN_score'] <= SLcut1)]
    ak.to_parquet(events_ggh_SLhighpurity, directory_path + gghoutput + "_SLhighpurity.parquet")
    ak.to_parquet(events_ggh_SLlowpurity, directory_path + gghoutput + "_SLlowpurity.parquet")
    
    FHhighpuritylen=len(events_sig_FHhighpurity)
    return FHhighpuritylen
for i in range(1, len(signal_samples['FHpath'])):
    print(i)
    result=process_sig_samples(preprocessor,signal_samples['FHpath'][i], signal_samples['SLpath'][i], signal_samples['VBFpath'][i],signal_samples['VHpath'][i],signal_samples['ttHpath'][i],signal_samples['ggHpath'][i],signal_samples['sig_output_name'][i], signal_samples['vbf_output_name'][i],signal_samples['vh_output_name'][i],signal_samples['tth_output_name'][i],signal_samples['ggh_output_name'][i], input_features, FHcut1, FHcut2)
    # print('high purity signal:', result)
def process_FHhighpurity_sigfile(file):
    signal = file.split("/")[-1].split("_FHhighpurity")[0].split("merge")[0]
    signaltype = "wwgg"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]

    if "down" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34FHhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34FHhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34FHhighpurity"
    rootname=directory_path+file.split("/")[-1].replace("parquet", "root")
    print("filename:",rootname)
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")

    return tree_name
def process_FHlowpurity_sigfile(file):
    signal = file.split("/")[-1].split("_FHlowpurity")[0].split("merge")[0]
    signaltype = "wwgg"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]

    if "down" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34FHlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34FHlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34FHlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")

    return tree_name
def process_FHhighpurity_VBFfile(file):
    signal = file.split("/")[-1].split("_FHhighpurity")[0].split("merge")[0]
    signaltype = "VBF"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34FHhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34FHhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34FHhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHhighpurity_VHfile(file):
    signal = file.split("/")[-1].split("_FHhighpurity")[0].split("merge")[0]
    signaltype = "VH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34FHhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34FHhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34FHhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHhighpurity_TTHfile(file):
    signal = file.split("/")[-1].split("_FHhighpurity")[0].split("merge")[0]
    signaltype = "TTH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34FHhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34FHhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34FHhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHhighpurity_GGHfile(file):
    signal = file.split("/")[-1].split("_FHhighpurity")[0].split("merge")[0]
    signaltype = "GGH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34FHhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34FHhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34FHhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHlowpurity_VBFfile(file):
    signal = file.split("/")[-1].split("_FHlowpurity")[0].split("merge")[0]
    signaltype = "VBF"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34FHlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34FHlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34FHlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHlowpurity_VHfile(file):
    signal = file.split("/")[-1].split("_FHlowpurity")[0].split("merge")[0]
    signaltype = "VH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34FHlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34FHlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34FHlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHlowpurity_TTHfile(file):
    signal = file.split("/")[-1].split("_FHlowpurity")[0].split("merge")[0]
    signaltype = "TTH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34FHlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34FHlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34FHlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_FHlowpurity_GGHfile(file):
    signal = file.split("/")[-1].split("_FHlowpurity")[0].split("merge")[0]
    signaltype = "GGH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34FHlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34FHlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34FHlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLhighpurity_sigfile(file):
    signal = file.split("/")[-1].split("_SLhighpurity")[0].split("merge")[0]
    signaltype = "wwgg"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]

    if "down" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34SLhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34SLhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34SLhighpurity"
    rootname=directory_path+file.split("/")[-1].replace("parquet", "root")
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")

    return tree_name
def process_SLlowpurity_sigfile(file):
    signal = file.split("/")[-1].split("_SLlowpurity")[0].split("merge")[0]
    signaltype = "wwgg"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]

    if "down" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34SLlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34SLlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhwwgg_125_13TeV_cat34SLlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")

    return tree_name
def process_SLlowpurity_VBFfile(file):
    signal = file.split("/")[-1].split("_SLlowpurity")[0].split("merge")[0]
    signaltype = "VBF"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34SLlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34SLlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34SLlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLlowpurity_VHfile(file):
    signal = file.split("/")[-1].split("_SLlowpurity")[0].split("merge")[0]
    signaltype = "VH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34SLlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34SLlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34SLlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLlowpurity_TTHfile(file):
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34SLlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34SLlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34SLlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLlowpurity_GGHfile(file):
    signal = file.split("/")[-1].split("_SLlowpurity")[0].split("merge")[0]
    signaltype = "GGH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34SLlowpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34SLlowpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34SLlowpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLhighpurity_VBFfile(file):
    signal = file.split("/")[-1].split("_SLhighpurity")[0].split("merge")[0]
    signaltype = "VBF"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34SLhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34SLhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVBF_125_13TeV_cat34SLhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLhighpurity_VHfile(file):
    signal = file.split("/")[-1].split("_SLhighpurity")[0].split("merge")[0]
    signaltype = "VH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34SLhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34SLhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhVH_125_13TeV_cat34SLhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLhighpurity_TTHfile(file):
    signal = file.split("/")[-1].split("_SLhighpurity")[0].split("merge")[0]
    signaltype = "TTH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34SLhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34SLhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhTTH_125_13TeV_cat34SLhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name
def process_SLhighpurity_GGHfile(file):
    signal = file.split("/")[-1].split("_SLhighpurity")[0].split("merge")[0]
    signaltype = "GGH"
    name=file.split("/")[-1].split('merged_')[-1]
    if "down" in name:
        sys=name.split("_down")[0]
    elif "up" in name:
        sys=name.split("_up")[0]
    if "down" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34SLhighpurity_" + sys + "Down01sigma"
    elif "up" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34SLhighpurity_" + sys + "Up01sigma"
    elif "nominal" in file.split("/")[-1]:
        tree_name = "ggyhGGH_125_13TeV_cat34SLhighpurity"
    parquet_to_root(
        file,
        directory_path
        + file.split("/")[-1].replace("parquet", "root"),
        treename=tree_name,
    )
    print("done")
    return tree_name

import multiprocessing
if __name__ == "__main__":
    print("starting to get root")

    FHhighpurity_sigfiles = glob.glob(directory_path+"/CombineFHSL_MX"+mx+"_MY"+my+"_cat34_m*_FHhighpurity.parquet")
    FHlowpurity_sigfiles = glob.glob(directory_path+"/CombineFHSL_MX"+mx+"_MY"+my+"_cat34_m*_FHlowpurity.parquet")
    FHhighpurity_VBFfiles = glob.glob(directory_path+"/VBF_MX"+mx+"_MY"+my+"_cat34_m*_FHhighpurity.parquet")
    FHlowpurity_VBFfiles = glob.glob(directory_path+"/VBF_MX"+mx+"_MY"+my+"_cat34_m*_FHlowpurity.parquet")
    FHhighpurity_VHfiles = glob.glob(directory_path+"/VH_MX"+mx+"_MY"+my+"_cat34_m*_FHhighpurity.parquet")
    FHlowpurity_VHfiles = glob.glob(directory_path+"/VH_MX"+mx+"_MY"+my+"_cat34_m*_FHlowpurity.parquet")
    FHhighpurity_TTHfiles = glob.glob(directory_path+"/TTH_MX"+mx+"_MY"+my+"_cat34_m*_FHhighpurity.parquet")
    FHlowpurity_TTHfiles = glob.glob(directory_path+"/TTH_MX"+mx+"_MY"+my+"_cat34_m*_FHlowpurity.parquet")
    FHhighpurity_GGHfiles = glob.glob(directory_path+"/GGH_MX"+mx+"_MY"+my+"_cat34_m*_FHhighpurity.parquet")
    FHlowpurity_GGHfiles = glob.glob(directory_path+"/GGH_MX"+mx+"_MY"+my+"_cat34_m*_FHlowpurity.parquet")

    SLhighpurity_sigfiles = glob.glob(directory_path+"/CombineFHSL_MX"+mx+"_MY"+my+"_cat34_m*_SLhighpurity.parquet")
    SLlowpurity_sigfiles = glob.glob(directory_path+"/CombineFHSL_MX"+mx+"_MY"+my+"_cat34_m*_SLlowpurity.parquet")
    SLhighpurity_VBFfiles = glob.glob(directory_path+"/VBF_MX"+mx+"_MY"+my+"_cat34_m*_SLhighpurity.parquet")
    SLlowpurity_VBFfiles = glob.glob(directory_path+"/VBF_MX"+mx+"_MY"+my+"_cat34_m*_SLlowpurity.parquet")
    SLhighpurity_VHfiles = glob.glob(directory_path+"/VH_MX"+mx+"_MY"+my+"_cat34_m*_SLhighpurity.parquet")
    SLlowpurity_VHfiles = glob.glob(directory_path+"/VH_MX"+mx+"_MY"+my+"_cat34_m*_SLlowpurity.parquet")
    SLhighpurity_TTHfiles = glob.glob(directory_path+"/TTH_MX"+mx+"_MY"+my+"_cat34_m*_SLhighpurity.parquet")
    SLlowpurity_TTHfiles = glob.glob(directory_path+"/TTH_MX"+mx+"_MY"+my+"_cat34_m*_SLlowpurity.parquet")
    SLhighpurity_GGHfiles = glob.glob(directory_path+"/GGH_MX"+mx+"_MY"+my+"_cat34_m*_SLhighpurity.parquet")
    SLlowpurity_GGHfiles = glob.glob(directory_path+"/GGH_MX"+mx+"_MY"+my+"_cat34_m*_SLlowpurity.parquet")
    
    #multiprocessing to convert parquet to root, and hadd the root files for highpurity and lowpurity WWggsiganl
    pool = multiprocessing.Pool(processes=10)
    results = []
    #highpurity signal
    for file in tqdm(FHhighpurity_sigfiles):
        result = pool.apply_async(process_FHhighpurity_sigfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_wwgg_cat34FHhighpurity.root '+directory_path+'CombineFHSL_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'CombineFHSL_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    #lowpurity signal
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHlowpurity_sigfiles):
        result = pool.apply_async(process_FHlowpurity_sigfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_wwgg_cat34FHlowpurity.root '+directory_path+'CombineFHSL_MX' + mx + '*lowpurity.root'
    os.system(command)
    command = 'rm '+directory_path+'CombineFHSL_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)

    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHhighpurity_VBFfiles):
        result = pool.apply_async(process_FHhighpurity_VBFfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VBF_cat34FHhighpurity.root '+directory_path+'VBF_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VBF_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity VBF
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHlowpurity_VBFfiles):
        result = pool.apply_async(process_FHlowpurity_VBFfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VBF_cat34FHlowpurity.root '+directory_path+'VBF_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VBF_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHhighpurity_VHfiles):
        result = pool.apply_async(process_FHhighpurity_VHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VH_cat34FHhighpurity.root '+directory_path+'VH_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VH_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity VH
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHlowpurity_VHfiles):
        result = pool.apply_async(process_FHlowpurity_VHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VH_cat34FHlowpurity.root '+directory_path+'VH_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VH_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHhighpurity_TTHfiles):
        result = pool.apply_async(process_FHhighpurity_TTHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_TTH_cat34FHhighpurity.root '+directory_path+'TTH_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'TTH_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity TTH
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHlowpurity_TTHfiles):
        result = pool.apply_async(process_FHlowpurity_TTHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_TTH_cat34FHlowpurity.root '+directory_path+'TTH_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'TTH_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHhighpurity_GGHfiles):
        result = pool.apply_async(process_FHhighpurity_GGHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_GGH_cat34FHhighpurity.root '+directory_path+'GGH_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'GGH_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity GGH
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(FHlowpurity_GGHfiles):
        result = pool.apply_async(process_FHlowpurity_GGHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_GGH_cat34FHlowpurity.root '+directory_path+'GGH_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'GGH_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)


    pool = multiprocessing.Pool(processes=10)
    results = []
    #highpurity signal
    for file in tqdm(SLhighpurity_sigfiles):
        result = pool.apply_async(process_SLhighpurity_sigfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_wwgg_cat34SLhighpurity.root '+directory_path+'CombineFHSL_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'CombineFHSL_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    #lowpurity signal
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLlowpurity_sigfiles):
        result = pool.apply_async(process_SLlowpurity_sigfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_wwgg_cat34SLlowpurity.root '+directory_path+'CombineFHSL_MX' + mx + '*lowpurity.root'
    os.system(command)
    command = 'rm '+directory_path+'CombineFHSL_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)

    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLhighpurity_VBFfiles):
        result = pool.apply_async(process_SLhighpurity_VBFfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VBF_cat34SLhighpurity.root '+directory_path+'VBF_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VBF_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity VBF
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLlowpurity_VBFfiles):
        result = pool.apply_async(process_SLlowpurity_VBFfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VBF_cat34SLlowpurity.root '+directory_path+'VBF_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VBF_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLhighpurity_VHfiles):
        result = pool.apply_async(process_SLhighpurity_VHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VH_cat34SLhighpurity.root '+directory_path+'VH_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VH_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity VH
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLlowpurity_VHfiles):
        result = pool.apply_async(process_SLlowpurity_VHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_VH_cat34SLlowpurity.root '+directory_path+'VH_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'VH_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLhighpurity_TTHfiles):
        result = pool.apply_async(process_SLhighpurity_TTHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_TTH_cat34SLhighpurity.root '+directory_path+'TTH_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'TTH_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity TTH
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLlowpurity_TTHfiles):
        result = pool.apply_async(process_SLlowpurity_TTHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_TTH_cat34SLlowpurity.root '+directory_path+'TTH_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'TTH_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLhighpurity_GGHfiles):
        result = pool.apply_async(process_SLhighpurity_GGHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_GGH_cat34SLhighpurity.root '+directory_path+'GGH_MX' + mx + '*highpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'GGH_MX'+mx+'*_merged_*highpurity.root'
    os.system(command)
    #lowpurity GGH
    pool = multiprocessing.Pool(processes=10)
    results = []
    for file in tqdm(SLlowpurity_GGHfiles):
        result = pool.apply_async(process_SLlowpurity_GGHfile, args=(file,))
        results.append(result)
    pool.close()
    pool.join()
    tree_names = [result.get() for result in tqdm(results)]
    command = 'hadd '+directory_path+'MX'+mx+'_MY'+my+'_'+year+'_GGH_cat34SLlowpurity.root '+directory_path+'GGH_MX' + mx + '*lowpurity.root'
    print(command)
    os.system(command)
    command = 'rm '+directory_path+'GGH_MX'+mx+'*_merged_*lowpurity.root'
    os.system(command)
    command = 'rm '+directory_path+'*parquet'
    os.system(command)
    boundary={str(mx):{"SLcut1":SLcut1,
                          "SLcut2":SLcut2,
                          "FHcut1":FHcut1,
                          "FHcut2":FHcut2,
                          "cat3_tagging_efficiency_highPNN":cat3_tagging_eff_SLhighpurity,
                          "cat3_tagging_efficiency_lowPNN":cat3_tagging_eff_SLlowpurity,
                          "cat4_tagging_efficiency_highPNN":cat4_tagging_eff_FHhighpurity,
                          "cat4_tagging_efficiency_lowPNN":cat4_tagging_eff_FHlowpurity,
                          "FH_FHhighpurity":FH_FHhighpurity,
                          "FH_FHlowpurity":FH_FHlowpurity,
                          "VBF_FHhighpurity":vbf_FHhighpurity,
                          "VBF_FHlowpurity":vbf_FHlowpurity,
                          "VH_FHhighpurity":vh_FHhighpurity,
                          "VH_FHlowpurity":vh_FHlowpurity,
                          "TTH_FHhighpurity":tth_FHhighpurity,
                          "TTH_FHlowpurity":tth_FHlowpurity,
                          "GGH_FHhighpurity":ggh_FHhighpurity,
                          "GGH_FHlowpurity":ggh_FHlowpurity,
                          "SL_SLhighpurity":SL_SLhighpurity,
                          "SL_SLlowpurity":SL_SLlowpurity,
                          "VBF_SLhighpurity":vbf_SLhighpurity,
                          "VBF_SLlowpurity":vbf_SLlowpurity,
                          "VH_SLhighpurity":vh_SLhighpurity,
                          "VH_SLlowpurity":vh_SLlowpurity,
                          "TTH_SLhighpurity":tth_SLhighpurity,
                          "TTH_SLlowpurity":tth_SLlowpurity,
                          "GGH_SLhighpurity":ggh_SLhighpurity,
                          "GGH_SLlowpurity":ggh_SLlowpurity,
                          "FHsamplehighpurity_sigeff":FHhighpurity_sigeff,
                          "FHsamplelowpurity_sigeff":FHlowpurity_sigeff,
                          "SLsamplehighpurity_sigeff":SLhighpurity_sigeff,
                          "SLsamplelowpurity_sigeff":SLlowpurity_sigeff,                          
                          "FHhighpurity_sidebandnum":FHhighpurity_sidebandnum,
                          "FHlowpurity_sidebandnum":FHlowpurity_sidebandnum,
                          "SLhighpurity_sidebandnum":SLhighpurity_sidebandnum,
                          "SLlowpurity_sidebandnum":SLlowpurity_sidebandnum,
                          "significance":optimizer.max['target'],
                          "significanceFH":best_FH_significance,
                          "significanceSL":best_SL_significance,
                          "vbfFHhighpurity_sigeff":vbfFHhighpurity_sigeff,
                          "vhFHhighpurity_sigeff":vhFHhighpurity_sigeff,
                          "tthFHhighpurity_sigeff":tthFHhighpurity_sigeff,
                          "gghFHhighpurity_sigeff":gghFHhighpurity_sigeff
                        }}
    with open(directory_path+"/boundaries.json", "w") as f:
        json.dump(boundary, f, indent=4)
