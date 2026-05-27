from matplotlib import pyplot as plt
import numpy as np
import os
import vector
vector.register_awkward()
import awkward as ak
import glob
import torch
import torch.nn as nn
import json
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
import pandas as pd
import mplhep as hep
plt.style.use(hep.style.CMS)

# ROOT imports 
import os, ROOT
import cmsstyle as CMS
import json
# python imports 
import matplotlib.pyplot as plt  # matplotlib library
import copy

# import mplhep as hep  # HEP (CMS) extensions/styling on top of mpl
from hist.intervals import ratio_uncertainty

# For constructing examples
import hist  # histogramming library
import numpy as np 
import uproot
import math
import sys
sys.path.append('/eos/user/z/zhenxuan/python_packages')
import mplhep_cus as hep
hep.set_style(hep.style.CMS)


from hist.intervals import ratio_uncertainty


def Get_SysUnc(hist, hist_up, hist_dn):

    BinTotal = hist.axes[0].size
    
    YSys_ErrH = []
    YSys_ErrL = []
    YSysNorm_ErrH = []
    YSysNorm_ErrL = []

    for iBin in range(1, BinTotal + 1):
        N = hist.values()[iBin - 1]

        dNp = hist_up.values()[iBin - 1] - N
        dNm = hist_dn.values()[iBin - 1] - N
        # print('dNp:', dNp)
        # print('dNm:', dNm)
        dplus = dNp if (dNp > dNm) else dNm
        if dplus < 0: dplus = -1.0 * dplus
        dminus = dNp if (dNp < dNm) else dNm
        if dminus > 0: dminus = -1.0 * dminus
        dminus = -1.0 * dminus

        YSys_ErrH.append(dplus)
        YSys_ErrL.append(dminus)

        if N > 0:
            errNormH = dplus / N
            errNormL = dminus / N
        else:
            errNormH = 0.
            errNormL = 0.
        YSysNorm_ErrH.append(errNormH)
        YSysNorm_ErrL.append(errNormL)


    return np.array(YSys_ErrH), np.array(YSys_ErrL), np.array(YSysNorm_ErrH), np.array(YSysNorm_ErrL)





def apply_sf_uncer_resolved(mc_bkg1, sf_uncer_dict, is_apply):

    mc_bkg1_sf = ak.copy(mc_bkg1)
    mc_bkg1_sfup = ak.copy(mc_bkg1)
    mc_bkg1_sfdown = ak.copy(mc_bkg1)
    if is_apply == 'False':
        return mc_bkg1_sf, mc_bkg1_sfup, mc_bkg1_sfdown
    condition1 = np.logical_and(mc_bkg1_sf.Diphoton_pt > sf_uncer_dict['Diphoton_pt']['value'][0][0], mc_bkg1_sf.Diphoton_pt <= sf_uncer_dict['Diphoton_pt']['value'][0][1])
    condition2 = np.logical_and(mc_bkg1_sf.Diphoton_pt > sf_uncer_dict['Diphoton_pt']['value'][1][0], mc_bkg1_sf.Diphoton_pt <= sf_uncer_dict['Diphoton_pt']['value'][1][1])
    mc_bkg1_sf = ak.where(condition1, ak.with_field(mc_bkg1_sf, mc_bkg1_sf['weight_central'] * sf_uncer_dict['Diphoton_pt']['sf'][0], 'weight_central'), mc_bkg1_sf)
    mc_bkg1_sf = ak.where(condition2, ak.with_field(mc_bkg1_sf, mc_bkg1_sf['weight_central'] * sf_uncer_dict['Diphoton_pt']['sf'][1], 'weight_central'), mc_bkg1_sf)

    mc_bkg1_sfup = ak.where(condition1, ak.with_field(mc_bkg1_sfup, mc_bkg1_sfup['weight_central'] * sf_uncer_dict['Diphoton_pt']['sfup'][0], 'weight_central'), mc_bkg1_sfup)
    mc_bkg1_sfup = ak.where(condition2, ak.with_field(mc_bkg1_sfup, mc_bkg1_sfup['weight_central'] * sf_uncer_dict['Diphoton_pt']['sfup'][1], 'weight_central'), mc_bkg1_sfup)

    mc_bkg1_sfdown = ak.where(condition1, ak.with_field(mc_bkg1_sfdown, mc_bkg1_sfdown['weight_central'] * sf_uncer_dict['Diphoton_pt']['sfdown'][0], 'weight_central'), mc_bkg1_sfdown)
    mc_bkg1_sfdown = ak.where(condition2, ak.with_field(mc_bkg1_sfdown, mc_bkg1_sfdown['weight_central'] * sf_uncer_dict['Diphoton_pt']['sfdown'][1], 'weight_central'), mc_bkg1_sfdown)

    # print('sfdown sum:', np.sum(mc_bkg1_sfdown['weight_central']))
    # print('sfup sum:', np.sum(mc_bkg1_sfup['weight_central']))
    # print('sf sum:', np.sum(mc_bkg1_sf['weight_central']))

    return mc_bkg1_sf, mc_bkg1_sfup, mc_bkg1_sfdown

def run_plot_mc_bkg_sig(data,mc_bkg1, mc_bkg2, mc_sig, vars, x_label, bins, vars_range, sig_scale, mc_bkg_scale, is_log, is_with_syst, output_path, flag_trainingsample,mx,my):
    
    data_copy = ak.copy(data)
    mc_bkg1_copy = ak.copy(mc_bkg1)
    mc_bkg2_copy = ak.copy(mc_bkg2)
    mc_sig_copy = ak.copy(mc_sig)
    # read data by awkward with parquet
    # if vars == 'score':
    #     ''' add  a transformation for score'''

    #     data_copy[vars] = tran_score(data_copy[vars])
    #     mc_bkg1_copy[vars] = tran_score(mc_bkg1_copy[vars])
    #     mc_bkg2_copy[vars] = tran_score(mc_bkg2_copy[vars])
    #     mc_sig_copy[vars] = tran_score(mc_sig_copy[vars])
            
        
    def filter(data):
        return data[((data['Diphoton_mass']<115) | (data['Diphoton_mass']>135))]
    data_copy = filter(data_copy)
    mc_bkg1_copy = filter(mc_bkg1_copy)
    mc_bkg2_copy = filter(mc_bkg2_copy)

    
    
    if is_with_syst == 'True':
        is_apply = 'True'
    else:
        is_apply = 'False'
    if flag_trainingsample == 'resolved':
        sf_uncer_dict = {
        # 'Diphoton_pt': {
        #     'value':[[0,100],[100,30000]],
        #     'sf': [0.9818297891980994,0.9818297891980994],
        #     'sfup': [1.033510226620896, 1.033510226620896],
        #     'sfdown': [0.9321467649482642, 0.9321467649482642]
        #         }  
        #     }
        'Diphoton_pt': {
            'value':[[0,100],[100,30000]],
            'sf': [1,1],
            'sfup': [1, 1],
            'sfdown': [1, 1]
                }  
            }
        mc_bkg1_sf, mc_bkg1_sfup, mc_bkg1_sfdown = apply_sf_uncer_resolved(mc_bkg1_copy, sf_uncer_dict, is_apply=is_apply)
    

    
    # mc_sig_copy['weight_central'] = mc_sig_copy['weight_central']* sig_scale
    sig_scale = (ak.sum(mc_bkg1_copy['weight_central'])+ak.sum(mc_bkg2_copy['weight_central']))/ak.sum(mc_sig_copy['weight_central'])
    mc_sig_copy['weight_central'] = mc_sig_copy['weight_central'] * sig_scale/100




    data_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(data_copy[vars]), weight=ak.to_numpy(data_copy['weight_central']))
    mc_sig_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_sig_copy[vars]), weight=ak.to_numpy(mc_sig_copy['weight_central']))
    mc_bkg1_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg1_sf[vars]), weight=ak.to_numpy(mc_bkg1_sf['weight_central'])*mc_bkg_scale)
    mc_bkg2_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg2_copy[vars]), weight=ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)
    print("total mc ",str(ak.sum(ak.to_numpy(mc_bkg1_sf['weight_central'])*mc_bkg_scale)))
    print("total mc ",str(ak.sum(ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)))

    print("total data ",str(ak.sum(ak.to_numpy(data_copy['weight_central']))))
    mc_bkg_tot = mc_bkg1_hist + mc_bkg2_hist


    mc_bkg1_hist_up = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg1_sfup[vars]), weight=ak.to_numpy(mc_bkg1_sfup['weight_central'])*mc_bkg_scale)
    mc_bkg1_hist_down = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg1_sfdown[vars]), weight=ak.to_numpy(mc_bkg1_sfdown['weight_central'])*mc_bkg_scale)
    mc_bkg2_hist_up = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg2_copy[vars]), weight=ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)
    mc_bkg2_hist_down = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg2_copy[vars]), weight=ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)

    mc_bkg_tot_up = mc_bkg1_hist_up + mc_bkg2_hist_up
    mc_bkg_tot_down = mc_bkg1_hist_down + mc_bkg2_hist_down

    # print("mc_bkg1_sfdown.values()", mc_bkg_tot_down.values())
    # print("mc_bkg1_sfup.values()", mc_bkg_tot_up.values())
    # print("mc_bkg1_sf.values()", mc_bkg_tot.values())
    
    YSys_ErrH, YSys_ErrL, YSysNorm_ErrH, YSysNorm_ErrL = Get_SysUnc(mc_bkg_tot, mc_bkg_tot_up, mc_bkg_tot_down)


    # Styling
    hep.style.use("CMS")
    fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.1), sharex=True)
    # set fig size
    # fig.set_size_inches(8, 6)
    hep.cms.label("Preliminary", com = 13, lumi = 138, data = True, loc=0, ax=ax);
    # set event unit as per bin width
    ax.set_ylabel(f"Events")
    # set ax to log scale
    if is_log == 'True':
        ax.set_yscale('log')
    rax.set_xlabel(x_label)
    # ax.set_ylim(0.1, np.maximum(data_hist.values(), mc_bkg_tot.values())*1.2)

    # Main plot
    hep.histplot(data_hist, ax=ax, histtype='errorbar', color='k', capsize=4,  label="Data in $m_{\gamma \gamma}$ sideband")
    hep.histplot([mc_bkg1_hist, mc_bkg2_hist], ax=ax, stack=True, histtype='fill', label=[r"$\gamma \gamma + $jets", r"$0/1\gamma + $jets"])
    hep.histplot(mc_sig_hist,ax=ax,histtype='step',color='r',label = fr"$X_{{{mx}}} \to \mathrm{{Y_{{{my}}}H}}$" + "\n" + fr"$(\sigma \times br = 1~\mathrm{{fb}},~\mathrm{{scaled}}\times 10^8)$")
    # Error band
    errps = {'hatch':'////', 'facecolor':'none', 'lw': 0, 'edgecolor': 'k', 'alpha': 0.5}
    hep.histplot(sum([mc_bkg1_hist, mc_bkg2_hist]), histtype='band', ax=ax, **errps, label="MC stat. unc.")

    # Ratio panel
    # print('data_hist.values()', data_hist.values())
    # print('mc_bkg_tot.values()', mc_bkg_tot.values())
    # print('data_hist.values()/mc_bkg_tot.values()', data_hist.values()/mc_bkg_tot.values())
    # mc_bkg_tot < 0 to 0
    mc_bkg_tot.values()[mc_bkg_tot.values() < 0] = 0
        
    hep.histplot(data_hist.values()/mc_bkg_tot.values(), mc_bkg_tot.axes[0].edges, yerr=np.sqrt(data_hist.values())/mc_bkg_tot.values(),
        ax=rax, histtype='errorbar', color='k', capsize=4, label="Data")
    # Error band

    yerr = ratio_uncertainty(data_hist.values(), mc_bkg_tot.values())
    # fill nan to 0 for yerr
    yerr = np.nan_to_num(yerr, nan=0.0)
    rax.stairs(1+yerr[1], edges=mc_bkg_tot.axes[0].edges, baseline=1-yerr[0], **errps, label="MC stat. unc.")

    yerr_sys_up = YSysNorm_ErrH
    yerr_sys_down = YSysNorm_ErrL

    if is_with_syst == 'True':
        yerr_tot_up = np.sqrt(yerr_sys_up**2 + yerr[1]**2)
        yerr_tot_down = np.sqrt(yerr_sys_down**2 + yerr[0]**2)
        # print('yerr[1]:', yerr[1])
        # print('yerr_sys_up:', yerr_sys_up)
        # print('yerr_tot_up:', yerr_tot_up)
        # print('yerr[0]:', yerr[0])
        # print('yerr_sys_down:', yerr_sys_down)
        # print('yerr_tot_down:', yerr_tot_down)
        errps_tot = {'hatch':'////', 'facecolor':'none', 'lw': 0, 'edgecolor': 'r', 'alpha': 0.5}
        rax.stairs(1+yerr_tot_up, edges=mc_bkg_tot.axes[0].edges, baseline=1-yerr_tot_down, **errps_tot, label="Total uncertainty")





    # Final styling
    rax.axhline(1, ls='--', color='k')
    
    ax.set_xlabel("")
    ax.set_xlim(vars_range[0], vars_range[1])
    rax.set_ylim(0.5, 1.5)    
    if not is_log:
    # 直接比较两个数组的最大值
    
        max_value = max(np.max(data_hist.values()), np.max(mc_bkg_tot.values())) * 10000
        ax.set_ylim(0.001, max_value)
    else:
        max_value = max(np.max(data_hist.values()), np.max(mc_bkg_tot.values())) 
        ax.set_ylim(0., max_value*1.2)
    rax.set_ylabel("Data / MC")
    # 创建图例
    if is_with_syst == 'True':
        rax.legend(labels=["Stat. uncertainty", "Stat. $\oplus$ Syst. "], loc='upper left', fontsize=10)
    else:
        legend = ax.legend(fontsize=15, loc='upper right');
        for text in legend.get_texts():
            text.set_usetex(True)  # 只为图例文本启用 LaTeX 渲染
        rax.legend(labels=["MC stat. unc."], loc='upper left', fontsize=15)
    # rax.legend(labels=["Stat. uncertainty", "Total uncertainty"], loc='upper left', fontsize=8)

    # save figure
    print(f'saving figure to {output_path + "PNN_" + vars + ".png"}')
    fig.savefig(output_path + 'PNN_' + vars + '.pdf', bbox_inches='tight')
    fig.savefig(output_path + 'PNN_' + vars + '.png', bbox_inches='tight')
    del data, mc_bkg1, mc_bkg2 ,mc_sig, data_copy, mc_bkg1_copy, mc_bkg2_copy,mc_sig_copy, data_hist, mc_sig_hist, mc_bkg1_hist, mc_bkg2_hist, mc_bkg_tot, mc_bkg1_hist_up, mc_bkg1_hist_down, mc_bkg2_hist_up, mc_bkg2_hist_down, mc_bkg_tot_up, mc_bkg_tot_down, rax, ax, fig
    return None
  
  
  
def run_plot_mc_bkg_sig_PNN(data,mc_bkg1, mc_bkg2, mc_sig, vars, x_label, bins, vars_range, sig_scale, mc_bkg_scale, is_log, is_with_syst, output_path, flag_trainingsample,mx,my):
    
    data_copy = ak.copy(data)
    mc_bkg1_copy = ak.copy(mc_bkg1)
    mc_bkg2_copy = ak.copy(mc_bkg2)
    mc_sig_copy = ak.copy(mc_sig)
    # read data by awkward with parquet
    # if vars == 'score':
    #     ''' add  a transformation for score'''

    #     data_copy[vars] = tran_score(data_copy[vars])
    #     mc_bkg1_copy[vars] = tran_score(mc_bkg1_copy[vars])
    #     mc_bkg2_copy[vars] = tran_score(mc_bkg2_copy[vars])
    #     mc_sig_copy[vars] = tran_score(mc_sig_copy[vars])
            
        
    def filter(data):
        return data[((data['Diphoton_mass']<115) | (data['Diphoton_mass']>135))]
    data_copy = filter(data_copy)
    mc_bkg1_copy = filter(mc_bkg1_copy)
    mc_bkg2_copy = filter(mc_bkg2_copy)

    
    
    if is_with_syst == 'True':
        is_apply = 'True'
    else:
        is_apply = 'False'
    if flag_trainingsample == 'resolved':
        sf_uncer_dict = {
        'Diphoton_pt': {
            'value':[[0,100],[100,30000]],
            'sf': [0.9818297891980994,0.9818297891980994],
            'sfup': [1.033510226620896, 1.033510226620896],
            'sfdown': [0.9321467649482642, 0.9321467649482642]
                }  
            }
        mc_bkg1_sf, mc_bkg1_sfup, mc_bkg1_sfdown = apply_sf_uncer_resolved(mc_bkg1_copy, sf_uncer_dict, is_apply=is_apply)
    

    
    # mc_sig_copy['weight_central'] = mc_sig_copy['weight_central']* sig_scale
    sig_scale = (ak.sum(mc_bkg1_copy['weight_central'])+ak.sum(mc_bkg2_copy['weight_central']))/ak.sum(mc_sig_copy['weight_central'])
    mc_sig_copy['weight_central'] = mc_sig_copy['weight_central'] * sig_scale/100




    data_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(data_copy[vars]), weight=ak.to_numpy(data_copy['weight_central']))
    mc_sig_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_sig_copy[vars]), weight=ak.to_numpy(mc_sig_copy['weight_central']))
    mc_bkg1_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg1_sf[vars]), weight=ak.to_numpy(mc_bkg1_sf['weight_central'])*mc_bkg_scale)
    mc_bkg2_hist = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg2_copy[vars]), weight=ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)
    print("total mc ",str(ak.sum(ak.to_numpy(mc_bkg1_sf['weight_central'])*mc_bkg_scale)))
    print("total mc ",str(ak.sum(ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)))

    print("total data ",str(ak.sum(ak.to_numpy(data_copy['weight_central']))))
    mc_bkg_tot = mc_bkg1_hist + mc_bkg2_hist


    mc_bkg1_hist_up = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg1_sfup[vars]), weight=ak.to_numpy(mc_bkg1_sfup['weight_central'])*mc_bkg_scale)
    mc_bkg1_hist_down = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg1_sfdown[vars]), weight=ak.to_numpy(mc_bkg1_sfdown['weight_central'])*mc_bkg_scale)
    mc_bkg2_hist_up = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg2_copy[vars]), weight=ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)
    mc_bkg2_hist_down = hist.Hist.new.Reg(bins,vars_range[0],vars_range[1]).Double().fill(ak.to_numpy(mc_bkg2_copy[vars]), weight=ak.to_numpy(mc_bkg2_copy['weight_central'])*mc_bkg_scale)

    mc_bkg_tot_up = mc_bkg1_hist_up + mc_bkg2_hist_up
    mc_bkg_tot_down = mc_bkg1_hist_down + mc_bkg2_hist_down

    # print("mc_bkg1_sfdown.values()", mc_bkg_tot_down.values())
    # print("mc_bkg1_sfup.values()", mc_bkg_tot_up.values())
    # print("mc_bkg1_sf.values()", mc_bkg_tot.values())
    
    YSys_ErrH, YSys_ErrL, YSysNorm_ErrH, YSysNorm_ErrL = Get_SysUnc(mc_bkg_tot, mc_bkg_tot_up, mc_bkg_tot_down)


    # Styling
    hep.style.use("CMS")
    fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.1), sharex=True)
    # set fig size
    # fig.set_size_inches(8, 6)
    hep.cms.label("Preliminary", com = 13, lumi = 138, data = True, loc=0, ax=ax);
    # set event unit as per bin width
    ax.set_ylabel(f"Events")
    # set ax to log scale
    if is_log == 'True':
        ax.set_yscale('log')
    rax.set_xlabel(x_label)
    # ax.set_ylim(0.1, np.maximum(data_hist.values(), mc_bkg_tot.values())*1.2)

    # Main plot
    hep.histplot(data_hist, ax=ax, histtype='errorbar', color='k', capsize=4,  label="Data")
    hep.histplot([mc_bkg1_hist, mc_bkg2_hist], ax=ax, stack=True, histtype='fill', label=[r"$\gamma \gamma + $jets", r"$0/1\gamma + $jets"])
    hep.histplot(mc_sig_hist,ax=ax,histtype='step',color='r',label = fr"$X_{{{mx}}} \to \mathrm{{Y_{{{my}}}H}}$" + "\n" + fr"$(\sigma \times br = 1~\mathrm{{fb}},~\mathrm{{scaled}}\times 10^8)$")
    # Error band
    errps = {'hatch':'////', 'facecolor':'none', 'lw': 0, 'edgecolor': 'k', 'alpha': 0.5}
    hep.histplot(sum([mc_bkg1_hist, mc_bkg2_hist]), histtype='band', ax=ax, **errps, label="MC stat. unc.")
    ax.set_ylim(1.,3000000)
    # Ratio panel
    # print('data_hist.values()', data_hist.values())
    # print('mc_bkg_tot.values()', mc_bkg_tot.values())
    # print('data_hist.values()/mc_bkg_tot.values()', data_hist.values()/mc_bkg_tot.values())
    # mc_bkg_tot < 0 to 0
    mc_bkg_tot.values()[mc_bkg_tot.values() < 0] = 0
        
    hep.histplot(data_hist.values()/mc_bkg_tot.values(), mc_bkg_tot.axes[0].edges, yerr=np.sqrt(data_hist.values())/mc_bkg_tot.values(),
        ax=rax, histtype='errorbar', color='k', capsize=4, label="Data")
    # Error band

    yerr = ratio_uncertainty(data_hist.values(), mc_bkg_tot.values())
    # fill nan to 0 for yerr
    yerr = np.nan_to_num(yerr, nan=0.0)
    rax.stairs(1+yerr[1], edges=mc_bkg_tot.axes[0].edges, baseline=1-yerr[0], **errps, label="MC stat. unc.")

    yerr_sys_up = YSysNorm_ErrH
    yerr_sys_down = YSysNorm_ErrL
    if is_with_syst == 'True':
        yerr_tot_up = np.sqrt(yerr_sys_up**2 + yerr[1]**2)
        print("yerr_sys_up",yerr_sys_up**2)
        print("yerr[1]",yerr[1]**2)        
        yerr_tot_down = np.sqrt(yerr_sys_down**2 + yerr[0]**2)
        errps_tot = {'hatch':'////', 'facecolor':'none', 'lw': 0, 'edgecolor': 'r', 'alpha': 0.5}
        rax.stairs(1+yerr_tot_up, edges=mc_bkg_tot.axes[0].edges, baseline=1-yerr_tot_down, **errps_tot, label="Total uncertainty")
        mc_vals = mc_bkg_tot.values()
        edges   = mc_bkg_tot.axes[0].edges
        yerr_tot_up   = np.sqrt(yerr_sys_up**2   + yerr[1]**2) * mc_vals
        yerr_tot_down = np.sqrt(yerr_sys_down**2 + yerr[0]**2) * mc_vals
        errps_tot = {'hatch':'////', 'facecolor':'none', 'lw':0,
                    'edgecolor':'r', 'alpha':0.5}
        ax.stairs(mc_vals + yerr_tot_up, edges=edges,
                baseline=mc_vals - yerr_tot_down,
                **errps_tot, label="Total uncertainty")
          
    # Final styling
    rax.axhline(1, ls='--', color='k')
    rax.set_ylim(0.5, 1.5)
    ax.set_xlabel("")
    ax.set_xlim(vars_range[0], vars_range[1])
    # 直接比较两个数组的最大值
    max_value = max(np.max(data_hist.values()), np.max(mc_bkg_tot.values())) * 1000
    # ax.set_ylim(0.001, max_value)

    rax.set_ylabel("Data / MC")
    if is_with_syst == 'True':
        legend = ax.legend(fontsize=20, loc='upper right');
        for text in legend.get_texts():
            text.set_usetex(True) 
        rax.legend(labels=["Stat. uncertainty", "Stat. $\oplus$ Syst. "], loc='upper left', fontsize=15)

    else:
        legend = ax.legend(fontsize=20, loc='upper right');
        for text in legend.get_texts():
            text.set_usetex(True)  # 只为图例文本启用 LaTeX 渲染
        rax.legend(labels=["MC stat. unc."], loc='upper left', fontsize=20)


    # save figure
    fig.savefig(output_path + 'PNN_MX' + mx + "_MY" +my + '.pdf', bbox_inches='tight')
    fig.savefig(output_path + 'PNN_MX' + mx + "_MY" +my + '.png', bbox_inches='tight')
    del data, mc_bkg1, mc_bkg2 ,mc_sig, data_copy, mc_bkg1_copy, mc_bkg2_copy,mc_sig_copy, data_hist, mc_sig_hist, mc_bkg1_hist, mc_bkg2_hist, mc_bkg_tot, mc_bkg1_hist_up, mc_bkg1_hist_down, mc_bkg2_hist_up, mc_bkg2_hist_down, mc_bkg_tot_up, mc_bkg_tot_down, rax, ax, fig
    return None
  
class MultiClassDNN_model(nn.Module):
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
        input_features = ['mx','my','Diphoton_ptom','Diphoton_eta', 'Diphoton_phi','Diphoton_minID_modified','Diphoton_maxID_modified', 'LeadPhoton_ptom','SubleadPhoton_ptom',"LeadPhoton_eta", "LeadPhoton_phi","SubleadPhoton_eta","SubleadPhoton_phi",'Diphoton_dR','Diphoton_dEta','jet_1_2_pt','jet_1_2_mass','jet_1_2_dR','jet_1_pt','jet_2_pt','jet_1_mass','jet_2_mass','photon1_jet1_dR','photon1_jet2_dR','photon1_jet1_2_dR','Diphoton_jet1_2_dR','Diphoton_jet1_dR','Diphoton_jet2_dR','photon2_jet1_dR','photon2_jet2_dR','photon2_jet1_2_dR','Diphoton_jet_1_2_dEta','Diphoton_jet_1_dEta','Diphoton_jet_2_dEta','Diphoton_jet_1_2_dPhi','Diphoton_jet_1_dPhi','Diphoton_jet_2_dPhi', 'PuppiMET_pt','PuppiMET_sumEt', 'nGoodAK4jets','nGoodisoleptons', 'nGoodAK8jets','muon_iso_pt','electron_iso_pt','muon_iso_mass','electron_iso_mass','jet_1_eta','jet_2_eta','leading_bscore','subleading_bscore','sum_two_max_bscores','electrons_all_2_pt','electrons_all_2_eta','electrons_all_2_phi','electrons_all_2_mass','muons_all_2_pt','muons_all_2_eta','muons_all_2_phi','muons_all_2_mass']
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

    def get_FH_sig_training_samples(self, files_list):
        # each mx only take 10000 events
        all_events = []
        for i in range(len(files_list)):
            events = ak.from_parquet(files_list[i])
            # '/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/HHFH18lowmass/GluGluToRadionToHHTo2G2WTo2G4Q_M-1000_2018/merged_nominal.parquet'
            mx = files_list[i].split('MX-')[1].split('_')[0]
            my = files_list[i].split('MY-')[1].split('_')[0]
            events['mx'] = int(mx)
            events['my'] = int(my)
            events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
            events['target']  = 2
            events = events[np.random.randint(0, len(events), 10000)]
            events = self.add_input_features(events)
            events['type'] = 'FH_sig'
            all_events.append(ak.copy(events))
        return ak.concatenate(all_events)
    def get_SL_sig_training_samples(self, files_list):
        # each mx only take 10000 events
        all_events = []
        for i in range(len(files_list)):
            events = ak.from_parquet(files_list[i])
            # '/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/HHFH18lowmass/GluGluToRadionToHHTo2G2WTo2G4Q_M-1000_2018/merged_nominal.parquet'
            mx = files_list[i].split('MX-')[1].split('_')[0]
            my = files_list[i].split('MY-')[1].split('_')[0]
            events['mx'] = int(mx)
            events['my'] = int(my)
            events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
            events['target']  = 3
            events = events[np.random.randint(0, len(events), 10000)]
            events = self.add_input_features(events)
            events['type'] = 'SL_sig'
            all_events.append(ak.copy(events))
        return ak.concatenate(all_events)
    
    def get_FH_singleH_bkg_training_samples(self, events, mx, my):
        events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 4
        events['type'] = 'FH_singleH_bkg'
        # copy the samples for training
        all_events = []
        for i in range(len(mx)):
            for j in range(len(my)):
                if mx[i] -100 > my[j]:
                    events['mx'] = mx[i]
                    events['my'] = my[j]
                    all_events.append(ak.copy(events))
        all_events = ak.concatenate(all_events)
        all_events = self.add_input_features(all_events)
        return all_events
    
    
    def get_SL_singleH_bkg_training_samples(self, events, mx, my):
        events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 5
        events['type'] = 'SL_singleH_bkg'
        # copy the samples for training
        all_events = []
        for i in range(len(mx)):
            for j in range(len(my)):
                if mx[i] -100 > my[j]:
                    events['mx'] = mx[i]
                    events['my'] = my[j]
                    all_events.append(ak.copy(events))
        all_events = ak.concatenate(all_events)
        all_events = self.add_input_features(all_events)
        return all_events
    
    def get_FH_dd_bkg_training_samples(self, events, mx, my):
        events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 0
        events['type'] = 'FH_dd_bkg'
        # copy the samples for training
        all_events = []
        for i in range(len(mx)):
            for j in range(len(my)):
                if mx[i] -100 > my[j]:
                    events['mx'] = mx[i]
                    events['my'] = my[j]
                    events = events[np.random.randint(0, len(events), 10000)]
                    all_events.append(ak.copy(events))
        all_events = ak.concatenate(all_events)
        all_events = self.add_input_features(all_events)
        return all_events
    def get_FH_pp_bkg_training_samples(self, events, mx, my):
        events = events[(events['category'] == 4) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 0
        events['type'] = 'FH_pp_bkg'
        # random pick 10% of the samples    
        events = events[np.random.randint(0, len(events), int(len(events)/10))]
        # copy the samples for training
        all_events = []
        for i in range(len(mx)):
            for j in range(len(my)):
                if mx[i] -100 > my[j]:
                    events['mx'] = mx[i]
                    events['my'] = my[j]
                    events = events[np.random.randint(0, len(events), 10000)]
                    all_events.append(ak.copy(events))        
        all_events = ak.concatenate(all_events)
        all_events = self.add_input_features(all_events)
        return all_events
    def get_SL_dd_bkg_training_samples(self, events, mx, my):
        events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 1
        events['type'] = 'SL_dd_bkg'
        # copy the samples for training
        all_events = []
        for i in range(len(mx)):
            for j in range(len(my)):
                if mx[i] -100 > my[j]:
                    events['mx'] = mx[i]
                    events['my'] = my[j]
                    events = events[np.random.randint(0, len(events), 10000)]
                    all_events.append(ak.copy(events))        
        all_events = ak.concatenate(all_events)
        all_events = self.add_input_features(all_events)
        return all_events
    def get_SL_pp_bkg_training_samples(self, events, mx, my):
        events = events[(events['category'] == 3) & (events['Diphoton_minID_modified'] >-0.7) ]
        events['target']  = 1
        events['type'] = 'SL_pp_bkg'
        # copy the samples for training
        all_events = []
        for i in range(len(mx)):
            for j in range(len(my)):
                if mx[i] -100 > my[j]:
                    events['mx'] = mx[i]
                    events['my'] = my[j]
                    events = events[np.random.randint(0, len(events), 10000)]
                    all_events.append(ak.copy(events))        
        all_events = ak.concatenate(all_events)
        all_events = self.add_input_features(all_events)
        return all_events
        
    def get_data_training_samples(self, events):
        events = events[((events['category'] == 3) | (events['category'] == 4)) & ((events['Diphoton_minID_modified'] >-0.7)) ]
        events['target']  = -999
        events['type'] = 'data'
        events = self.add_input_features(events)
        return events
    
    def reweight_nD_SL(self, events_data, events_bkg_pp, events_bkg_dd, weight_data, weight_bkg_pp, weight_bkg_dd, var_name_list, bins_list):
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
            hist_data, bins = np.histogram(data_array_sideband, bins=8, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_data_sideband))
            hist_dd, bins = np.histogram(bkg_array_dd_sideband, bins=8, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_dd_sideband))
            hist_pp, bins = np.histogram(bkg_array_pp_sideband, bins=8, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_pp_sideband))
            for i in range(len(bins)-1):
                # 每一个sideband bin计算reweighting factor
                if hist_pp[i] == 0:
                    continue
                reweight_factor = (hist_data[i]-hist_dd[i])/hist_pp[i]
                # 对signal region和sidebandregion的同一个bin里面的pp的weight进行reweighting
                weight_bkg_pp[(bkg_array_pp>bins[i]) & (bkg_array_pp<bins[i+1])] *= reweight_factor                
        return weight_bkg_pp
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
            hist_data, bins = np.histogram(data_array_sideband, bins=10, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_data_sideband))
            hist_dd, bins = np.histogram(bkg_array_dd_sideband, bins=10, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_dd_sideband))
            hist_pp, bins = np.histogram(bkg_array_pp_sideband, bins=10, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_pp_sideband))
            for i in range(len(bins)-1):
                # 每一个sideband bin计算reweighting factor
                if hist_pp[i] == 0:
                    continue
                reweight_factor = (hist_data[i]-hist_dd[i])/hist_pp[i]
                # 对signal region和sidebandregion的同一个bin里面的pp的weight进行reweighting
                weight_bkg_pp[(bkg_array_pp>bins[i]) & (bkg_array_pp<bins[i+1])] *= reweight_factor                
        return weight_bkg_pp   

    def add_pnn_score(self, events,mx,my, model_path, scaler_path ):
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
        with open(scaler_path, 'r') as f:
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


model_path = '/eos/user/s/shsong/PNN/resolved_FHSL/result/DNN_epoch20_corrgloParT/best_model.pth'
scaler_path = '/eos/user/s/shsong/PNN/resolved_FHSL/result/DNN_epoch20_corrgloParT/scaler_params.json'


Xmass = 1000
Ymass = 250
run2_pp_cat3_path = ['/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016pre_cat3_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016post_cat3_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2017_cat3_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2018_cat3_kinematic_reweighted.parquet']
run2_pp_cat3_path_highmY = ['/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016pre_cat3_highmY_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016post_cat3_highmY_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2017_cat3_highmY_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2018_cat3_highmY_kinematic_reweighted.parquet']
run2_dd_cat3_path = ['/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016pre_cat3_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016post_cat3_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2017_cat3_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2018_cat3_reweighted.parquet']
run2_dd_cat3_path_highmY = ['/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016pre_cat3_highmY_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016post_cat3_highmY_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2017_cat3_highmY_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2018_cat3_highmY_reweighted.parquet']
run2_pp_cat4_path = ['/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016pre_cat4_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016post_cat4_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2017_cat4_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2018_cat4_kinematic_reweighted.parquet']
run2_pp_cat4_path_highmY = ['/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016pre_cat4_highmY_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016post_cat4_highmY_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2017_cat4_highmY_kinematic_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2018_cat4_highmY_kinematic_reweighted.parquet']
run2_dd_cat4_path = ['/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016pre_cat4_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016post_cat4_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2017_cat4_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2018_cat4_reweighted.parquet']
run2_dd_cat4_path_highmY = ['/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016pre_cat4_highmY_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016post_cat4_highmY_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2017_cat4_highmY_reweighted.parquet', '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2018_cat4_highmY_reweighted.parquet']
run2_data_path = ['/eos/user/s/shsong/HiggsDNA/UL16predata/merged_nominal.parquet', '/eos/user/s/shsong/HiggsDNA/UL16postdata/merged_nominal.parquet', '/eos/user/s/shsong/HiggsDNA/UL17data/merged_nominal.parquet', '/eos/user/s/shsong/HiggsDNA/UL18data/merged_nominal.parquet']
run2_data_path_highmY = ['/eos/user/s/shsong/HiggsDNA/UL16predata_highmY/merged_nominal.parquet', '/eos/user/s/shsong/HiggsDNA/UL16postdata_highmY/merged_nominal.parquet', '/eos/user/s/shsong/HiggsDNA/UL17data_highmY/merged_nominal.parquet', '/eos/user/s/shsong/HiggsDNA/UL18data_highmY/merged_nominal.parquet']
# define the the data filter to do the category selection ( cat3 and cat4 ) and the minID filter
def data_filter(data_path):
    data = ak.from_parquet(data_path)
    data = data[(data['category'] == 3) | (data['category'] == 4) ]
    data = data[data['Diphoton_minID_modified'] > -0.7]
    data = data[ (data['Diphoton_mass'] > 135) | (data['Diphoton_mass'] < 115) ]
    return data

def bkg_filter(events):
    events = events[(events['Diphoton_mass'] > 135) | (events['Diphoton_mass'] < 115) ]
    return events
all_data=[]
if Ymass == 250:
    for i in range(4):
        events_data = data_filter(run2_data_path[i])
        all_data.append(ak.copy(events_data))
        del events_data
    events_all_data = ak.concatenate(all_data)
    events_all_data = preprocessor.add_pnn_score(events_all_data, Xmass,Ymass, model_path, scaler_path)

    for i in range(4):
        events_FH_dd_bkg = ak.from_parquet(run2_dd_cat4_path[i])
        events_FH_pp_bkg = ak.from_parquet(run2_pp_cat4_path[i])
        events_SL_dd_bkg = ak.from_parquet(run2_dd_cat3_path[i])
        events_SL_pp_bkg = ak.from_parquet(run2_pp_cat3_path[i])
        events_FH_dd_bkg = bkg_filter(events_FH_dd_bkg)
        events_FH_pp_bkg = bkg_filter(events_FH_pp_bkg)
        events_SL_dd_bkg = bkg_filter(events_SL_dd_bkg)
        events_SL_pp_bkg = bkg_filter(events_SL_pp_bkg)
        
        events_bkg_pp = ak.concatenate([events_FH_pp_bkg, events_SL_pp_bkg])
        events_bkg_dd = ak.concatenate([events_FH_dd_bkg, events_SL_dd_bkg])
        events_data = data_filter(run2_data_path[i])
        weight_data = np.array(events_data['weight_central'])
        weight_bkg_pp = np.array(events_bkg_pp['weight_central'])
        weight_bkg_dd = np.array(events_bkg_dd['weight_central'])
        events_data_cat3 = events_data[events_data['category'] == 3]
        events_data_cat4 = events_data[events_data['category'] == 4]
        if i == 0:
            df_all_bkg_pp = preprocessor.add_pnn_score(events_bkg_pp, Xmass, Ymass, model_path, scaler_path)
            df_all_bkg_dd = preprocessor.add_pnn_score(events_bkg_dd, Xmass, Ymass, model_path, scaler_path)
        else:
            df_all_bkg_pp = pd.concat([df_all_bkg_pp, preprocessor.add_pnn_score(events_bkg_pp, Xmass, Ymass, model_path, scaler_path)])
            df_all_bkg_dd = pd.concat([df_all_bkg_dd, preprocessor.add_pnn_score(events_bkg_dd, Xmass, Ymass, model_path, scaler_path)])
    # save all bkg to the parquet file
    df_all_bkg_pp.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_pp.parquet')
    df_all_bkg_dd.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_dd.parquet')
    events_all_data.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_data.parquet')
elif Ymass > 250:
    for i in range(4):
        events_data = data_filter(run2_data_path_highmY[i])
        all_data.append(ak.copy(events_data))
        del events_data
    events_all_data = ak.concatenate(all_data)
    events_all_data = preprocessor.add_pnn_score(events_all_data, Xmass,Ymass, model_path, scaler_path)

    for i in range(4):
        events_FH_dd_bkg = ak.from_parquet(run2_dd_cat4_path_highmY[i])
        events_FH_pp_bkg = ak.from_parquet(run2_pp_cat4_path_highmY[i])
        events_SL_dd_bkg = ak.from_parquet(run2_dd_cat3_path_highmY[i])
        events_SL_pp_bkg = ak.from_parquet(run2_pp_cat3_path_highmY[i])
        events_FH_dd_bkg = bkg_filter(events_FH_dd_bkg)
        events_FH_pp_bkg = bkg_filter(events_FH_pp_bkg)
        events_SL_dd_bkg = bkg_filter(events_SL_dd_bkg)
        events_SL_pp_bkg = bkg_filter(events_SL_pp_bkg)
        
        events_bkg_pp = ak.concatenate([events_FH_pp_bkg, events_SL_pp_bkg])
        events_bkg_dd = ak.concatenate([events_FH_dd_bkg, events_SL_dd_bkg])
        events_data = data_filter(run2_data_path_highmY[i])
        weight_data = np.array(events_data['weight_central'])
        weight_bkg_pp = np.array(events_bkg_pp['weight_central'])
        weight_bkg_dd = np.array(events_bkg_dd['weight_central'])
        events_data_cat3 = events_data[events_data['category'] == 3]
        events_data_cat4 = events_data[events_data['category'] == 4]
        if i == 0:
            df_all_bkg_pp = preprocessor.add_pnn_score(events_bkg_pp, Xmass, Ymass, model_path, scaler_path)
            df_all_bkg_dd = preprocessor.add_pnn_score(events_bkg_dd, Xmass, Ymass, model_path, scaler_path)
        else:
            df_all_bkg_pp = pd.concat([df_all_bkg_pp, preprocessor.add_pnn_score(events_bkg_pp, Xmass, Ymass, model_path, scaler_path)])
            df_all_bkg_dd = pd.concat([df_all_bkg_dd, preprocessor.add_pnn_score(events_bkg_dd, Xmass, Ymass, model_path, scaler_path)])
    # save all bkg to the parquet file
    df_all_bkg_pp.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_pp_highmY.parquet')
    df_all_bkg_dd.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_dd_highmY.parquet')
    events_all_data.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_data_highmY.parquet')        
del df_all_bkg_pp, df_all_bkg_dd, events_all_data
FHsig=np.array(glob.glob('/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/YHFH17_Xto1TeV_corrgloParT/*MX-'+str(Xmass)+'_MY-'+str(Ymass)+'*/merged_nominal.parquet', recursive=False))
SLsig=np.array(glob.glob('/eos/cms/store/group/phys_b2g/shsong/HiggsDNA/YHSL17_Xto1TeV_corrgloParT/*MX-'+str(Xmass)+'_MY-'+str(Ymass)+'*/merged_nominal.parquet', recursive=False))
events_FH_sig = preprocessor.get_FH_sig_training_samples(FHsig)
events_SL_sig = preprocessor.get_SL_sig_training_samples(SLsig)
mc_sig=ak.concatenate([events_FH_sig, events_SL_sig], axis=0)
mc_sig= preprocessor.add_pnn_score(mc_sig, Xmass, Ymass, model_path, scaler_path)
mc_sig.to_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/MX'+str(Xmass)+'_MY'+str(Ymass)+'_sig_2017.parquet')
del events_FH_sig, events_SL_sig, mc_sig

if Ymass == 250:
    mc_bkg1 = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_pp.parquet')
    mc_bkg2 = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_dd.parquet')
    data = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_data.parquet')
elif Ymass > 250:
    mc_bkg1 = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_pp_highmY.parquet')
    mc_bkg2 = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_dd_highmY.parquet')
    data = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_data_highmY.parquet')
mc_sig = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/MX'+str(Xmass)+'_MY'+str(Ymass)+'_sig_2017.parquet')
mc_bkg1=mc_bkg1[((mc_bkg1.Diphoton_mass<115)|(mc_bkg1.Diphoton_mass>135))&(mc_bkg1.Diphoton_minID_modified>-0.7)]
mc_bkg2=mc_bkg2[((mc_bkg2.Diphoton_mass<115)|(mc_bkg2.Diphoton_mass>135))&(mc_bkg2.Diphoton_minID_modified>-0.7)]
data=data[((data.Diphoton_mass<115)|(data.Diphoton_mass>135))&(data.Diphoton_minID_modified>-0.7)]
run_plot_mc_bkg_sig_PNN(data=data, mc_bkg1=mc_bkg1, mc_bkg2=mc_bkg2, mc_sig=mc_sig,vars='score', x_label=r'Resolved PNN Scores', bins=30, vars_range=(0,1), sig_scale=1000000, mc_bkg_scale=1, is_log='True', is_with_syst='False', output_path="/eos/user/s/shsong/www/YHPNN_resolvedFHSL_finalized/", flag_trainingsample='resolved',mx=str(Xmass),my=str(Ymass))
del mc_bkg1
if Ymass == 250:
    mc_bkg1 = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_pp.parquet')
elif Ymass > 250:
    mc_bkg1 = ak.from_parquet('/eos/user/s/shsong/PNN/resolved_FHSL/plot/run2_all_bkg_pp_highmY.parquet')    
plot_features = ['Diphoton_minID_modified','Diphoton_maxID_modified']
output_path = "/eos/user/s/shsong/www/YHPNN_resolvedFHSL_finalized/"
plot_params = json.load(open('DrawDataMcPlots_vars_json.json'))
for feature in plot_features:
    params = plot_params[feature] 
    run_plot_mc_bkg_sig(
                data=data,
                mc_bkg1=mc_bkg1,
                mc_bkg2=mc_bkg2,
                mc_sig=mc_sig,
                vars=params['vars'],
                x_label=params['x_label'],
                bins=params['bins'],
                vars_range=params['vars_range'],
                sig_scale=params['sig_scale'],
                mc_bkg_scale=1,
                is_log=params['is_log'],
                is_with_syst='False',
                output_path="/eos/user/s/shsong/www/YHPNN_resolvedFHSL_finalized/", 
                flag_trainingsample='resolved',
                mx=str(Xmass),
                my=str(Ymass))
del mc_bkg1, mc_bkg2, data, mc_sig    

