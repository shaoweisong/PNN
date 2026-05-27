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
        hist_data, bins = np.histogram(data_array_sideband, bins=5, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_data_sideband))
        hist_dd, bins = np.histogram(bkg_array_dd_sideband, bins=5, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_dd_sideband))
        hist_pp, bins = np.histogram(bkg_array_pp_sideband, bins=5, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_pp_sideband))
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
        hist_data, bins = np.histogram(data_array_sideband, bins=20, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_data_sideband))
        hist_dd, bins = np.histogram(bkg_array_dd_sideband, bins=20, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_dd_sideband))
        hist_pp, bins = np.histogram(bkg_array_pp_sideband, bins=20, range=(bins_list[i][0], bins_list[i][1]), weights=np.array(weight_bkg_pp_sideband))
        for i in range(len(bins)-1):
            # 每一个sideband bin计算reweighting factor
            if hist_pp[i] == 0:
                continue
            reweight_factor = (hist_data[i]-hist_dd[i])/hist_pp[i]
            # 对signal region和sidebandregion的同一个bin里面的pp的weight进行reweighting
            weight_bkg_pp[(bkg_array_pp>bins[i]) & (bkg_array_pp<bins[i+1])] *= reweight_factor                
    return weight_bkg_pp

#save kinematic reweighting samples only one time
mx = 500
my = 250
def filter_sideband(events):
    return events[(events.Diphoton_mass<115)|(events.Diphoton_mass>135)]
pp_cat3_path_2016post = '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016post_cat3_reweighted.parquet'
dd_cat3_path_2016post = '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016post_cat3_reweighted.parquet'
pp_cat4_path_2016post = '/eos/user/s/shsong/HiggsDNA/dd/DiPhotonJetsBox_2016post_cat4_reweighted.parquet'
dd_cat4_path_2016post = '/eos/user/s/shsong/HiggsDNA/dd/DatadrivenQCD_2016post_cat4_reweighted.parquet'
data_path_2016post = '/eos/user/s/shsong/HiggsDNA/UL16postdata/merged_nominal.parquet'
events_data=preprocessor.get_data_samples(ak.from_parquet(data_path_2016post),mx,my)
events_data_FH = events_data[events_data['category'] == 4]
events_data_SL = events_data[events_data['category'] == 3]
events_SL_pp_bkg=ak.from_parquet(pp_cat3_path_2016post)
events_FH_pp_bkg=ak.from_parquet(pp_cat4_path_2016post)
events_SL_dd_bkg=ak.from_parquet(dd_cat3_path_2016post)
events_FH_dd_bkg=ak.from_parquet(dd_cat4_path_2016post)
events_SL_pp_bkg = events_SL_pp_bkg[events_SL_pp_bkg['Diphoton_minID_modified'] >-0.7]
events_FH_pp_bkg = events_FH_pp_bkg[events_FH_pp_bkg['Diphoton_minID_modified'] >-0.7]
events_SL_dd_bkg = events_SL_dd_bkg[events_SL_dd_bkg['Diphoton_minID_modified'] >-0.7]
events_FH_dd_bkg = events_FH_dd_bkg[events_FH_dd_bkg['Diphoton_minID_modified'] >-0.7]
events_FH_pp_bkg = preprocessor.add_input_features(events_FH_pp_bkg)
events_SL_pp_bkg = preprocessor.add_input_features(events_SL_pp_bkg)
events_SL_dd_bkg = preprocessor.add_input_features(events_SL_dd_bkg)
events_FH_dd_bkg = preprocessor.add_input_features(events_FH_dd_bkg)
events_data_FH_filtered = filter_sideband(events_data_FH)
events_data_SL_filtered = filter_sideband(events_data_SL)
events_SL_pp_bkg_filtered = filter_sideband(events_SL_pp_bkg)
events_FH_pp_bkg_filtered = filter_sideband(events_FH_pp_bkg)
events_SL_dd_bkg_filtered = filter_sideband(events_SL_dd_bkg)
events_FH_dd_bkg_filtered = filter_sideband(events_FH_dd_bkg)

var_name_list = ['Diphoton_pt','jet_1_pt']
bins_list = [[0, 300], [0,300]]

events_pp_bkg = ak.concatenate([events_SL_pp_bkg, events_FH_pp_bkg], axis=0)
events_dd_bkg = ak.concatenate([events_SL_dd_bkg, events_FH_dd_bkg], axis=0)
weight_bkg_pp_FH = preprocessor.reweight_nD(events_data_FH, events_FH_pp_bkg, events_FH_dd_bkg, events_data_FH['weight_central'], events_FH_pp_bkg['weight_central'], events_FH_dd_bkg['weight_central'], var_name_list , bins_list )
events_FH_pp_bkg['weight_central'] = weight_bkg_pp_FH
weight_bkg_pp_SL = preprocessor.reweight_nD_SL(events_data_SL_filtered, events_SL_pp_bkg, events_SL_dd_bkg, events_data_SL_filtered['weight_central'], events_SL_pp_bkg['weight_central'], events_SL_dd_bkg['weight_central'], var_name_list , bins_list )
events_SL_pp_bkg['weight_central'] = weight_bkg_pp_SL

events_SL_pp_bkg_filtered = filter_sideband(events_SL_pp_bkg)
events_FH_pp_bkg_filtered = filter_sideband(events_FH_pp_bkg)
events_SL_dd_bkg_filtered = filter_sideband(events_SL_dd_bkg)
events_FH_dd_bkg_filtered = filter_sideband(events_FH_dd_bkg)

ak.to_parquet(events_FH_pp_bkg, pp_cat4_path_2016post.replace('reweighted', 'kinematic_reweighted'))
ak.to_parquet(events_SL_pp_bkg, pp_cat3_path_2016post.replace('reweighted', 'kinematic_reweighted'))