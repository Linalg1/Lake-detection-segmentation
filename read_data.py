import os
import glob
import numpy as np
import rasterio

def get_tif_data(zone=1, type_data='OASIS'):
    """
    Récupère et normalise les données TIF pour toutes les années détectées
    
    Args:
        zone (int): Numéro de la zone (1-8)
        type_data (str): Type de données 'OASIS', etc.
        normalize (bool): Si True, normalise entre 0 et 1
    Returns:
        dict: Dictionnaire {année: {date: {data, transform, crs}}}
    """
    if type_data == 'STATS':
        data_dir = f'./StagesENSIMAG2025/StagesENSIMAG2025/Data/Test_zone{zone}/{type_data}/MeanMonthly/'
    else:
        data_dir = f'./StagesENSIMAG2025/StagesENSIMAG2025/Data/Test_zone{zone}/{type_data}/'
    print(f"\nRécupération des données {type_data} de la zone {zone}")


    # Pattern des fichiers : tout ce qui contient une année et se termine par .tif
    file_pattern = f'*.tif'               

    tif_files = sorted(glob.glob(os.path.join(data_dir, file_pattern)))
    print(f"{len(tif_files)} fichiers trouvés au total")

    # Dictionnaire : année → {date → données + métadonnées}
    data_by_year = {}

    for tif_file in tif_files:
        filename = os.path.basename(tif_file)
        # Extraction de la date au format AAAAMMJJ 
        parts = filename.split('_')
        date_str = None
        year_str = None
        
        for p in parts:
            if len(p) == 8 and p.isdigit():
                date_str = p
                year_str = str(p[:4])
        
        if date_str is None:
            print(f"Date non trouvée dans {filename} → ignoré")
            continue

        with rasterio.open(tif_file) as src:
            band = src.read(1)                     # les fichiers contiennent une seule variable
            nodata = src.nodata
            
            # Gestion des NoData / NaN
            if nodata is not None:
                mask = band == nodata
            else:
                mask = np.isnan(band)
            data = np.ma.masked_where(mask, band)

            # Créer l'année si elle n'existe pas
            if year_str not in data_by_year:
                data_by_year[year_str] = {}

            data_by_year[year_str][date_str] = {
                'data': data,
                'transform': src.transform,
                'crs': src.crs
            }

    print(f"{len(data_by_year)} année(s) détectée(s).\n")
    return data_by_year

def get_optique_data(zone=1, data_type='NDWI'):
    """
    Récupère et normalise les données optiques Sentinel-2 (NDWI ou True_color)
    pour toutes les dates détectées
    
    Args:
        zone (int): Numéro de la zone (1-8)
        data_type (str): Type de données 'NDWI' ou 'True_color'
        normalize (bool): Si True, normalise entre 0 et 1
    Returns:
        dict: Dictionnaire {date: {data, transform, crs, count}}
    """
    
    print(f"\nRécupération des données optiques {data_type} de la zone {zone}")
    data_dir = f'./NDWI_Sat_Optiques_2024/Zone{zone}/'

    # Pattern pour fichiers NDWI ou True_color
    if data_type == "NDWI_coloc":
        data_dir = f'./Colocated_Images/Zone{zone}/'
        file_pattern = f'*NDWI_colocate.tif'
    elif data_type.upper() == 'NDWI':
        file_pattern = f'*NDWI.tiff'
    elif data_type.upper() == 'TRUE_COLOR':
        file_pattern = f'*True_color.tiff'
    else:
        file_pattern = f'*.tiff'

    tiff_files = sorted(glob.glob(os.path.join(data_dir, file_pattern)))
    print(f"{len(tiff_files)} fichiers {data_type} trouvés en zone {zone}")

    data_dict = {}
    meta = None

    for tiff_file in tiff_files:
        filename = os.path.basename(tiff_file)

        with rasterio.open(tiff_file) as src:
            # Gérer les fichiers multi-bandes (True_color) et mono-bande (NDWI)
            if data_type.upper() == 'TRUE_COLOR' and src.count >= 3:
                # Pour les images couleur (True_color), lire les 3 bandes RGB
                bands = src.read([1, 2, 3]).astype(np.float32)
                data = np.dstack(bands)
            else:
                # Pour NDWI ou autres, lire la première bande (ou moyenne des 3)
                if src.count > 1:
                    # Si plusieurs bandes, prendre la moyenne
                    bands = src.read().astype(np.float32)
                    data = np.mean(bands, axis=0)
                else:
                    data = src.read(1).astype(np.float32)
            filename = "".join(filename[:10].split('-'))
            data_dict[filename] = {
                'data': data,
                'transform': src.transform,
                'crs': src.crs,
                'count': src.count
            }
            if meta is None:
                meta = src.meta.copy()

    print(f"{len(data_dict)} fichier(s) chargé(s).\n")

    if not data_dict:
        print(f"Aucune donnée {data_type} trouvée.")
        return None
    
    print(f"Récupération des données optiques {data_type} de la zone {zone} terminée\n")
    return data_dict

def get_moy_year(data_dict):
    """
    Calcule la moyenne annuelle des données OASIS
    
    Args:
        data_dict (dict): Dictionnaire {année: {date: {data, transform, crs}}}
    Returns:
        dict: Dictionnaire {année: moyenne des données}
    """
    moy_year = {}
    for year, dates in data_dict.items():
        all_data = []
        for date, content in dates.items():
            all_data.append(content['data'])
        # Calculer la moyenne en ignorant les masques
        moy_data = np.ma.mean(np.ma.array(all_data), axis=0)
        moy_year[year] = moy_data
    return moy_year

def get_median_year(data_dict):
    """
    Calcule la médiane annuelle des données OASIS
    
    Args:
        data_dict (dict): Dictionnaire {année: {date: {data, transform, crs}}}
    Returns:
        dict: Dictionnaire {année: médiane des données}
    """
    median_year = {}
    for year, dates in data_dict.items():
        all_data = []
        for date, content in dates.items():
            all_data.append(content['data'])
        # Calculer la médiane en ignorant les masques
        median_data = np.ma.median(np.ma.array(all_data), axis=0)
        median_year[year] = median_data
    return median_year

def get_moy_all(data_dict):
    """
    Calcule la moyenne globale des données OASIS sur toutes les années
    
    Args:
        data_dict (dict): Dictionnaire {année: {date: {data, transform, crs}}}
    Returns:
        np.ma.MaskedArray: Moyenne globale des données
    """
    all_data = []
    for year, dates in data_dict.items():
        for date, content in dates.items():
            all_data.append(content['data'])
    moy_data = np.ma.mean(np.ma.array(all_data), axis=0)
    return moy_data

def get_median_all(data_dict):
    """
    Calcule la médiane globale des données OASIS sur toutes les années
    
    Args:
        data_dict (dict): Dictionnaire {année: {date: {data, transform, crs}}}
    Returns:
        np.ma.MaskedArray: Médiane globale des données
    """
    all_data = []
    for year, dates in data_dict.items():
        for date, content in dates.items():
            all_data.append(content['data'])
    median_data = np.ma.median(np.ma.array(all_data), axis=0)
    return median_data

def get_moy_all_optique(data_ndwi):
    """
    Calcule la moyenne globale des données optiques sur toutes les dates
    
    Args:
        data_ndwi (dict): Dictionnaire {date: {data, transform, crs, count}}
    Returns:
        np.ma.MaskedArray: Moyenne globale des données
    """
    all_data = []
    for date, content in data_ndwi.items():
        all_data.append(content['data'])
    moy_data = np.ma.mean(np.ma.array(all_data), axis=0)
    return moy_data

def get_median_all_optique(data_ndwi):
    """
    Calcule la médiane globale des données optiques NDWI sur toutes les dates
    
    Args:
        data_ndwi (dict): Dictionnaire {date: {data, transform, crs, count}}
    Returns:
        np.ma.MaskedArray: Médiane globale des données NDWI
    """
    all_data = []
    for date, content in data_ndwi.items():
        all_data.append(content['data'])
    median_data = np.ma.median(np.ma.array(all_data), axis=0)
    return median_data

def get_moy_year_optique(data_dict):
    """
    Calcule la moyenne annuelle des données optiques
    
    Args:
        data_dict (dict): Dictionnaire {date: {data, transform, crs, count}}
    Returns:
        dict: Dictionnaire {année: moyenne des données}
    """
    # Regrouper par année
    data_by_year = {}
    for date, content in data_dict.items():
        year = date[:4]  # Extraction de l'année (4 premiers caractères)
        if year not in data_by_year:
            data_by_year[year] = []
        data_by_year[year].append(content['data'])
    
    # Calculer la moyenne par année
    moy_year = {}
    for year, data_list in data_by_year.items():
        moy_data = np.ma.mean(np.ma.array(data_list), axis=0)
        moy_year[year] = moy_data
    return moy_year

def get_median_year_optique(data_dict):
    """
    Calcule la médiane annuelle des données optiques
    
    Args:
        data_dict (dict): Dictionnaire {date: {data, transform, crs, count}}
    Returns:
        dict: Dictionnaire {année: médiane des données}
    """
    # Regrouper par année
    data_by_year = {}
    for date, content in data_dict.items():
        year = date[:4]  # Extraction de l'année (4 premiers caractères)
        if year not in data_by_year:
            data_by_year[year] = []
        data_by_year[year].append(content['data'])
    
    # Calculer la médiane par année
    median_year = {}
    for year, data_list in data_by_year.items():
        median_data = np.ma.median(np.ma.array(data_list), axis=0)
        median_year[year] = median_data
    return median_year

def convert_to_2d(data):
    """
    Convertit une image en 2D si elle est 3D (RGB -> niveaux de gris)
    
    Args:
        data: Image à convertir (peut être 2D ou 3D)
    Returns:
        np.ndarray: Image en 2D
    """
    data_arr = np.asarray(data)
    if data_arr.ndim == 3:
        # Convertir RGB en niveaux de gris
        return 0.299 * data_arr[:,:,0] + 0.587 * data_arr[:,:,1] + 0.114 * data_arr[:,:,2]
    return data_arr

def convert_optique_dict_to_2d(data_dict):
    """
    Convertit toutes les images d'un dictionnaire optique en 2D si nécessaire
    
    Args:
        data_dict (dict): Dictionnaire {date: {data, transform, crs, count}}
    Returns:
        dict: Dictionnaire avec les données converties en 2D
    """
    converted_dict = {}
    for date, content in data_dict.items():
        converted_data = convert_to_2d(content['data'])
        converted_dict[date] = {
            'data': converted_data,
            'transform': content['transform'],
            'crs': content['crs'],
            'count': content['count']
        }
    return converted_dict

def get_median_seasonal(data_by_year):
    """
    Calcule la médiane saisonnière des rasters (ex: NDWI) à partir de la sortie de get_tif_data().

    Args:
        data_by_year (dict): {année: {date: {'data','transform','crs'}}}
    Returns:
        dict: {année: {saison: {'data','transform','crs'}}}
    """
    # mois -> saison
    def month_to_season(month: int) -> str:
        if month in (12, 1, 2):
            return "Winter"
        if month in (3, 4, 5):
            return "Spring"
        if month in (6, 7, 8):
            return "Summer"
        return "Autumn"  # 9,10,11

    median_seasonal_by_year = {}

    for year, dates_dict in data_by_year.items():
        seasons = {"Winter": [], "Spring": [], "Summer": [], "Autumn": []}
        meta_ref = {"transform": None, "crs": None}

        for date_str, content in dates_dict.items():
            # date_str = "AAAAMMJJ"
            month = int(date_str[4:6])
            season = month_to_season(month)

            seasons[season].append(content["data"])

            # garder une référence de métadonnées (supposées identiques dans une même zone/type)
            if meta_ref["transform"] is None:
                meta_ref["transform"] = content.get("transform")
            if meta_ref["crs"] is None:
                meta_ref["crs"] = content.get("crs")

        # médiane par saison
        median_seasonal_by_year[year] = {}
        for season, data_list in seasons.items():
            if not data_list:
                continue

            # stack propre en masked array puis médiane temporelle
            stack = np.ma.stack(data_list, axis=0)
            median_data = np.ma.median(stack, axis=0)

            median_seasonal_by_year[year][season] = {
                "data": median_data,
                "transform": meta_ref["transform"],
                "crs": meta_ref["crs"],
            }

    return median_seasonal_by_year

def get_fusion_data(zone=1, type_fusion="moy", duree="all"):
    """
    Récupère et fusionne les données OASIS et NDWI pour une zone donnée.
    
    Args:
        zone (int): Numéro de la zone (1-8)
        type_fusion (str): Type de fusion 'moy' (moyenne) ou 'med' (médiane)
        duree (str): Durée de fusion 'all' (toutes années) ou 'year' (par année)
    Returns:
        dict: Dictionnaire fusionné {année ou 'all': données fusionnées}
    """

    print(f"\nRécupération et fusion des données OASIS et NDWI de la zone {zone}")

    oasis_data = get_tif_data(zone=zone, type_data='OASIS')
    ndwi_data = get_optique_data(zone=zone, data_type='NDWI_coloc')
    for file_name in ndwi_data.keys():
        arr = ndwi_data[file_name]['data']
        arr_inv = (((np.nanmax(arr) - arr)-125.0)/75)**11 + 100
        ndwi_data[file_name]['data'] = arr_inv

    if duree == "all":
        if type_fusion == "moy":
            oasis_fused = get_moy_all(oasis_data)
            ndwi_data_fused = get_moy_all_optique(ndwi_data)
        else :
            oasis_fused = get_median_all(oasis_data)
            ndwi_data_fused = get_median_all_optique(ndwi_data)
        
        # Créer un masque combiné : NaN si l'une OU l'autre source a des NaN
        mask_combined = np.isnan(oasis_fused) | np.isnan(ndwi_data_fused)
        
        # Fusionner les deux images (normalisation puis moyenne pondérée)
        oasis_norm = (oasis_fused - np.nanmin(oasis_fused)) / (np.nanmax(oasis_fused) - np.nanmin(oasis_fused))
        ndwi_norm = (ndwi_data_fused - np.nanmin(ndwi_data_fused)) / (np.nanmax(ndwi_data_fused) - np.nanmin(ndwi_data_fused))
        
        # Fusion et application du masque
        fused = 0.5 * oasis_norm + 0.5 * ndwi_norm
        fused[mask_combined] = np.nan
        
        fused_data = {
            'all': fused
        }
    else :
        if type_fusion == "moy":
            oasis_fused = get_moy_year(oasis_data)
            ndwi_data_fused = get_moy_year_optique(ndwi_data)
        else :
            oasis_fused = get_median_year(oasis_data)
            ndwi_data_fused = get_median_year_optique(ndwi_data)
        
        # Ne garder que les années communes aux deux datasets
        fused_data = {}
        common_years = set(oasis_fused.keys()) & set(ndwi_data_fused.keys())
        for year in common_years:
            # Créer un masque combiné : NaN si l'une OU l'autre source a des NaN
            mask_combined = np.isnan(oasis_fused[year]) | np.isnan(ndwi_data_fused[year])
            
            # Fusionner les deux images (moyenne ou somme pondérée)
            # Normaliser d'abord pour être sur la même échelle
            oasis_norm = (oasis_fused[year] - np.nanmin(oasis_fused[year])) / (np.nanmax(oasis_fused[year]) - np.nanmin(oasis_fused[year]))
            ndwi_norm = (ndwi_data_fused[year] - np.nanmin(ndwi_data_fused[year])) / (np.nanmax(ndwi_data_fused[year]) - np.nanmin(ndwi_data_fused[year]))
            
            # Fusion par moyenne pondérée (50/50) et application du masque
            fused = 0.5 * oasis_norm + 0.5 * ndwi_norm
            fused[mask_combined] = np.nan
            fused_data[year] = fused
    
    print(f"{len(fused_data)} période(s) fusionnée(s) avec succès.\n")
    return fused_data