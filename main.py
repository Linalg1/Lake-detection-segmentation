import os
import numpy as np
import warnings
warnings.filterwarnings('ignore', message='Unable to import Axes3D')
import matplotlib
matplotlib.use('Agg')  # Backend sans affichage
import matplotlib.pyplot as plt
from skimage.transform import resize
from analyse import calculer_superficie_lacs, creer_histogramme
from read_data import (get_tif_data,
                       get_optique_data,
                       get_median_year,
                       get_moy_year,
                       get_moy_all,
                       get_median_all,
                       get_moy_all_optique,
                       get_median_all_optique,
                       get_moy_year_optique,
                       get_median_year_optique,
                       get_median_seasonal,
                       get_fusion_data,
                       convert_to_2d,
                       convert_optique_dict_to_2d)
from segmentation import (segmentation_chan_vese,rbm_binary_map, segmentation_random_walker, segmentation_threshold_otsu)

def creat_output(data, cv_result, output_path, title, date, surface):
    """
    Crée et sauvegarde une figure comparant l'image originale, le résultat de la segmentation, et la superposition des deux.

    Args :
        data (ndarray): Image originale.
        cv_result (ndarray): Résultat de la segmentation.
        output_path (str): Chemin de sauvegarde de la figure.
        title (str): Titre de la figure.
        date (str): Date associée à l'image.
        surface (dict): Dictionnaire contenant les informations de superficie.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # --- Création figure 1x3 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    

    # Image originale
    axes[0].imshow(data, cmap='gray')
    axes[0].set_title(f'{title} – {date}')
    axes[0].axis('off')

    # Résultat 
    axes[1].imshow(cv_result, cmap='Blues')
    axes[1].set_title(f'{title}')
    axes[1].axis('off')

    # Superposition
    if data.shape != cv_result.shape:
        cv_result_resized = resize(cv_result, data.shape, order=0, preserve_range=True, anti_aliasing=False)
    else:
        cv_result_resized = cv_result

    axes[2].imshow(data, cmap='gray')
    axes[2].imshow(cv_result_resized, cmap='Blues', alpha=0.6)
    axes[2].set_title('Superposition')
    axes[2].axis('off')

    # Mise en page + titre global
    plt.suptitle(f"Méthode de segmentation – {title} {date}",
                fontsize=15, fontweight='bold', y=1.02)

    plt.figtext(0.5, 
                0.01, 
                f'Nombre de lacs détectés : {surface["nombre_lacs"]}  |  Superficie totale : {surface["superficie_totale"]:.2f} ha',
                ha='center', fontsize=15)

    plt.tight_layout()

    # Sauvegarde
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def gestion_segmentation(data_input, output_dir, zone, type="optique", methode="date", traitement="moy"): #methode = all, year, date
    """
    Gère les différentes méthodes de segmentation sur les données fournies.

    Args :
        data_input (dict): Dictionnaire contenant les données à segmenter.
        output_dir (str): Répertoire de sortie pour sauvegarder les résultats.
        zone (int): Numéro de la zone analysée.
        type (str): Type de données ('optique', 'oasis', 'fusion').
        methode (str): Méthode d'analyse ('all', 'year', 'date', 'median_seasonal').
        traitement (str): Type de traitement des données ('moy', 'med', 'all').
    """
    histo = {}
    if methode == "all": # Analyse sur toutes les données
        print(f"  • Analyse sur toutes les données pour la zone {zone}...")
        if type == "fusion":
            data = data_input.get('all')
            if data is None:
                print("  • Aucune donnée fusionnée pour 'all'")
        else :
            if traitement == "moy":
                print(f"  • Moyenne globale pour la zone {zone}...")
                if type == 'optique':
                    data = get_moy_all_optique(data_input)
                else :
                    data = get_moy_all(data_input)
            elif traitement == "med":
                print(f"  • Mediane globale pour la zone {zone}...")
                if type == 'optique':
                    data = get_median_all_optique(data_input)
                else :
                    data = get_median_all(data_input)
                
        if 'Chan_Vese' in selected_segmentation: # Analyse Chan Vese
            print(f"  • Chan-Vese")
            file_name = f'all/{traitement}_seg_Chan_Vese.png'
            output_path = os.path.join(output_dir, file_name)                    
            cv_result = segmentation_chan_vese(data)
            surface = calculer_superficie_lacs(cv_result)
            creat_output(data.copy(), cv_result, output_path, "Chan Vese", "all years",surface)
        if 'RBM' in selected_segmentation: # Analyse RBM
            print(f"  • RBM ")
            file_name = f'all/{traitement}_seg_RBM.png'
            output_path = os.path.join(output_dir, file_name)
            cv_result = rbm_binary_map(data)
            surface = calculer_superficie_lacs(cv_result)
            creat_output(data.copy(), cv_result, output_path, "RBM", "all years",surface)
        if 'Otsu' in selected_segmentation: # Analyse Otsu
            print(f"  • Otsu ")
            file_name = f'all/{traitement}_seg_Otsu.png'
            output_path = os.path.join(output_dir, file_name)
            cv_result = segmentation_threshold_otsu(data)
            surface = calculer_superficie_lacs(cv_result)
            creat_output(data.copy(), cv_result, output_path, "Otsu", "all years",surface)
        if 'Randow Walker' in selected_segmentation: # Analyse Random Walker
            print(f"  • Random Walker ")
            file_name = f'all/{traitement}_seg_Random_Walker.png'
            output_path = os.path.join(output_dir, file_name)
            cv_result = segmentation_random_walker(data)
            surface = calculer_superficie_lacs(cv_result)
            creat_output(data.copy(), cv_result, output_path, "Randow_Walker", "all years",surface)

    elif methode == "year": # Analyse par année
        print(f"  • Analyse par année pour la zone {zone}...")
        if type == "fusion":
            moy_year = data_input
        else :
            if traitement == "moy":
                print(f"  • Moyenne annuelle pour la zone {zone}...")
                if type == 'optique':
                    moy_year = get_moy_year_optique(data_input)
                else :
                    moy_year = get_moy_year(data_input)
            elif traitement == "med":
                print(f"  • Mediane annuelle pour la zone {zone}...")
                if type == 'optique':
                    moy_year = get_median_year_optique(data_input)
                else :
                    moy_year = get_median_year(data_input)
            
        for year, data in moy_year.items():
            if 'Chan_Vese' in selected_segmentation: # Analyse Chan Vese
                print(f"  • Chan-Vese pour {year}")
                file_name = f'year/{traitement}_seg_Chan_Vese_{year}.png'
                output_path = os.path.join(output_dir, file_name)                    
                cv_result = segmentation_chan_vese(data)
                surface = calculer_superficie_lacs(cv_result)
                creat_output(data.copy(), cv_result, output_path, "Chan Vese", year,surface)
            if 'RBM' in selected_segmentation: # Analyse RBM
                print(f"  • RBM pour {year}")
                file_name = f'year/{traitement}_seg_RBM_{year}.png'
                output_path = os.path.join(output_dir, file_name)
                cv_result = rbm_binary_map(data)
                surface = calculer_superficie_lacs(cv_result)
                creat_output(data.copy(), cv_result, output_path, "RBM", year,surface)
            if 'Otsu' in selected_segmentation: # Analyse Otsu
                print(f"  • Otsu pour {year}")
                file_name = f'year/{traitement}_seg_Otsu_{year}.png'
                output_path = os.path.join(output_dir, file_name)
                cv_result = segmentation_threshold_otsu(data)
                surface = calculer_superficie_lacs(cv_result)
                creat_output(data.copy(), cv_result, output_path, "Otsu", year,surface)
            if 'Randow Walker' in selected_segmentation: # Analyse Random Walker
                print(f"  • Random Walker pour {year}")
                file_name = f'year/{traitement}_seg_Random_Walker_{year}.png'
                output_path = os.path.join(output_dir, file_name)
                cv_result = segmentation_random_walker(data)
                surface = calculer_superficie_lacs(cv_result)
                creat_output(data.copy(), cv_result, output_path, "Randow_Walker", year,surface)

    elif methode == "date": # Analyse par date
        print(f"  • Analyse par date pour la zone {zone}...")
        for year in years:
            if traitement == "all":
                if type == 'optique':
                    dates_to_process = data_input.keys()
                else :
                    dates_to_process = data_input[year].keys()
            else:
                dates_to_process = selected_date
            
            for date in dates_to_process:
                if type == 'optique':
                    data = data_input[date]['data']
                else :
                    data = data_input[year][date]['data']
                
                if 'Chan_Vese' in selected_segmentation: # Analyse Chan Vese
                    print(f"  • Chan-Vese pour {date}")
                    file_name = f'date/seg_Chan_Vese_{date}.png'
                    output_path = os.path.join(output_dir, file_name)                    
                    cv_result = segmentation_chan_vese(data)
                    surface = calculer_superficie_lacs(cv_result)
                    histo[date + "CV"] = surface
                    creat_output(data.copy(), cv_result, output_path, "Chan Vese", date,surface)
                if 'RBM' in selected_segmentation: # Analyse RBM
                    print(f"  • RBM pour {date}")
                    file_name = f'date/seg_RBM_{date}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = rbm_binary_map(data)
                    surface = calculer_superficie_lacs(cv_result)
                    histo[date + "RBM"] = surface
                    creat_output(data.copy(), cv_result, output_path, "RBM", date,surface)
                if 'Otsu' in selected_segmentation: # Analyse Otsu
                    print(f"  • Otsu pour {date}")
                    file_name = f'date/seg_Otsu_{date}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = segmentation_threshold_otsu(data)
                    surface = calculer_superficie_lacs(cv_result)
                    histo[date + "Otsu"] = surface
                    creat_output(data.copy(), cv_result, output_path, "Otsu", date,surface)
                if 'Randow Walker' in selected_segmentation: # Analyse Random Walker
                    print(f"  • Random Walker pour {date}")
                    file_name = f'date/seg_Random_Walker_{date}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = segmentation_random_walker(data)
                    surface = calculer_superficie_lacs(cv_result)
                    histo[date + "RW"] = surface
                    creat_output(data.copy(), cv_result, output_path, "Randow_Walker", date,surface)
        if histo: # Si des histogrammes ont été collectés
            print(f"  • Création des histogrammes pour la zone {zone}...")
            creer_histogramme(histo, output_dir, zone, type)

    elif methode == "median_seasonal": # Analyse saisonnière par médiane
        print(f"  • Analyse saisonnière pour la zone {zone}...")
        if type == "optique":
            data_by_year = {}
            for date_str, content in data_input.items():
                year = date_str[:4]
                if year not in data_by_year:
                    data_by_year[year] = {}
                data_by_year[year][date_str] = content
        else:
            data_by_year = data_input
        
        seasonal_data = get_median_seasonal(data_by_year)
        for year, season_data in seasonal_data.items():
            for season, data in season_data.items():
                data = data['data']
                if 'Otsu' in selected_segmentation: # Analyse Otsu
                    print(f"  • Otsu pour {year} - {season}")
                    file_name = f'seasonal/seg_Otsu_{year}_{season}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = segmentation_threshold_otsu(data)
                    surface = calculer_superficie_lacs(cv_result)
                    creat_output(data.copy(), cv_result, output_path, "Otsu", f"{year} - {season}", surface)
                if 'Chan_Vese' in selected_segmentation: # Analyse Chan Vese
                    print(f"  • Chan-Vese pour {year} - {season}")
                    file_name = f'seasonal/seg_Chan_Vese_{year}_{season}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = segmentation_chan_vese(data)
                    surface = calculer_superficie_lacs(cv_result)
                    creat_output(data.copy(), cv_result, output_path, "Chan Vese", f"{year} - {season}", surface)   
                if 'RBM' in selected_segmentation: # Analyse RBM
                    print(f"  • RBM pour {year} - {season}")
                    file_name = f'seasonal/seg_RBM_{year}_{season}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = rbm_binary_map(data)
                    surface = calculer_superficie_lacs(cv_result)
                    creat_output(data.copy(), cv_result, output_path, "RBM", f"{year} - {season}", surface)
                if 'Randow Walker' in selected_segmentation: # Analyse Random Walker
                    print(f"  • Random Walker pour {year} - {season}")
                    file_name = f'seasonal/seg_Random_Walker_{year}_{season}.png'
                    output_path = os.path.join(output_dir, file_name)
                    cv_result = segmentation_random_walker(data)
                    surface = calculer_superficie_lacs(cv_result)
                    creat_output(data.copy(), cv_result, output_path, "Randow_Walker", f"{year} - {season}", surface)

def analyse_OASIS(methode="date", traitement="moy"):
    """
    Analyse des données OASIS avec différentes méthodes de segmentation.

    Args :
        methode (str): Méthode d'analyse ('all', 'year', 'date', 'median_seasonal').
        traitement (str): Type de traitement des données ('moy', 'med', 'all').
    """
    print("Analyse des données OASIS")

    for zone in selected_zone:
        output_dir = f'./Data/Test_zone{zone}/OASIS'
        os.makedirs(output_dir, exist_ok=True)
        data_oasis = get_tif_data(zone=zone, type_data='OASIS')
        gestion_segmentation(data_oasis, output_dir, zone, type="oasis", methode=methode, traitement=traitement)
        
def analyse_fusion(methode="year", traitement="moy"): 
    """
    Analyse des données fusionnées avec différentes méthodes de segmentation.

    Args :
        methode (str): Méthode d'analyse ('all', 'year', 'date', 'median_seasonal').
        traitement (str): Type de traitement des données ('moy', 'med', 'all').
    """
    print("Analyse des données fusionnées")
    for zone in selected_zone:
        output_dir = f'./Data/Test_zone{zone}/Fusion'
        os.makedirs(output_dir, exist_ok=True)
        data_fusion = get_fusion_data(zone, traitement, methode)
        gestion_segmentation(data_fusion, output_dir, zone, type="fusion", methode=methode, traitement=traitement)

def analyse_NDWI(methode="date", traitement="moy"):
    """
    Analyse des données NDWI avec différentes méthodes de segmentation.

    Args :
        methode (str): Méthode d'analyse ('all', 'year', 'date', 'median_seasonal').
        traitement (str): Type de traitement des données ('moy', 'med', 'all').
    """
    print("Analyse des données NDWI")

    for zone in selected_zone:
        output_dir = f'./Data/Test_zone{zone}/NDWI'
        os.makedirs(output_dir, exist_ok=True)
        data_ndwi = get_optique_data(zone=zone, data_type='NDWI')
        for file_name in data_ndwi.keys():
            arr = data_ndwi[file_name]['data']
            arr_inv = (((np.nanmax(arr) - arr)-125.0)/75)**11 + 100
            data_ndwi[file_name]['data'] = arr_inv
        gestion_segmentation(data_ndwi, output_dir, zone, type="optique", methode=methode, traitement=traitement)

def analyse_true_color(methode="date", traitement="moy"):
    """
    Analyse des données True color avec différentes méthodes de segmentation.

    Args :
        methode (str): Méthode d'analyse ('all', 'year', 'date', 'median_seasonal').
        traitement (str): Type de traitement des données ('moy', 'med', 'all').
    """
    print("Analyse des données True color")
    for zone in selected_zone:
        output_dir = f'./Data/Test_zone{zone}/True_color'
        os.makedirs(output_dir, exist_ok=True)
        data_true_optique = get_optique_data(zone=zone, data_type='True_color')
        data_true_optique = convert_optique_dict_to_2d(data_true_optique)
        for file_name in data_true_optique.keys():
            arr = data_true_optique[file_name]['data']
            arr_inv = (((np.nanmax(arr) - arr)-125.0)/75)**11 + 100
            data_true_optique[file_name]['data'] = arr_inv
        gestion_segmentation(data_true_optique, output_dir, zone, type="optique", methode=methode, traitement=traitement)

def analyse_STATS(methode="date", traitement="moy"):
    """
    Analyse des données STATS avec différentes méthodes de segmentation.

    Args :
        methode (str): Méthode d'analyse ('all', 'year', 'date', 'median_seasonal').
        traitement (str): Type de traitement des données ('moy', 'med', 'all').
    """
    print("Analyse des données STATS")
    for zone in selected_zone:
        output_dir = f'./Data/Test_zone{zone}/STATS'
        os.makedirs(output_dir, exist_ok=True)
        data_stats = get_tif_data(zone=zone, type_data='STATS')
        gestion_segmentation(data_stats, output_dir, zone, type="oasis", methode=methode, traitement=traitement)


selected_date = ['20240821'] # Choix de la date (pour le cas date)
years = ['2021','2022','2023','2024'] # Choix de l'année (pour le cas date et saisonnier)
selected_zone = [1,2,3,4,5,6,7,8] # Choix des zones traités
selected_segmentation = ['Otsu', 'RBM'] # Choix du type de ségmentation : 'Chan_Vese', 'RBM', 'Otsu', 'Randow Walker'

analyse_NDWI("all","med") # Analyse pour toutes les données NDWI avec un calcul par médiane
analyse_NDWI("all","moy") # Analyse pour toutes les données NDWI avec un calcul par moyenne
analyse_NDWI("year","med") # Analyse de toutes les années pour NDWI avec un calcul par médiane
analyse_NDWI("year","moy") # Analyse de toutes les années pour NDWI avec un calcul par moyenne
analyse_NDWI("date","all") # Analyse de toutes les dates pour NDWI
analyse_NDWI("median_seasonal", "med") # Analyse pour toutes les données NDWI avec un calcul par médiane par saison

analyse_OASIS("all","med") # Analyse pour toutes les données OASIS avec un calcul par médiane
analyse_OASIS("all","moy") # Analyse pour toutes les données OASIS avec un calcul par moyenne
analyse_OASIS("year","med") # Analyse de toutes les années pour OASIS avec un calcul par médiane
analyse_OASIS("year","moy") # Analyse de toutes les années pour OASIS avec un calcul par moyenne
analyse_OASIS("date","all") # Analyse de toutes les dates pour OASIS
analyse_OASIS("median_seasonal", "med") # Analyse pour toutes les données OASIS avec un calcul par médiane par saison

analyse_fusion("all","med") # Analyse pour toutes les données fusionnées avec un calcul par médiane
analyse_fusion("all","moy") # Analyse pour toutes les données fusionnées avec un calcul par moyenne
analyse_fusion("year","med") # Analyse de toutes les années pour les données fusionnées avec un calcul par médiane
analyse_fusion("year","moy") # Analyse de toutes les années pour les données fusionnées avec un calcul par moyenne

"""
analyse_true_color("all","med") # Analyse pour toutes les données True color avec un calcul par médiane
analyse_true_color("all","moy") # Analyse pour toutes les données True color avec un calcul par moyenne
analyse_true_color("year","med") # Analyse de toutes les années pour True color avec un calcul par médiane
analyse_true_color("year","moy") # Analyse de toutes les années pour True color avec un calcul par moyenne
analyse_true_color("date","all") # Analyse de toutes les dates pour True color
analyse_true_color("median_seasonal", "med") # Analyse pour toutes les données True color avec un calcul par médiane par saison

analyse_STATS("all","med") # Analyse pour toutes les données STATS avec un calcul par médiane
analyse_STATS("all","moy") # Analyse pour toutes les données STATS avec un calcul par moyenne
analyse_STATS("year","med") # Analyse de toutes les années pour STATS avec un calcul par médiane
analyse_STATS("year","moy") # Analyse de toutes les années pour STATS avec un calcul par moyenne
analyse_STATS("date","all") # Analyse de toutes les dates pour STATS
analyse_STATS("median_seasonal", "med") # Analyse pour toutes les données STATS avec un calcul par médiane par saison
"""