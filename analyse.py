import os
import numpy as np
import pandas as pd
from scipy import ndimage
import matplotlib.pyplot as plt
#from main import creat_output

def calculer_superficie_lacs(mask, resolution_pixel=1.0, seuil_superficie_min=800.0, nom_fichier_csv=None):
    """
    Calcule la superficie des lacs détectés par segmentation, filtre les petits lacs,
    et enregistre la superficie de chaque lac dans un fichier CSV si demandé.
    
    Args:
        mask (np.ndarray): Array binaire où les lacs sont marqués (True/1).
        resolution_pixel (float): Taille réelle d'un pixel en unités (par défaut 1.0).
        seuil_superficie_min (float): Superficie minimale pour filtrer les petits lacs.
        nom_fichier_csv (str | None): Nom du fichier CSV pour stocker les statistiques.
    Returns:
        dict: Dictionnaire avec statistiques de superficie (lacs conservés).
    """
    
    # Convertir le mask en booléen pour s'assurer qu'il est bien binaire
    mask_binaire = np.asarray(mask, dtype=bool)
    
    # Étiqueter les objets connectés
    lacs_etiquetes, nb_lacs_init = ndimage.label(mask_binaire)
    
    # Calculer toutes les superficies d'abord
    toutes_superficies = []
    for i in range(1, nb_lacs_init + 1):
        nb_pixels = np.sum(lacs_etiquetes == i)
        superficie = nb_pixels * (resolution_pixel ** 2)
        toutes_superficies.append(superficie)
    
    # Adaptation automatique du seuil pour détecter au moins 1 lac
    seuil_adapte = seuil_superficie_min
    superficies = [s for s in toutes_superficies if s >= seuil_adapte]
    
    # Si aucun lac détecté, diminuer progressivement le seuil
    if len(superficies) == 0 and len(toutes_superficies) > 0:
        seuils_a_tester = [500, 250, 100, 50, 10, 1]
        for seuil_test in seuils_a_tester:
            superficies = [s for s in toutes_superficies if s >= seuil_test]
            if len(superficies) > 0:
                seuil_adapte = seuil_test
                print(f"  ⚠ Seuil adapté à {seuil_adapte} pixels")
                break
        
        # Si toujours rien, prendre tous les lacs
        if len(superficies) == 0:
            superficies = toutes_superficies
            seuil_adapte = 0
            print(f"  ⚠ Tous les lacs conservés (seuil = 0)")
    
    nb_lacs_conserves = len(superficies)
    
    return {
        "nombre_lacs": nb_lacs_conserves, 
        "superficies": np.array(superficies) * 0.00368,
        "superficie_totale": sum(superficies) * 0.00368,
    }

def creer_histogramme(histo, output_dir, zone, type_data):
    """
    Crée un histogramme des superficies totales par méthode et par date.

    Args:
        histo (dict): Dictionnaire contenant les superficies totales par date et méthode.
        output_dir (str): Répertoire de sortie pour sauvegarder l'histogramme.
        zone (int): Numéro de la zone analysée.
        type_data (str): Type de données analysées (e.g., 'optique', 'oasis').
    """
    
    # Extraire les données
    dates = []
    methodes = []
    superficies = []
    
    for key, value in histo.items():
        # Extraire la date (8 premiers caractères) et la méthode (le reste)
        date = key[:8]
        methode = key[8:]
        
        dates.append(date)
        methodes.append(methode)
        superficies.append(value['superficie_totale'])
    
    # Organiser par méthode
    methodes_uniques = sorted(set(methodes))
    dates_uniques = sorted(set(dates))
    
    # Formater les dates pour l'affichage (20240826 -> 2024/08/26)
    dates_formatees = [f"{d[:4]}/{d[4:6]}/{d[6:]}" for d in dates_uniques]
    
    # Préparer les données pour chaque méthode
    data_par_methode = {m: [] for m in methodes_uniques}
    
    for date in dates_uniques:
        for methode in methodes_uniques:
            key = date + methode
            if key in histo:
                data_par_methode[methode].append(histo[key]['superficie_totale'])
            else:
                data_par_methode[methode].append(0)
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(dates_uniques))
    width = 0.8 / len(methodes_uniques)
    
    colors = {'CV': '#1f77b4', 'RBM': '#ff7f0e', 'Otsu': '#2ca02c', 'RW': '#d62728'}
    labels = {'CV': 'Chan-Vese', 'RBM': 'RBM', 'Otsu': 'Otsu', 'RW': 'Random Walker'}
    
    for i, methode in enumerate(methodes_uniques):
        offset = width * i - (width * len(methodes_uniques) / 2) + width / 2
        ax.bar(x + offset, data_par_methode[methode], width, 
               label=labels.get(methode, methode),
               color=colors.get(methode, None))
    
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Superficie totale (ha)', fontsize=12, fontweight='bold')
    ax.set_title(f'Comparaison des superficies détectées - Zone {zone} ({type_data})', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(dates_formatees, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Sauvegarder
    output_path = os.path.join(output_dir, f'date/histogramme_superficies_zone{zone}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  • Histogramme sauvegardé : {output_path}")
    
    plt.close()
