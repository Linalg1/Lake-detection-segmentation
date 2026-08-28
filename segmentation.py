import numpy as np
from skimage.segmentation import chan_vese, random_walker
from skimage.filters import threshold_otsu
import numpy as np
from scipy.ndimage import zoom

from sklearn.neural_network import BernoulliRBM
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from skimage.util import view_as_windows
from scipy.ndimage import gaussian_filter

def rbm_binary_map(data):
    """
    Segmentation binaire utilisant un RBM et un classifieur logistique.
    
    Args:
        data (np.ndarray): Données d'entrée à segmenter.
    Returns:
        np.ndarray: Carte binaire segmentée (1 = lac, 0 = non-lac).
    """
    oasis_clean = np.nan_to_num(data, nan=0.0) #on nettoie les NaN
        
    # Normalisation à [0,1]
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    oasis_norm = scaler.fit_transform(oasis_clean.reshape(-1,1)).reshape(oasis_clean.shape)

    # Filtre Gaussien
    smoothed = gaussian_filter(oasis_norm, sigma=1.0)
    lake_mask = (smoothed >= 0.13).astype(np.uint8)

    # Extraction des patches
    patch_h, patch_w = 11, 11
    stride = 3
    patches = view_as_windows(oasis_norm, (patch_h, patch_w), step=stride)
    n_y, n_x = patches.shape[:2]
    patches = patches.reshape(-1, patch_h*patch_w)

    # Entraînement du RBM
    rbm = BernoulliRBM(n_components=256, learning_rate=0.02, batch_size=50, n_iter=10, random_state=42, verbose=0)
    rbm.fit(patches)

    rbm_features = rbm.transform(patches)  # shape (n_patches, n_components)

    # Create labels for patches (if you have pixel labels)
    mask_patches = view_as_windows(lake_mask, (patch_h, patch_w), step=stride)
    mask_patches = mask_patches.reshape(-1, patch_h*patch_w)
    patch_labels = (mask_patches.mean(axis=1) > 0.5).astype(int)  # majority vote

    # Vérifier qu'il y a au moins 2 classes
    if len(np.unique(patch_labels)) < 2:
        # Fallback: utiliser Otsu si pas assez de classes
        return np.zeros((n_y, n_x), dtype=int)

    # Entraînement d'un classifieur sur les caractéristiques RBM
    try:
        X_train, X_test, y_train, y_test = train_test_split(rbm_features, patch_labels, test_size=0.2, random_state=1, stratify=patch_labels)
    except ValueError:
        # Si stratify échoue (une classe trop peu représentée), ne pas stratifier
        X_train, X_test, y_train, y_test = train_test_split(rbm_features, patch_labels, test_size=0.2, random_state=1)
    
    # Vérifier qu'il y a au moins 2 classes dans y_train
    if len(np.unique(y_train)) < 2:
        # Fallback: utiliser Otsu si pas assez de classes
        return segmentation_threshold_otsu(data)
    
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    # Application à l'image complète : prédire pour chaque patch puis projeter en arrière (par moyenne des prédictions chevauchantes)
    probs = clf.predict_proba(rbm_features)[:,1]  
    prob_map = probs.reshape(n_y, n_x) 

    # Redimensionner la carte de probabilité à la taille originale de l'image
    scale_y = oasis_norm.shape[0] / n_y
    scale_x = oasis_norm.shape[1] / n_x
    prob_map_full = zoom(prob_map, (scale_y, scale_x), order=1)
    
    # Visualiser et enregistrer la carte de prédiction binaire
    binary_map = (prob_map_full > 0.5).astype(int)
    return binary_map

def segmentation_threshold_otsu(data):
    """
    Segmentation binaire utilisant le seuil d'Otsu.
    
    Args:
        data (np.ndarray): Données d'entrée à segmenter.
    Returns:
        np.ndarray: Carte binaire segmentée (1 = lac, 0 = non-lac).
    """
    oasis_clean = np.nan_to_num(data, nan=0.0) #la valeur du NaN modifie grandement le résultat
        
    # Normalisation à [0,1]
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    oasis_norm = scaler.fit_transform(oasis_clean.reshape(-1,1)).reshape(oasis_clean.shape)

    # Filtre Gaussien
    smoothed = gaussian_filter(oasis_norm, sigma=1.0)
    thresh = threshold_otsu(smoothed)
    def supr_basse_val(val):
        if val <= thresh :
            return 0
        else:
            return 1
    image_bin = [[supr_basse_val(x) for x in row] for row in smoothed]

    return np.asarray(image_bin)


def segmentation_chan_vese(data, mu=0.3, lambda1=1, lambda2=1, max_iter=200, tol=5e-4):
    """
    Chan-Vese method (contour evolution)
    
    Args:
        data (np.ndarray): Données d'entrée à segmenter.
        mu (float): Poids de la régularisation de la longueur du contour.
        lambda1 (float): Poids de la fidélité aux données à l'intérieur du contour.
        lambda2 (float): Poids de la fidélité aux données à l'extérieur du contour.
        max_iter (int): Nombre maximal d'itérations.
        tol (float): Tolérance pour le critère d'arrêt.
    Returns:
        np.ndarray: Carte binaire segmentée (1 = lac, 0 = non-lac).
    """
    # Normaliser et gérer les NaN
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    data_norm = scaler.fit_transform(data.reshape(-1,1)).reshape(data.shape)
    data_arr = np.asarray(data_norm)  # garantir un ndarray (pas MaskedArray)
    valid_mask = np.isfinite(data_arr)
    data_filled = np.nan_to_num(data_arr, nan=0.5)
    
    # Initialisation: supposer que les valeurs basses sont l'eau
    finite_data = data_arr[valid_mask]
    if finite_data.size == 0:
        return np.zeros_like(data_arr, dtype=bool)
    threshold_init = np.percentile(finite_data, 20)
    init_level_set = np.zeros_like(data_arr, dtype=float)
    init_level_set[valid_mask & (data_arr < threshold_init)] = 1.0
    # Les pixels invalides restent à 0
    
    # Appliquer Chan-Vese
    segmented = chan_vese(
        data_filled,
        mu=mu,
        lambda1=lambda1,
        lambda2=lambda2,
        tol=tol,
        max_num_iter=max_iter,
        init_level_set=init_level_set,
        extended_output=False
    )
    
    # Masquer les zones invalides
    segmented_masked = np.where(valid_mask, segmented, False)
    
    return segmented_masked.astype(bool)


def segmentation_random_walker(data, beta=180, mode='bf'):
    """
    Random Walker method for segmentation.

    Args:
        data (np.ndarray): Données d'entrée à segmenter.
        beta (float): Paramètre de régularisation.
        mode (str): Mode de calcul ('bf' pour brute force, 'cg' pour conjugate gradient).
    Returns:
        np.ndarray: Carte binaire segmentée (1 = lac, 0 = non-lac).
    """
    # Normaliser et gérer les NaN
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    data_norm = scaler.fit_transform(data.reshape(-1,1)).reshape(data.shape)
    data_arr = np.asarray(data_norm)  # garantir un ndarray (pas MaskedArray)
    valid_mask = np.isfinite(data_arr)
    data_filled = np.nan_to_num(data_arr, nan=0.5)
    
    # Initialisation des marqueurs
    markers = np.zeros(data_arr.shape, dtype=np.uint8)
    finite_data = data_arr[valid_mask]
    if finite_data.size == 0:
        return np.zeros_like(data_arr, dtype=bool)
    threshold_low = np.percentile(finite_data, 20)
    threshold_high = np.percentile(finite_data, 80)
    
    markers[valid_mask & (data_arr < threshold_low)] = 1  # classe eau
    markers[valid_mask & (data_arr > threshold_high)] = 2  # classe non-eau
    
    # Appliquer Random Walker
    segmented = random_walker(
        data_filled,
        markers,
        beta=beta,
        mode=mode
    )
    
    # Masquer les zones invalides
    segmented_masked = np.where(valid_mask, segmented == 1, False)
    
    return segmented_masked.astype(bool)
