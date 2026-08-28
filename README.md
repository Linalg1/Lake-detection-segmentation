# Projet Math-appli 1A Segmentation d'images satellitaires pour la détection des lacs en montagne

## Table des matières

- [Fichiers](#fichiers)
- [Arborescence](#arborescence)
- [Fonctionnement](#fonctionnement)
- [Résulats](#résultats)
- [Annexe](#annexe)

## Fichiers
 
- `analyse.py` est un fichier qui permet d'avoir des données sur ce qu'on a détecté au format python
- `comparaisons_otsu_rbm.png` est une image utilisée dans le rapport au format png 
- `histogramme_superficies_zone2.png` est une image utilisée dans le rapport au format png 
- `histo_multi.png` est une image utilisée dans le rapport au format png 
- `main.py` est le fichier qui va exécuter les fonctions et donc permettre la détection des lacs au format python
- `rapport.tex` est le rapport de notre projet au format latex
- `read_data.py` est le fichier qui va récupérer l'ensemble des données au format python
- `README.md` est ce fichier lisezmoi au format markdown
- `Ref.bib` est le document avec toutes les références utilisées au format bib
- `resultats_saisonnier.png` est une image utilisée dans le rapport au format png 
- `segmentation.py` est un fichier avec différentes méthodes de segmentation au format python
- `sujet.pdf` est le sujet au format pdf
- `sujet_segmentation_image.md` est le sujet au format markdown
- `zone8_2022_otsu_summer_winter.png` est une image utilisée dans le rapport au format png 

## Arborescence 

├── Bases de données #ce dossier se trouve dans le drive (cf Annexe)  
│       ├── Colocated_Images  
│       ├── NDWI_Sat_Optiques_2024  
│       ├── StagesENSIMAG2025  
│       │       ├── StagesENSIMAG2025  
│       │       │       ├── OASIS
├── Data # Ce document s'appelle Résultat dans le Drive (cf Annexe)   
│       ├── Test_zone1                                      # Disponible pour chaque zones
│       │       ├── Fusion                                  # Données éxploitées
│       │       │       ├── all                             # Périodes
│       │       │       │       ├── med_seg_Otsu.png        # Date si disponible + methode de fusion de données
│       │       │       │       ...  
│       │       │       │       ├── moy_seg_RBM.png  
│       │       │       ├── year  
│       │       │       │       ├── med_seg_Otsu_2024.png  
│       │       │       │       ...  
│       │       │       │       ├── moy_seg_RBM_2024.png  
│       │       ├── NDWI  
│       │       │       ├── ...1  
│       │       ├── OASIS 
│       ├── ...  
├── analyse.py                          # Programme de traitement des résultats
├── comparaisons_otsu_rbm.png           # Image du rapport
├── histogramme_superficies_zone2.png   # Image du rapport
├── histo_multi.png                     # Image du rapport
├── main.py                             # Programme qui gere les differentes étapes du traitement
├── rapport.tex                         # Rapport 
├── read_data.py                        # Programme d'éxtraction des données 
├── README.md
├── Ref.bib                             # Références du projet
├── resultats_saisonnier.png            # Image du rapport
├── segmentation.py                     # Méthodes de ségmentation utilisables
├── sujet.pdf
├── sujet_segmentation_image.md  
├── zone8_2022_otsu_summer_winter.png   # Image du rapport


## Fonctionnement   

Nos calculs se font entièrement dans le fichier `main.py` qui va appeler l'ensemble du jeu de données grâce au fichier `read_data.py` qui va permettre de simplifier l'utilisation des données. Ensuite, on va pouvoir appeler des fonctions de segmentation depuis le fichier `segmentation.py` où chaque fonction prend une image en entrée et renvoie une image segmentée. Pour enfin imprimer la segmentation dans le dossier `./Data` où l'on peut observer l'image initiale (ou l'image avec un filtre), la segmentation et la superposition des deux images.
Tandis que le fichier `analyse.py` au lieu d'imprimer une image va renvoyer les différentes statistiques sous format `.csv` dans le dossier `./Data`.


## Résultats

Les résultats de nos segmentations vont pouvoir être visible dans le dossier `./Data` soit résultat dans le drive. Les segmentations peuvent être vues par zone, puis par periode, puis par date et methode de fusion selon les selection précédente.


## Annexe

Nous fournissons également un lien vers un drive contenant tous nos résultats : https://drive.google.com/drive/folders/1BiJPbj0a-tKORK4Eat4QXCAJAAk4_LlI?usp=sharing