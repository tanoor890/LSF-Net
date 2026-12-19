# Data availability

None of the datasets is redistributed in this repository. All of them are public and come from the original publications listed below; the DOI of each article leads to the dataset and to its terms of use. Each dataset keeps its own license. Steps 4 to 8 of `notebooks/LSF-Net.ipynb` download the first five automatically, build the caches and check the counts. FIVES has to be placed by hand.

| Hospital in the study | Dataset | Labels used | Where the images come from | License | Reference |
|---|---|---|---|---|---|
| A | IDRiD | lesion masks and optic disc; DR grade | Eye clinic in Nanded, India | none stated by the authors; CC BY under the distribution terms; academic use | [1] |
| B and C | DDR | lesion masks (B); DR grade (C) | Hospitals in China | CC BY-NC-SA 4.0 | [2] |
| D | FIVES | vessel masks | Second Affiliated Hospital of Zhejiang University, China | CC BY 4.0 | [3] |
| E | Chaksu | optic disc and cup masks | Kasturba Medical College, Manipal, India, with the Indian Institute of Science | CC BY 4.0 | [4] |
| outside training | DeepDRiD | DR grade | Sixth People's Hospital of Shanghai Jiao Tong University and screening projects in Shanghai, China | CC BY-SA 4.0 | [5] |
| outside training | PAPILA | optic disc and cup | Reina Sofia University Hospital, Murcia, Spain | GPL 3.0+ (dataset); CC BY 4.0 (article) | [6] |

## References

1. P. Porwal, S. Pachade, R. Kamble, M. Kokare, G. Deshmukh, V. Sahasrabuddhe et al., Indian diabetic retinopathy image dataset (IDRiD): A database for diabetic retinopathy screening research, Data 3 (2018) 25. https://doi.org/10.3390/data3030025
2. T. Li, Y. Gao, K. Wang, S. Guo, H. Liu, H. Kang, Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening, Inf. Sci. 501 (2019) 511-522. https://doi.org/10.1016/j.ins.2019.06.011
3. K. Jin, X. Huang, J. Zhou, Y. Li, Y. Yan, Y. Sun et al., FIVES: A fundus image dataset for artificial intelligence based vessel segmentation, Sci. Data 9 (2022) 475. https://doi.org/10.1038/s41597-022-01564-3
4. J.R.H. Kumar, C.S. Seelamantula, J.H. Gagan, Y.S. Kamath, N.I.R. Kuzhuppilly, U. Vivekanand et al., Chákṣu: A glaucoma specific fundus image database, Sci. Data 10 (2023) 70. https://doi.org/10.1038/s41597-023-01943-4
5. R. Liu, X. Wang, Q. Wu, L. Dai, X. Fang, T. Yan et al., DeepDRiD: Diabetic retinopathy, grading and image quality estimation challenge, Patterns 3 (2022) 100512. https://doi.org/10.1016/j.patter.2022.100512
6. O. Kovalyk, J. Morales-Sánchez, R. Verdú-Monedero, I. Sellés-Navarro, A. Palazón-Cabanes, J.-L. Sancho-Gómez, PAPILA: Dataset with fundus images and clinical data of both eyes of the same patient for glaucoma assessment, Sci. Data 9 (2022) 291. https://doi.org/10.1038/s41597-022-01388-1

## Datasets of the paper that this repository does not use

The three fresh test sets of the paper are not part of this repository. They are public as well:

- MAPLES-DR (labels by seven Canadian retinologists, CC BY 4.0) on Messidor photographs: G. Lepetit-Aimon, C. Playout, M.C. Boucher, R. Duval, M.H. Brent, F. Cheriet, MAPLES-DR: MESSIDOR anatomical and pathological labels for explainable screening of diabetic retinopathy, Sci. Data 11 (2024) 914. https://doi.org/10.1038/s41597-024-03739-6
- Messidor (Messidor program partners, three ophthalmology departments in France; research and education only): E. Decencière, X. Zhang, G. Cazuguel, B. Lay, B. Cochener, C. Trone et al., Feedback on a publicly distributed image database: the Messidor database, Image Anal. Stereol. 33 (2014) 231-234. https://doi.org/10.5566/ias.1155
- SUSTech-SYSU (Gaoyao People's Hospital and Zhongshan Ophthalmic Center, Sun Yat-sen University, China; CC BY 4.0): L. Lin, M. Li, Y. Huang, P. Cheng, H. Xia, K. Wang et al., The SUSTech-SYSU dataset for automated exudate detection and diabetic retinopathy grading, Sci. Data 7 (2020) 409. https://doi.org/10.1038/s41597-020-00755-0

## FIVES, placed by hand

```
data/fives/images/<id>.png    photographs
data/fives/masks/<id>.png     vessel masks
```

The ids are listed in `data/fives_samples.csv` (800 photographs; 12 have unusable masks, all white or all black, and are excluded as in the study). FIVES photographs are named `fives_<split>_<number>_<class>.png`, from the official `train` and `test` folders, with the class letter in lower case. For example, `train/Original/100_A.png` becomes `data/fives/images/fives_train_100_a.png`; the vessel mask of the same photograph gets the same file name in `data/fives/masks/`.

## Caches

The preparation scripts write one cache per group of photographs: `dr_cache` (IDRiD, DDR, DeepDRiD), `chaksu_cache`, `papila_cache` and `anat_cache` (FIVES, Chaksu, PAPILA). Every photograph is cropped to the fundus, padded to a square and resized to 1024 pixels; masks are stored as bit-packed PNG files; near-duplicate photographs across datasets are removed by a perceptual hash. The expected counts are `dr_cache`: 17,016 rows, 14,939 kept; `anat_cache`: 2,633 rows, 2,615 kept. The caches contain derived copies of the photographs and must not be shared.
