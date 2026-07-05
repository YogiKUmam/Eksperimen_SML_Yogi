# Eksperimen_SML_Yogi

Repository eksperimen SMSML untuk dataset Heart Disease Classification.

Dataset raw berasal dari UCI Machine Learning Repository (Heart Disease, processed Cleveland data) dalam bentuk `heart.csv` dengan target biner: 0 tidak terindikasi penyakit jantung, 1 terindikasi penyakit jantung.

Struktur:

- `heart_disease_raw/heart.csv` - dataset mentah.
- `preprocessing/Eksperimen_Yogi.ipynb` - notebook eksperimen (EDA + preprocessing).
- `preprocessing/automate_Yogi.py` - preprocessing otomatis.
- `preprocessing/heart_disease_preprocessing/heart_preprocessed.csv` - dataset siap latih.
- `.github/workflows/preprocess.yml` - workflow preprocessing otomatis.

Menjalankan preprocessing:

```bash
pip install -r requirements.txt
python preprocessing/automate_Yogi.py
python -m pytest tests -v
```
