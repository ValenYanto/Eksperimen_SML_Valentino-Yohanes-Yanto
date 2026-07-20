# Eksperimen Telco Customer Churn

Project eksperimen preprocessing untuk submission **Membangun Sistem Machine Learning**, oleh Valentino Yohanes Yanto (`valentino_yohanes_yanto_29dI`). Dataset yang digunakan adalah IBM Telco Customer Churn dari Kaggle.

## Menjalankan preprocessing

Gunakan Python 3.12.7, lalu install setidaknya `pandas==2.2.3`, `numpy==1.26.4`, `scikit-learn==1.5.2`, dan `joblib==1.4.2`.

```bash
cd preprocessing
python automate_Valentino-Yohanes-Yanto.py
```

Perintah tersebut membaca dataset pada `telco_churn_raw/` dan menulis `train.csv`, `test.csv`, `preprocessor.joblib`, serta metadata ke `preprocessing/telco_churn_preprocessing/`.

Notebook dapat dijalankan dari atas ke bawah dengan Jupyter. Bila dataset perlu diunduh ulang secara manual, buka halaman Kaggle **blastchar/telco-customer-churn**, download `WA_Fn-UseC_-Telco-Customer-Churn.csv`, lalu letakkan pada `telco_churn_raw/` tanpa mengubah nama file.
