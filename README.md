# CasaPrice — Casablanca Apartment Price Estimator

An interactive **Streamlit** application that deploys the degree-2 polynomial regression pipeline from the Casablanca apartment price prediction exercise.

## Files

```text
CasaPrice_Streamlit/
├── app.py                                 # Streamlit UI + inference
├── casablanca_apartment_best_model.joblib # Pretrained scikit-learn Pipeline
├── requirements.txt                       # Python dependencies
├── runtime.txt                            # Python version for deployment
├── run_windows.bat                         # Optional Windows launcher
├── README.md                               # Setup and deployment guide
└── .streamlit/
    └── config.toml                        # Light theme defaults
```

**No training dataset is required to run the app.** The fitted `.joblib` file includes the data preprocessing steps and the trained regressor.

## Step 1 — Install Python

Use **Python 3.13** (recommended to match the model-training environment). Open a terminal or PowerShell in the folder containing `app.py`.

Optional: create a virtual environment:

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

## Step 2 — Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Step 3 — Run locally

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** if it does not open automatically.

Alternatively, on Windows with Python on your PATH, double-click `run_windows.bat` to install requirements and launch the app.

## How to use

1. Enter an apartment's surface area, bedrooms, age, and floor.
2. Select the neighborhood and indicate whether elevator and parking are available.
3. Click **Estimate my apartment price**.
4. Read the estimated price in MAD and MAD/m²; optionally download the prediction as a CSV.

The interface only provides choices supported by the fitted model. Area is limited to 25–300 m² because those are the bounds used during notebook cleaning. The remaining controls match the observed ranges in the original training data.

### Inputs expected by the model

| Exact feature name | Example value | Type |
| --- | --- | --- |
| `surface_m2` | `110.0` | numeric |
| `chambres` | `3` | integer |
| `age_annees` | `15.0` | numeric |
| `etage` | `3` | integer |
| `quartier` | `Maarif` | category from trained encoder |
| `ascenseur` | `Oui` | `Oui` or `Non` |
| `parking` | `Oui` | `Oui` or `Non` |

The actual `DataFrame` column names and French encoded category values are deliberately unchanged from training.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload the **contents** of this folder, including the `.streamlit` folder and the `.joblib` file.
2. Go to **https://share.streamlit.io/**, connect your GitHub account, then choose **Create app**.
3. Select the repository and branch, and set **Main file path** to `app.py`.
4. Set Python 3.13 in the app's advanced settings if available; keep `runtime.txt` in the repository.
5. Deploy. Streamlit Cloud installs packages listed in `requirements.txt`.

**Version compatibility:** scikit-learn model pickles are not designed to be portable across library versions. Keep `scikit-learn==1.8.0` and the listed dependency versions unless you re-export the model in the new environment. Only load `.joblib` artifacts that you trust.

## Important limits

- This is an educational demonstration, **not an official property appraisal**.
- Test MAE ≈ **131,859 MAD**, RMSE ≈ **165,764 MAD**, and R² ≈ **0.935**, measured on 72 held-out observations in the associated notebook.
- The test MAE is **not** a confidence interval or guaranteed error range for individual predictions.
- The model only knows the six neighborhoods encoded during training. Other neighborhoods and out-of-scope property types require new training data.
- No retraining takes place when the application starts.
