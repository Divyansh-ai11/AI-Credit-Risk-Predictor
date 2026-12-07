# AI Credit Risk Predictor

A credit default prediction project built on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset from Kaggle. It trains an XGBoost classifier on the application data plus the supporting credit tables, explains individual predictions with SHAP, and uses a Gemini model to turn those SHAP values into a plain-English explanation. A small Streamlit app sits on top so you can look up a customer and see the result.

Everything lives in one notebook: `ai-credit-risk-predictor.ipynb`.

## What the notebook does

1. Loads the data through `kagglehub` (you need to log in with your Kaggle credentials).
2. Builds features from the side tables. Each of these is aggregated down to one row per applicant (`SK_ID_CURR`) and merged onto `application_train.csv`:
   - `bureau` and `bureau_balance`
   - `installments_payments` (payment difference, days late)
   - `POS_CASH_balance`
   - `previous_application`
   - `credit_card_balance` (including a utilisation ratio)
   - Some of these also get "recent window" versions (last 3/6/12 months for POS and credit card data, last 6/12/24 months for bureau data).
3. Cleans up. Columns with more than 80% missing values are dropped (except `EXT_SOURCE_1`), a few near-useless columns are removed (`FLAG_MOBIL`, `FLAG_DOCUMENT_2/10/12`), and the `365243` placeholder in `DAYS_EMPLOYED` and the previous-application date columns is replaced with NaN.
4. Adds a few engineered features, such as credit-to-income ratio, annuity-to-income ratio, income per family member, credit-to-goods-price ratio, age and employment length in years, and some combinations of the three `EXT_SOURCE` scores (mean, std, product, weighted average).
5. Trains a model. An sklearn pipeline (median imputation with missing-indicators for numeric columns, constant imputation + one-hot encoding for categorical ones) feeds into an `XGBClassifier`. Hyperparameters are tuned with `RandomizedSearchCV` (30 candidates, 5-fold stratified CV, ROC-AUC scoring) on an 80/20 stratified train/test split.
6. Explains predictions with SHAP's `TreeExplainer` and shows the top 10 contributing features for an applicant.
7. Generates a written explanation by sending the predicted probability and top SHAP features to a Gemini model through LangChain. The prompt tells the model not to make approval/rejection decisions and to describe the output as an estimate, not a certainty.
8. Wraps it in a Streamlit app. The notebook writes out an `app.py` with two modes: look up an existing customer by `SK_ID_CURR`, or upload a CSV with the model's input features. The app also shows a rough risk label based on the predicted probability: Low below 10%, Moderate from 10% to 30%, Elevated from 30% to 60%, and High at 60% and above. These cut-offs are just thresholds I picked for display, not calibrated against anything.

## Results

The best cross-validated ROC-AUC from the random search was about 0.789, with these parameters:

```
n_estimators=900, learning_rate=0.05, max_depth=4, min_child_weight=1,
subsample=0.8, colsample_bytree=0.7, gamma=0, reg_alpha=0.1, reg_lambda=5
```

The final feature matrix has 456 columns going into the model (16 of them categorical).

The notebook does not report a separate ROC-AUC on the held-out 20% test split, so I'm not quoting one here.

## Tech used

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, LangChain (`langchain-google-genai`), Streamlit, joblib, kagglehub.

## Running it

The notebook was developed and run on Kaggle with a GPU (the XGBoost model is set to `device='cuda'`). If you run it somewhere without a GPU, change that setting.

1. Install the dependencies:
   ```bash
   pip install kagglehub pandas numpy scikit-learn xgboost shap joblib seaborn streamlit langchain-google-genai
   ```
2. Get access to the Home Credit Default Risk competition on Kaggle and log in with `kagglehub.login()`.
3. Run the notebook top to bottom. The random search is the slow part: each fit took roughly 40 seconds in my run, and there are 150 of them.
4. For the explanation step you need a Google Gemini API key. In the notebook the key is a placeholder string (`"API KEY"`), so replace it with your own, or better, load it from an environment variable or Kaggle Secrets. Don't commit a real key to GitHub.
5. The notebook saves model artifacts to an `artifacts/` folder (pipeline, feature list, transformed feature names, SHAP explainer, and the customer data used for lookups), writes `app.py`, and starts the Streamlit app.

To run the app yourself after that:

```bash
streamlit run app.py
```

In the notebook I also exposed the app through a Cloudflare quick tunnel so it could be reached from the browser while running on Kaggle. That tunnel is temporary and the URL printed in the notebook output won't work for you.

## Things to be aware of

- The "existing customer" lookup uses data from the training set. About 80% of those customers were used to train the model, so the probabilities for them are not a fair test of how it would do on new people.
- SHAP feature names are the model's transformed names (for example `numerical__EXT_MEAN`), so the explanations read a bit technical. The LLM text mostly repeats these names.
- The LLM explanation is only as good as its input. It is given the probability and SHAP values and told not to invent anything, but it is still generated text and should be read with that in mind.
- A few cells in the notebook load files from Kaggle paths (`/kaggle/input/...`) that belong to my own Kaggle account. You'll need to remove or change those, or just rerun the training cells to create your own artifacts.
- This is a learning/portfolio project. It has not been validated for real lending decisions, and I haven't looked at fairness or bias across groups (features like gender are in the model).

## Dataset

Data comes from Home Credit's Kaggle competition, which has its own terms of use. The data is not included in this repo; download it from Kaggle.

