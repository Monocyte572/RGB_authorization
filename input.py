import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error as MSE
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score


CSV_FILE_PATH = r"C:\Users\ichan\OneDrive\Desktop\image_RGB_averages.csv" 

TARGET_COLUMN = 'Brix'

def train_model():
    df = pd.read_csv(CSV_FILE_PATH)
    print(f"'{CSV_FILE_PATH}' data loading...")
    print("model predicting...")
    
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    
    feature_columns = X.columns.tolist()

    train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.3, random_state=123)
    train_dmatrix = xgb.DMatrix(data=train_X, label=train_y)
    test_dmatrix = xgb.DMatrix(data=test_X, label=test_y)

    param = {
        "booster": "gbtree",
        "objective": "reg:squarederror",
        "max_depth": 4,
        "alpha": 10,
        "eta": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    }

    xgb_r = xgb.train(params=param, dtrain=train_dmatrix, num_boost_round=100)
   
    pred = xgb_r.predict(test_dmatrix)
    rmse = np.sqrt(MSE(test_y, pred))
    mae = mean_absolute_error(test_y, pred)
    r2 = r2_score(test_y, pred)
    
    print("\n--- model predict done ---")
    print(f"feature importance: {', '.join(feature_columns)}")
    print(f"number of feature: {len(feature_columns)}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R Score: {r2:.4f}")
    
    return xgb_r, feature_columns

def start_prediction_loop(model, feature_columns):
    num_features = len(feature_columns)
    
    print("start predict Brix.")
    print(f" {num_features} input the feature.")
    print("feature sequence:", ' '.join(feature_columns))
    print("if u done write exit.\n")

    while True:
        prompt = f"input ({' '.join(feature_columns)}): "
        user_input_str = input(prompt)

        if user_input_str.lower() in ['exit', 'q']:
            print("Done.")
            break

        try:
            input_values = [float(val) for val in user_input_str.split()]
            
            if len(input_values) != num_features:
                print(f"error: {num_features}you have to input valuable dex.")
                print(f"count of input: {len(input_values)}")
                continue

          
            input_df = pd.DataFrame([input_values], columns=feature_columns)           
            input_dmatrix = xgb.DMatrix(data=input_df)          
            predicted_brix = model.predict(input_dmatrix)[0]
            
            print(f"-> prediction: {predicted_brix:.4f}\n")

        except ValueError:
            print("error.")
        except Exception as e:
            print(f"prediction error: {e}")

if __name__ == "__main__":
    trained_model, feature_cols = train_model()
    if trained_model and feature_cols:
        start_prediction_loop(trained_model, feature_cols)
    else:
        print("Done to fail to predict model.")