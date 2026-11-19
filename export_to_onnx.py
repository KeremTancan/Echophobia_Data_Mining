"""
Echophobia Random Forest Modelini ONNX Formatına Dönüştürücü
Unity Sentis / C# ile gerçek zamanlı NPC botu çalıştırmak için kullanılır.
"""

import os
import joblib
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

MODEL_PATH = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models\random_forest_bagging.pkl"
DATA_PATH = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed\echophobia_clean_dataset.parquet"
OUTPUT_ONNX = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models\echophobia_npc_brain.onnx"

def export_onnx():
    print("Model yükleniyor...")
    rf_model = joblib.load(MODEL_PATH)
    
    df = pd.read_parquet(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "action_label"]
    n_features = len(feature_cols)
    print(f"Girdi öznitelik sayısı: {n_features}")

    initial_type = [('float_input', FloatTensorType([None, n_features]))]
    
    print("ONNX formatına dönüştürülüyor...")
    # target_opset 12 Unity Sentis ile en stabil çalışan sürümdür
    onx = convert_sklearn(rf_model, initial_types=initial_type, target_opset=12)

    with open(OUTPUT_ONNX, "wb") as f:
        f.write(onx.SerializeToString())

    print(f"[BAŞARILI] ONNX Modeli kaydedildi: {OUTPUT_ONNX}")

if __name__ == "__main__":
    export_onnx()
