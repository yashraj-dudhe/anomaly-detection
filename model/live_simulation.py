# optimal choice - Multi-Channel Identification Version

import pandas as pd
import numpy as np
import time
import joblib
import tensorflow as tf
from scipy.signal import find_peaks
from collections import deque
import warnings
import sys
import os

# Add parent directory to path to import RAG and Knowledge Graph modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.llm_rag import explain_anomaly
from model.knowledge_graph import get_anomaly_context

# Filter out UserWarning messages from sklearn
warnings.filterwarnings('ignore', category=UserWarning)

# 1. Configuration & Assets
MODEL_PATH = 'ops_sat_fcnn_v2.keras'
SCALER_PATH = 'scaler_v1.joblib'
RAW_DATA_PATH = 'test.csv'
WINDOW_SIZE = 145  
THRESHOLD = 0.4   

FEATURE_ORDER = [
    'mean', 'var', 'std', 'kurtosis', 'skew', 'duration', 'len',
    'n_peaks', 'gaps_squared', 'len_weighted', 'var_div_duration',
    'var_div_len', 'smooth10_n_peaks', 'smooth20_n_peaks',
    'diff_peaks', 'diff2_peaks', 'diff_var', 'diff2_var'
]

# Step 4: Knowledge Graph Mapping
KNOWLEDGE_GRAPH = {
    "CADC0872": {"name": "Magnetometer_X", "subsystem": "ADCS", "unit": "Tesla", "desc": "Magnetic field strength on X-axis"},
    "CADC0873": {"name": "Magnetometer_Y", "subsystem": "ADCS", "unit": "Tesla", "desc": "Magnetic field strength on Y-axis"},
    "CADC0874": {"name": "Magnetometer_Z", "subsystem": "ADCS", "unit": "Tesla", "desc": "Magnetic field strength on Z-axis"},
    "CADC0884": {"name": "Sun_Sensor_PD1", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 1"},
    "CADC0886": {"name": "Sun_Sensor_PD2", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 2"},
    "CADC0888": {"name": "Sun_Sensor_PD3", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 3"},
    "CADC0890": {"name": "Sun_Sensor_PD4", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 4"},
    "CADC0892": {"name": "Sun_Sensor_PD5", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 5"},
    "CADC0894": {"name": "Sun_Sensor_PD6", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 6"}
}

def map_anomaly_to_hardware(channel_id):
    info = KNOWLEDGE_GRAPH.get(channel_id, {"name": "Unknown", "subsystem": "Unknown", "type": "Unknown"})
    return f"[{info['subsystem']}] {info['name']} ({info['unit']}) ({info['desc']})"

# 2. Feature Extraction Function
def extract_live_features(buffer, sampling_rate):
    series = pd.Series(buffer)
    data = np.array(buffer)
    feats = {
        'mean': np.mean(data),
        'var': np.var(data),
        'std': np.std(data),
        'kurtosis': series.kurtosis() if len(series) > 1 else 0,
        'skew': series.skew() if len(series) > 1 else 0,
        'len': len(data),
        'duration': (len(data) - 1) * sampling_rate,
        'len_weighted': len(data) * sampling_rate,
    }
    feats['var_div_duration'] = feats['var'] / feats['duration'] if feats['duration'] > 0 else 0
    feats['var_div_len'] = feats['var'] / feats['len']
    h_range = np.max(data) - np.min(data)
    prominence = h_range * 0.10
    peaks, _ = find_peaks(data, prominence=prominence)
    feats['n_peaks'] = len(peaks)
    feats['gaps_squared'] = np.sum(data == 0) ** 2
    s10 = series.rolling(window=10).mean().dropna()
    s20 = series.rolling(window=20).mean().dropna()
    p10, _ = find_peaks(s10) if len(s10) > 0 else ([], None)
    p20, _ = find_peaks(s20) if len(s20) > 0 else ([], None)
    feats['smooth10_n_peaks'] = len(p10)
    feats['smooth20_n_peaks'] = len(p20)
    d1 = np.diff(data)
    d2 = np.diff(d1)
    feats['diff_var'] = np.var(d1) if len(d1) > 0 else 0
    feats['diff2_var'] = np.var(d2) if len(d2) > 0 else 0
    dp1, _ = find_peaks(d1) if len(d1) > 0 else ([], None)
    dp2, _ = find_peaks(d2) if len(d2) > 0 else ([], None)
    feats['diff_peaks'] = len(dp1)
    feats['diff2_peaks'] = len(dp2)
    return [feats[f] for f in FEATURE_ORDER]

# 3. Main Live Simulator Loop
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    raw_stream = pd.read_csv(RAW_DATA_PATH)
    raw_stream = raw_stream.drop_duplicates(subset=['timestamp']).reset_index(drop=True)

    # --- KEY CHANGE: MULTI-CHANNEL BUFFERING ---
    channel_buffers = {} 
    
    print(f"Ingesting live telemetry... (Monitoring unique channels individually)")

    for i, row in raw_stream.iterrows():
        cid = row['channel']
        
        # Initialize buffer for new channel if not already present
        if cid not in channel_buffers:
            channel_buffers[cid] = deque(maxlen=WINDOW_SIZE)
        
        # Route the value to the correct channel buffer
        channel_buffers[cid].append(row['value'])

        # Only predict if THIS specific channel has enough history
        if len(channel_buffers[cid]) == WINDOW_SIZE:
            # Extract features from the PURE channel data
            vector = extract_live_features(list(channel_buffers[cid]), row['sampling'])

            # Step 3: Anomaly Detection
            scaled_v = scaler.transform([vector])
            prob = model.predict(scaled_v, verbose=0)[0][0]

            if prob > THRESHOLD:
                # Step 4: Accurate Knowledge Graph Mapping
                hw_context = map_anomaly_to_hardware(cid)
                print(f"[!] ALERT: Anomaly Detected at {row['timestamp']}")
                print(f"    Source: {cid} | {hw_context}")
                print(f"    Confidence: {prob:.4f}")
                
                # Step 5: Advanced LLM + RAG Explanation
                print("\n    [⚙️] Generating operational explanation and RAG recommendations...")
                
                # Get rich context from Knowledge Graph
                kg_context = get_anomaly_context(cid)
                
                # Retrieve RAG insights
                rag_response = explain_anomaly(kg_context)
                
                if 'error' in rag_response:
                     print(f"    [❌] RAG System Error: {rag_response['error']}")
                else:
                     print(f"    [💡] AI Diagnostic Report:\n{rag_response.get('result', 'No result from LLM')}\n")
                     print("-" * 50)

except Exception as e:
    print(f"Error in Live Stream: {e}")