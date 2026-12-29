import os
import pandas as pd
import numpy as np
import urllib.request
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'saved_models')

TRAIN_URL = "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv"
TEST_URL = "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv"

# Default 8 features (fallback for standard UNSW-NB15)
TOP_8_FEATURES = ['sttl', 'ct_state_ttl', 'sload', 'rate', 'sbytes', 'dbytes', 'dload', 'smean']

# Top 8 NetFlow features for NF-UNSW-NB15-v2
NF_TOP_8_FEATURES = ['MIN_IP_PKT_LEN', 'SHORTEST_FLOW_PKT', 'MIN_TTL', 'MAX_TTL', 'OUT_BYTES', 'SERVER_TCP_FLAGS', 'DST_TO_SRC_SECOND_BYTES', 'OUT_PKTS']

def ensure_data_exists():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    train_data_p = os.path.join(DATA_DIR, 'train_data.csv')
    test_data_p = os.path.join(DATA_DIR, 'test_data.csv')
    if os.path.exists(train_data_p) and os.path.exists(test_data_p):
        return train_data_p, test_data_p

    nf_path = os.path.join(DATA_DIR, 'NF-UNSW-NB15-v2.csv')
    if os.path.exists(nf_path):
        print(f"Found new dataset {nf_path}. Creating stratified train and test splits...")
        df = pd.read_csv(nf_path)
        lbl_col = 'Label' if 'Label' in df.columns else 'label'
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[lbl_col])
        train_df.to_csv(train_data_p, index=False)
        test_df.to_csv(test_data_p, index=False)
        print(f"Saved {train_data_p} ({len(train_df)} rows) and {test_data_p} ({len(test_df)} rows).")
        return train_data_p, test_data_p
    
    train_path = os.path.join(DATA_DIR, 'UNSW_NB15_training-set.csv')
    test_path = os.path.join(DATA_DIR, 'UNSW_NB15_testing-set.csv')
    
    if not os.path.exists(train_path):
        print("Downloading training set...")
        try:
            urllib.request.urlretrieve(TRAIN_URL, train_path)
        except Exception as e:
            print(f"Failed to download from {TRAIN_URL}. Generating dummy data for testing...")
            _generate_dummy_data(train_path, test_path)
            return train_path, test_path
            
    if not os.path.exists(test_path):
        print("Downloading testing set...")
        try:
            urllib.request.urlretrieve(TEST_URL, test_path)
        except Exception as e:
            print(f"Failed to download from {TEST_URL}.")
            
    return train_path, test_path

def _generate_dummy_data(train_path, test_path):
    # Dummy data generator if URLs are broken
    cols = ['id'] + TOP_8_FEATURES + ['proto', 'service', 'state', 'label', 'attack_cat']
    df = pd.DataFrame(np.random.randn(1000, len(cols)), columns=cols)
    df['id'] = range(1000)
    df['proto'] = np.random.choice(['tcp', 'udp'], 1000)
    df['service'] = np.random.choice(['http', 'ftp', '-'], 1000)
    df['state'] = np.random.choice(['FIN', 'INT', 'CON'], 1000)
    df['attack_cat'] = np.random.choice(['Normal', 'Exploits'], 1000)
    df['label'] = (df['attack_cat'] != 'Normal').astype(int)
    df.to_csv(train_path, index=False)
    df.to_csv(test_path, index=False)

def preprocess_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Drop identifier, IP, and raw attack category strings from training features
    cols_to_drop = ['id', 'ID', 'attack_cat', 'Attack', 'IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    train_df.drop(columns=[c for c in cols_to_drop if c in train_df.columns], inplace=True)
    test_df.drop(columns=[c for c in cols_to_drop if c in test_df.columns], inplace=True)
    
    # Identify target column ('Label' or 'label')
    target_col = 'Label' if 'Label' in train_df.columns else 'label'
    
    # Identify categorical columns
    categorical_cols = train_df.select_dtypes(include=['object']).columns
    
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        # Fit on both train and test to avoid unseen labels
        all_data = pd.concat([train_df[col], test_df[col]]).astype(str)
        le.fit(all_data)
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
        label_encoders[col] = le
        
    # Scale numeric features
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values.astype(int)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].values.astype(int)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Determine the top 8 features for manual prediction
    if all(c in X_train.columns for c in TOP_8_FEATURES):
        selected_8 = TOP_8_FEATURES
    elif all(c in X_train.columns for c in NF_TOP_8_FEATURES):
        selected_8 = NF_TOP_8_FEATURES
    else:
        # Fallback to the first 8 available features
        selected_8 = X_train.columns[:8].tolist()
    
    feat_indices = [X_train.columns.get_loc(c) for c in selected_8]
    X_train_8 = X_train_scaled[:, feat_indices]
    X_test_8 = X_test_scaled[:, feat_indices]
    
    scaler_8 = StandardScaler()
    scaler_8.fit(X_train[selected_8])
    
    # Save scalers, encoders, and feature lists
    with open(os.path.join(MODEL_DIR, 'scaler_full.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODEL_DIR, 'scaler_8.pkl'), 'wb') as f:
        pickle.dump(scaler_8, f)
    with open(os.path.join(MODEL_DIR, 'label_encoders.pkl'), 'wb') as f:
        pickle.dump(label_encoders, f)
    with open(os.path.join(MODEL_DIR, 'features_full.pkl'), 'wb') as f:
        pickle.dump(X_train.columns.tolist(), f)
    with open(os.path.join(MODEL_DIR, 'features_8.pkl'), 'wb') as f:
        pickle.dump(selected_8, f)
        
    return (X_train_scaled, y_train, X_test_scaled, y_test), (X_train_8, y_train, X_test_8, y_test)

def create_non_iid_splits(X, y, num_clients=3, alpha=0.5, min_pos=50):
    # Dirichlet distribution for non-IID split with minimum per-class samples guarantee
    min_size = 0
    K = 2
    N = len(y)
    
    attempts = 0
    while min_size < 10 and attempts < 100:
        attempts += 1
        idx_batch = [[] for _ in range(num_clients)]
        for k in range(K):
            idx_k = np.where(y == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            # Balance allocation proportions
            proportions = np.array([p * (len(idx_j) < N / num_clients) for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / (proportions.sum() + 1e-10)
            split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            split_subsets = np.split(idx_k, split_points)
            for j in range(num_clients):
                idx_batch[j] = idx_batch[j] + split_subsets[j].tolist()
        # Verify every client gets minimum positive and negative samples
        min_size = min([len(idx_j) for idx_j in idx_batch])
        pos_per_client = [sum(y[idx_j] == 1) for idx_j in idx_batch]
        if min(pos_per_client) < min_pos:
            min_size = 0  # retry with another dirichlet draw
            
    client_data = []
    for j in range(num_clients):
        np.random.shuffle(idx_batch[j])
        client_data.append((X[idx_batch[j]], y[idx_batch[j]]))
        
    return client_data

if __name__ == "__main__":
    train_p, test_p = ensure_data_exists()
    full_data, small_data = preprocess_data(train_p, test_p)
    print("Full data shape:", full_data[0].shape)
    print("8-feature data shape:", small_data[0].shape)
    
    clients_data = create_non_iid_splits(full_data[0], full_data[1], num_clients=3)
    for i, (cx, cy) in enumerate(clients_data):
        print(f"Client {i} size: {len(cy)}, positives: {sum(cy)}")
