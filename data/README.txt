Preprocessed splits for the quantum OC-SVM project (3 splits).
Features (30), in this exact order: Time, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25, V26, V27, V28, Amount
Label column 'Class': 1 = fraud, 0 = legitimate. Training sets are all legitimate.
row_id = row number in the original creditcard.csv (0-based, header excluded).

Load in Python:
  import numpy as np
  d = np.load('split_0/split_0.npz')
  X_train, X_val, y_val = d['X_train'], d['X_val'], d['y_val']
  X_train_ang = d['X_train_angles']   # [0, pi], for rotation-angle encoding
