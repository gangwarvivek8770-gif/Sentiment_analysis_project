import pandas as pd
from sklearn.model_selection import train_test_split
import os

TEXT_COLUMN = 'text' 
LABEL_COLUMN = 'label' 

def main():
    input_path = '../data/customer_feedback.csv'
    train_output = '../data/train_data.csv'
    test_output = '../data/test_data.csv'

    try:
        # Load dataset
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        df = pd.read_csv(input_path)

        # Print columns for debugging
        print("Available columns in CSV:", list(df.columns))
        if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
            raise ValueError(f"CSV must have '{TEXT_COLUMN}' and '{LABEL_COLUMN}' columns. Found: {list(df.columns)}")

        # Basic cleaning (remove NaN, lowercase, etc.)
        df.dropna(inplace=True)
        df[TEXT_COLUMN] = df[TEXT_COLUMN].str.lower()

        # Split into train/test
        X = df[TEXT_COLUMN]
        y = df[LABEL_COLUMN]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Save splits
        pd.DataFrame({'text': X_train, 'level': y_train}).to_csv(train_output, index=False)  
        pd.DataFrame({'text': X_test, 'level': y_test}).to_csv(test_output, index=False)    

        print("Data preparation complete. Train/test splits saved.")

    except Exception as e:
        print(f"Error in data preparation: {e}")
        exit(1)

if __name__ == "__main__":
    main()
