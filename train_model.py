import pandas as pd
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

def train_and_save_model():
    """
    Loads all Premier League match data, trains a model to predict the
    match outcome (Win/Loss/Draw), and saves it to a pickle file.
    """
    csv_files = glob.glob("E*.csv")
    if not csv_files:
        print("Error: No CSV data files (like E0.csv) found.")
        return

    df = pd.concat([pd.read_csv(file, encoding='ISO-8859-1') for file in csv_files], ignore_index=True)
    print(f"Loaded {len(df)} matches from {len(csv_files)} seasons.")

    features = ['HS', 'AS', 'HST', 'AST']
    target = 'FTR' # Full Time Result (H, A, D)

    df_clean = df.dropna(subset=features + [target])

    X = df_clean[features]
    y = df_clean[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Win/Loss/Draw model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Model Accuracy: {accuracy:.2f}")

    with open('football_model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)
        
    print("\nOriginal Win/Loss/Draw model has been trained and saved to 'football_model.pkl'")

if __name__ == '__main__':
    train_and_save_model()

