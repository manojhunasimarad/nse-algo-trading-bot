import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from loguru import logger

class ModelTrainer:
    """
    ML model training and persistence.
    Supports RandomForest and XGBoost for classification of price direction.
    """

    def __init__(self, model_type='random_forest', model_dir='models/ml'):
        self.model_type = model_type
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model = None

    def train(self, df: pd.DataFrame, features: list, target='Target', **kwargs):
        df = df.dropna()
        X = df[features]
        y = df[target]

        if self.model_type == 'random_forest':
            n_estimators = kwargs.get('n_estimators', 100)
            max_depth = kwargs.get('max_depth', None)
            self.model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        elif self.model_type == 'xgboost':
            self.model = XGBClassifier(
                n_estimators=kwargs.get('n_estimators', 300),
                learning_rate=kwargs.get('learning_rate', 0.05),
                max_depth=kwargs.get('max_depth', 5),
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=42
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.model.fit(X, y)
        logger.info(f"Trained {self.model_type} on {len(X)} samples")
        return self.model

    def predict(self, df: pd.DataFrame, features: list):
        if self.model is None:
            raise ValueError("Model not trained yet")
        return self.model.predict(df[features])

    def save_model(self, model_name=None):
        if model_name is None:
            model_name = f"{self.model_type}.pkl"
        path = self.model_dir / model_name
        joblib.dump(self.model, path)
        logger.info(f"Saved model to {path}")

    def load_model(self, model_name=None):
        if model_name is None:
            model_name = f"{self.model_type}.pkl"
        path = self.model_dir / model_name
        self.model = joblib.load(path)
        logger.info(f"Loaded model from {path}")
        return self.model


# ================================
# Example usage
# ================================
if __name__ == "__main__":
    from src.data_loader.data_loader import DataLoader
    from src.feature_engineering.feature_engineering import FeatureEngineer

    # Load data
    dl = DataLoader()
    df = dl.fetch_data("RELIANCE.NS", start="2023-01-01")

    # Feature engineering
    fe = FeatureEngineer(df)
    df_feat = fe.add_moving_averages([10,50]).add_rsi().add_macd().add_bollinger_bands().add_returns().get_features()
    df_feat['Target'] = (df_feat['DailyRet'].shift(-1) > 0).astype(int)

    # Train model
    features = ['MA10', 'MA50', 'RSI']
    trainer = ModelTrainer(model_type='random_forest')
    trainer.train(df_feat, features)
    trainer.save_model()
    preds = trainer.predict(df_feat, features)
    print(preds[-5:])
