from core import *
import joblib

def fresh_original_components(raw):
    from improvement_v6.runtime import transform as old_transform
    from catboost import CatBoostClassifier
    views = old_transform(raw)
    h = joblib.load(ROOT / "improvement_v3/checkpoints/classifier_hgb.joblib")
    l = joblib.load(ROOT / "improvement_v3/checkpoints/classifier_lgbm.joblib")
    c = CatBoostClassifier(); c.load_model(str(ROOT / "improvement_v3/checkpoints/classifier_catboost.cbm"))
    pc = CatBoostClassifier(); pc.load_model(str(ROOT / "classification_optimization_round2/candidate_generation/cat_physical_full_training.cbm"))
    return {"enriched_hgb": h.predict_proba(views["v3"])[:, 1], "lgbm": l.predict_proba(views["v3"])[:, 1],
            "catboost": c.predict_proba(views["v3"][:, :354], thread_count=4)[:, 1],
            "cat_physical": pc.predict_proba(views["hgb_physical"], thread_count=4)[:, 1]}
