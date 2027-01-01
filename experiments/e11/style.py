"""One label and colour per model, used by every Phase III figure (Okabe-Ito, colour-blind safe)."""
MODELS = ["m_copd", "m_lung", "m_liver", "m_chest", "m_all", "m_mix46", "m_all_long"]
LABEL = {"m_copd": "M-COPD (u5a_wide)", "m_lung": "M-LUNG", "m_liver": "M-LIVER", "m_chest": "M-CHEST", "m_all": "M-ALL",
         "m_mix46": "M-MIX46", "m_all_long": "M-ALL-long (125k)", "hu": "raw HU", "ref": "reference"}
COLOR = {"m_copd": "#0072B2", "m_lung": "#56B4E9", "m_liver": "#E69F00", "m_chest": "#009E73", "m_all": "#D55E00",
         "m_mix46": "#CC79A7", "m_all_long": "#000000", "hu": "#8C8C8C", "ref": "#BBBBBB"}
# M-ALL-long was evaluated from the step-125000 checkpoint (sha256 in checkpoints/e11/m_all_long/step_125000.sha256)
PRED_DIR = {"m_all_long": "m_all_long@125000"}
